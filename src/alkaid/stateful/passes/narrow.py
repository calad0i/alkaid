from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import numpy as np

from ..._binary import get_lsb_loc, minimal_kif_batch
from ...types import Precision, _quantize
from .const_prop import propagate_constants

if TYPE_CHECKING:
    from ..fsm import FSM, Signal

_BIG = 1 << 30
_EMPTY = np.array([[0], [-_BIG], [-_BIG]], dtype=np.int64)


def _to_dn(kif: np.ndarray) -> np.ndarray:
    return np.where(kif.sum(0) > 0, kif, _EMPTY)


def _to_up(kif: np.ndarray) -> np.ndarray:
    return np.where(kif.sum(0) > 0, np.array([kif[0], kif[0] + kif[1], kif[2]], dtype=np.int64), _EMPTY)


def _wrap(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    k0, i0, f0 = src
    k1, i1, f1 = dst
    I0, I1, f = k0 + i0, k1 + i1, np.minimum(f0, f1)
    live = (I0 + f0 > 0) & (I1 + f1 > 0) & (I1 + f0 > 0) & ((k0 > 0) | (i0 + f1 > 0))
    I = np.where((k0 > 0) & (k1 == 0), I1, np.minimum(k0 + np.maximum(i0, -f), I1))
    k = np.where((k0 == 0) & (I1 > I0), 0, k1)
    return np.where(live, np.array([k, I - k, f], dtype=np.int64), _EMPTY)


def _reset_kif(sig: Signal) -> np.ndarray:
    if not sig.reg or not sig._rst_to or not any(sig._rst_to):
        return np.broadcast_to(_EMPTY, (3, len(sig._precisions))).copy()
    vals = np.asarray(sig._rst_to, dtype=np.float64)
    steps = np.array([2.0 ** get_lsb_loc(v) if v else 1.0 for v in sig._rst_to], dtype=np.float64)
    return np.where(vals != 0, minimal_kif_batch(vals, vals, steps).T.astype(np.int64), _EMPTY)


def _spans(sig: Signal) -> list[slice]:
    lo, hi = sig.view
    if sig._dynamic_bias is None or lo == hi:
        return [slice(lo, hi)]
    idx, step = sig._dynamic_bias
    top = min((len(sig._precisions) - hi) // step, (1 << idx.precisions[0].width) - 1)
    return [slice(lo + r * step, hi + r * step) for r in range(top + 1)]


def _acc(dst: np.ndarray, sig: Signal, val: np.ndarray) -> None:
    for sl in _spans(sig):
        dst[:, sl] = np.maximum(dst[:, sl], val)


def _demand(fsm: FSM, name: str, up: dict[str, np.ndarray]) -> np.ndarray:
    if (cached := up.get(name)) is not None:
        return cached
    up[name] = res = np.broadcast_to(_EMPTY, (3, len(fsm._signals[name]._precisions))).copy()
    for s in fsm._signals.values():
        if (rst := s.rst_if) is not None:
            if rst.name == name:
                _acc(res, rst, _to_up(rst.kif))
            elif (
                rst._dynamic_bias is not None
                and rst._dynamic_bias[0].name == name
                and (bw := (len(_spans(rst)) - 1).bit_length()) > 0
            ):
                _acc(res, rst._dynamic_bias[0], np.array([[0], [bw], [0]], dtype=np.int64))
    for c in reversed(fsm.reads_from(name)):
        if c.enable_if is not None and c.enable_if.name == name:
            _acc(res, c.enable_if, _to_up(c.enable_if.kif))
        for side in (c.src, c.dst, c.enable_if, c.alt_src):
            if side is not None and side._dynamic_bias is not None and side._dynamic_bias[0].name == name:
                if (bw := (len(_spans(side)) - 1).bit_length()) > 0:
                    _acc(res, side._dynamic_bias[0], np.array([[0], [bw], [0]], dtype=np.int64))
        for side in (c.src, c.alt_src):
            if side is None or side.name != name:
                continue
            k0, i0, f0 = fsm._signals[c.dst.name].kif[:, slice(*c.dst.view)]
            k1, hi, f1 = np.max([_demand(fsm, c.dst.name, up)[:, sl] for sl in _spans(c.dst)], axis=0)
            I0 = k0 + i0
            upper, lower = np.minimum(hi, I0), np.minimum(f0, np.maximum(f1, -i0))
            live = (upper + lower > 0) & (hi + f1 > 0) & (I0 + f0 > 0)
            _acc(res, side, np.where(live, np.array([np.where(hi > I0, k0, k1), upper, lower], dtype=np.int64), _EMPTY))
    return res


def _provide(fsm: FSM, name: str, down: dict[str, np.ndarray], up: dict[str, np.ndarray]) -> np.ndarray:
    if (cached := down.get(name)) is not None:
        return cached
    sig = fsm._signals[name]
    down[name] = res = _reset_kif(sig)
    need_full = _demand(fsm, name, up)
    for c in fsm.writes_into(sig):
        dst_kif = sig.kif[:, slice(*c.dst.view)]
        I_dst = dst_kif[0] + dst_kif[1]
        hi = np.max([need_full[1, sl] for sl in _spans(c.dst)], axis=0)
        parts: list[np.ndarray] = []
        for src in (c.src, c.alt_src):
            if src is not None:
                prov_src = _provide(fsm, src.name, down, up)
                parts.extend(prov_src[:, sl] for sl in _spans(src))
        supply = np.max(parts, axis=0)
        k = np.where(hi > I_dst, dst_kif[0], supply[0])
        _acc(res, c.dst, _wrap(supply, np.array([k, I_dst - k, dst_kif[2]], dtype=np.int64)))
    return res


def narrow_internal_signals(fsm: FSM) -> FSM:
    """Two-flow based narrowing of internal wires and registers."""
    subs = {k: narrow_internal_signals(sub) for k, sub in fsm.submodules.items()}
    sigs = fsm._signals
    up = {s.name: _to_up(s.kif) for s in fsm.out_signals}
    down = {s.name: _to_dn(s.kif) for s in fsm.inp_signals}
    for t in fsm.logic:
        if (s := f'INTERNAL_{t}_inp') in sigs:
            up[s] = _to_up(sigs[s].kif)
        if (s := f'INTERNAL_{t}_outp') in sigs:
            down[s] = _to_dn(sigs[s].kif)
    comb_io = set(up) | set(down)
    for k, pm in fsm.sub_insts:
        for p in (*subs[k].inp_signals, *subs[k].out_signals):
            if p.width > 0 and not sigs[n := pm[p.name]].exposed:
                up[n], down[n] = _to_up(p.kif), _to_dn(p.kif)

    dyn_views = {s.rst_if for s in sigs.values() if s.rst_if is not None and s.rst_if._dynamic_bias is not None}
    for c in fsm.conns:
        dyn_views.update(s for s in (c.src, c.dst, c.enable_if, c.alt_src) if s is not None and s._dynamic_bias is not None)

    new_precs: dict[str, tuple[Precision, ...]] = {}
    has_zero = False
    for n, sig in sigs.items():
        if sig.exposed or n in comb_io:
            continue
        old_kif = sig.kif
        prov, (k1, hi, f1) = _provide(fsm, n, down, up), _demand(fsm, n, up)
        k = np.where(hi > prov[0] + prov[1], prov[0], prov[0] | k1)
        w = _wrap(prov, np.array([k, hi - k, f1], dtype=np.int64))
        for s in dyn_views:
            if s.name == n:
                i0, step = s.view[0], s._dynamic_bias[1]  # type: ignore[index]
                idx = np.arange(w.shape[1] - i0) % step
                joined = np.broadcast_to(_EMPTY, (3, step)).copy()
                np.maximum.at(joined.T, idx, w[:, i0:].T)
                w[:, i0:] = joined[:, idx]
        kif = np.where(w.sum(0) > 0, w, 0)
        if kif.sum() == 0 and np.all(prov.sum(0) <= 0):
            kif = np.where((hi + f1 > 0) & (old_kif.sum(0) == 1), old_kif, 0)
        if not np.array_equal(kif, old_kif):
            new_precs[n] = tuple(Precision(bool(s), int(iv), int(fv)) for s, iv, fv in kif.T)
            has_zero = has_zero or bool((kif.sum(0) == 0).any())

    if not new_precs and all(subs[k] is fsm.submodules[k] for k in subs):
        return fsm

    cur = copy(fsm)
    cur._has_emu, cur.submodules = False, subs
    for name, precs in new_precs.items():
        out = copy(cur._signals[name])
        out._precisions = precs
        if out._rst_to is not None:
            out._rst_to = tuple(0.0 if p.width == 0 else float(_quantize(v, *p)) for v, p in zip(out._rst_to, precs))
        out.__dict__.pop('kif', None)
        cur.replace(name, out, _in_place=True)

    return narrow_internal_signals(propagate_constants(cur) if has_zero else cur)

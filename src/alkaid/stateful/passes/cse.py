"""Common-subexpression elimination over FSM combinational logic blocks and submodules."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from ..ordering import topo_check_and_sort
from .const_prop import propagate_constants

if TYPE_CHECKING:
    from ...types import CombLogic
    from ..fsm import FSM, Signal


def _sig_key(sig: Signal | None) -> tuple | None:
    if sig is None:
        return None
    dyn = None if sig._dynamic_bias is None else (_sig_key(sig._dynamic_bias[0]), sig._dynamic_bias[1])
    return (sig.name, sig.view, dyn)


def _input_wiring(fsm: FSM, name: str) -> tuple:
    entries = []
    for c in fsm.writes_into(f'INTERNAL_{name}_inp'):
        dyn = None if c.dst._dynamic_bias is None else (_sig_key(c.dst._dynamic_bias[0]), c.dst._dynamic_bias[1])
        entries.append((c.dst.view, dyn, _sig_key(c.src), _sig_key(c.enable_if), _sig_key(c.alt_src)))
    return tuple(sorted(entries, key=lambda e: e[0]))


def common_subexpression_elimination(
    fsm: FSM,
    _pools: tuple[dict[CombLogic, CombLogic], dict[FSM, FSM]] | None = None,
) -> FSM:
    """Merge duplicate CombLogic/submodule evaluations and collapse equal definitions to shared pointers."""
    from ..fsm import Signal, _comb_io_signals

    comb_pool, sub_pool = ({}, {}) if _pools is None else _pools
    logic = {k: comb_pool.setdefault(c, c) for k, c in fsm.logic.items()}
    subs = {
        k: sub_pool.setdefault(csub := common_subexpression_elimination(sub, (comb_pool, sub_pool)), csub)
        for k, sub in fsm.submodules.items()
    }
    key_pool: dict[FSM, str] = {}
    remap = {k: key_pool.setdefault(sub, k) for k, sub in subs.items()}
    sub_insts = tuple((remap[k], pm) for k, pm in fsm.sub_insts)
    subs = {k: subs[k] for k in dict.fromkeys(k for k, _ in sub_insts)}

    cur = fsm
    if (
        any(logic[k] is not fsm.logic[k] for k in logic)
        or sub_insts != fsm.sub_insts
        or len(subs) != len(fsm.submodules)
        or any(subs[k] is not fsm.submodules[k] for k in subs)
    ):
        cur = copy(fsm)
        cur._has_emu = False
        cur.logic, cur.submodules, cur.sub_insts = logic, subs, sub_insts

    merged = False
    while True:
        seen: dict[tuple[CombLogic, tuple], str] = {}
        pairs = [
            (name, prev)
            for name, comb in cur.logic.items()
            if (prev := seen.setdefault((comb, _input_wiring(cur, name)), name)) != name
        ]
        seen_sub: dict[tuple[str, tuple[str, ...]], int] = {}
        sub_pairs = [
            (i, prev_i)
            for i, (k, pm) in enumerate(cur.sub_insts)
            if not (sub := cur.submodules[k]).larp
            and not any((s := cur.signals.get(pm[p.name])) is not None and s.exposed for p in sub.out_signals)
            and (prev_i := seen_sub.setdefault((k, tuple(pm[p.name] for p in sub.inp_signals)), i)) != i
        ]
        if not pairs and not sub_pairs:
            break
        merged = True
        if cur is fsm:
            cur = copy(fsm)
            cur._has_emu = False
        if pairs:
            dropped = {old for old, _ in pairs}
            drop_inps = {f'INTERNAL_{old}_inp' for old in dropped}
            cur.logic = {k: v for k, v in cur.logic.items() if k not in dropped}
            cur.comb_conns = tuple(c for c in cur.comb_conns if c.dst.name not in drop_inps)
            cur.reg_conns = tuple(c for c in cur.reg_conns if c.dst.name not in drop_inps)
            for old, keep in pairs:
                keep_out = f'INTERNAL_{keep}_outp'
                if keep_out not in cur.signals:
                    cur.add_signal(_comb_io_signals(keep, cur.logic[keep])[1])
                cur.replace(f'INTERNAL_{old}_outp', keep_out, _in_place=True)
        for old_i, keep_i in sub_pairs:
            sub = cur.submodules[cur.sub_insts[old_i][0]]
            old_pm, keep_pm = cur.sub_insts[old_i][1], cur.sub_insts[keep_i][1]
            for p in sub.out_signals:
                if keep_pm[p.name] not in cur.signals:
                    cur.add_signal(Signal(keep_pm[p.name], False, p._precisions, reg=False))
                cur.replace(old_pm[p.name], keep_pm[p.name], _in_place=True)
        if sub_pairs:
            drop_i = {i for i, _ in sub_pairs}
            cur.sub_insts = tuple(si for i, si in enumerate(cur.sub_insts) if i not in drop_i)
            cur.submodules = {k: cur.submodules[k] for k in dict.fromkeys(k for k, _ in cur.sub_insts)}

    if not merged:
        return cur
    cur.comb_conns = tuple(topo_check_and_sort(cur.comb_conns))
    return propagate_constants(cur)

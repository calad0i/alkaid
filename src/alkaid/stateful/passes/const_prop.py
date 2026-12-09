from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from typing import TYPE_CHECKING

from ...types import Precision
from ..ordering import topo_check_and_sort

if TYPE_CHECKING:
    from ..fsm import FSM, Conn, Signal


def _clean_signal(sig: Signal, const_map: Mapping[str, Signal], memo: dict[int, Signal]) -> Signal:
    cached = memo.get(id(sig))
    if cached is not None:
        return cached
    if sig.name in const_map:
        base = const_map[sig.name][sig.view[0] : sig.view[1]]
        memo[id(sig)] = base
        return base
    rst_if = _clean_signal(sig.rst_if, const_map, memo) if sig.rst_if is not None else None
    if rst_if is not None and (rst_if.width == 0 or sig.raw.width == 0):
        rst_if = None
    dyn = sig._dynamic_bias
    if dyn is not None:
        idx = _clean_signal(dyn[0], const_map, memo)
        dyn = None if idx.width == 0 or sig.width == 0 else (idx, dyn[1])
    reg = False if sig.raw.width == 0 else sig.reg
    rst_to = None if sig.raw.width == 0 else sig._rst_to
    out = sig
    if rst_if is not sig.rst_if or rst_to is not sig._rst_to or dyn is not sig._dynamic_bias or reg != sig.reg:
        out = copy(sig)
        out.rst_if = rst_if
        out._rst_to = rst_to
        out._dynamic_bias = dyn
        out.reg = reg
    memo[id(sig)] = out
    return out


def _referenced_names(conns: Sequence[Conn], extra: Iterable[Signal] = ()) -> set[str]:
    names: set[str] = set()
    seen: set[int] = set()

    def _visit(sig: Signal | None):
        if sig is None or id(sig) in seen:
            return
        seen.add(id(sig))
        names.add(sig.name)
        _visit(sig.rst_if)
        if sig._dynamic_bias is not None:
            _visit(sig._dynamic_bias[0])

    for conn in conns:
        for sig in (conn.src, conn.dst, conn.enable_if, conn.alt_src):
            _visit(sig)
    for sig in extra:
        _visit(sig)
    return names


def propagate_constants(fsm: FSM) -> FSM:
    """Fold constant/zero-bit CombLogic blocks, drop dead/zero-bit internals, and preserve exposed ports."""
    from ..fsm import Conn, Signal

    signals = fsm.signals
    seen_deps: set[int] = set()

    def _mark_deps(sig: Signal | None):
        if sig is None or id(sig) in seen_deps:
            return
        seen_deps.add(id(sig))
        for dep in (sig.rst_if, sig._dynamic_bias[0] if sig._dynamic_bias is not None else None):
            if dep is not None:
                dep.read()
                if dep.name in signals:
                    signals[dep.name].read()
                _mark_deps(dep)

    for sig in signals.values():
        _mark_deps(sig)
    for conn in fsm.comb_conns + fsm.reg_conns:
        for sig in (conn.src, conn.dst, conn.enable_if, conn.alt_src):
            _mark_deps(sig)

    _logic = dict(fsm.logic)
    orig_comb_conns = fsm.comb_conns
    const_map: dict[str, Signal] = {}
    dropped_inp: set[str] = set()
    for name, comb in fsm.logic.items():
        if comb.inp_kifs.sum() != 0 and comb.out_kifs.sum() != 0:
            continue
        del _logic[name]
        dropped_inp.add(f'INTERNAL_{name}_inp')
        precisions = tuple(qint.kif for qint in comb.out_qint)
        if comb.out_kifs.sum() > 0:
            rst_to = tuple(map(float, comb([0.0] * comb.shape[0], quantize=False)))
            const_map[f'INTERNAL_{name}_outp'] = Signal(
                f'INTERNAL_{name}_const', exposed=False, precisions=precisions, rst_to=rst_to, reg=True, mode='r'
            )
        else:
            const_map[f'INTERNAL_{name}_outp'] = Signal(
                f'INTERNAL_{name}_outp', exposed=False, precisions=precisions, reg=False, mode='r'
            )

    memo: dict[int, Signal] = {}
    exposed_by_name = {name: _clean_signal(sig, const_map, memo) for name, sig in signals.items() if sig.exposed}
    orig_order = tuple(signals)

    cur_conns = list(fsm.comb_conns + fsm.reg_conns)
    taken = _referenced_names(cur_conns, exposed_by_name.values()) | {s.name for s in const_map.values()}
    const_wires: dict[str, Signal] = {}
    alias_conns: list[Conn] = []

    def _to_wire(sig: Signal) -> Signal:
        w_raw = const_wires.get(sig.name)
        if w_raw is None:
            w_name = f'{sig.name}_wire'
            while w_name in taken:
                w_name = f'_{w_name}'
            taken.add(w_name)
            raw = sig.raw
            w_raw = Signal(w_name, exposed=False, precisions=raw.precisions, reg=False, mode='rw')
            const_wires[sig.name] = w_raw
            alias_conns.append(Conn(raw, w_raw))
        return w_raw[sig.view[0] : sig.view[1]]

    def _make_conn(src: Signal, dst: Signal, enable_if: Signal | None = None, alt_src: Signal | None = None) -> Conn:
        if alt_src is not None and src.reg != alt_src.reg:
            if src.reg:
                src = _to_wire(src)
            else:
                alt_src = _to_wire(alt_src)
        return Conn(src, dst, enable_if=enable_if, alt_src=alt_src)

    while True:
        next_conns: list[Conn] = []
        for conn in cur_conns:
            if conn.dst.name in dropped_inp:
                continue
            dst = _clean_signal(conn.dst, const_map, memo)
            if dst.width == 0:
                continue
            en = _clean_signal(conn.enable_if, const_map, memo) if conn.enable_if is not None else None
            if en is not None and en.width == 0:
                if conn.alt_src is None:
                    continue
                next_conns.append(Conn(_clean_signal(conn.alt_src, const_map, memo), dst))
                continue
            src = _clean_signal(conn.src, const_map, memo)
            alt = _clean_signal(conn.alt_src, const_map, memo) if conn.alt_src is not None else None
            next_conns.append(_make_conn(src, dst, enable_if=en, alt_src=alt))

        used = _referenced_names(next_conns, exposed_by_name.values())
        dead = [name for name in _logic if f'INTERNAL_{name}_outp' not in used]
        cur_conns = next_conns
        if not dead:
            break
        for name in dead:
            del _logic[name]
            dropped_inp.add(f'INTERNAL_{name}_inp')

    zero_sizes = [
        sig.size
        for conn in cur_conns
        for sig in (conn.src, conn.alt_src)
        if sig is not None and not sig.exposed and sig.width == 0
    ]
    if zero_sizes:
        max_size = max(zero_sizes)
        used = _referenced_names(cur_conns, exposed_by_name.values())
        zero_name = 'INTERNAL_ZERO'
        while zero_name in used or zero_name in taken:
            zero_name = f'_{zero_name}'
        taken.add(zero_name)
        zero_sig = Signal(
            zero_name,
            exposed=False,
            precisions=(Precision(False, 1, 0),) * max_size,
            rst_to=(0.0,) * max_size,
            reg=True,
            mode='r',
        )
        cur_conns = [
            _make_conn(
                zero_sig[0 : conn.src.size] if not conn.src.exposed and conn.src.width == 0 else conn.src,
                conn.dst,
                enable_if=conn.enable_if,
                alt_src=(
                    zero_sig[0 : conn.alt_src.size]
                    if conn.alt_src is not None and not conn.alt_src.exposed and conn.alt_src.width == 0
                    else conn.alt_src
                ),
            )
            for conn in cur_conns
        ]

    if alias_conns:
        final_used = _referenced_names(cur_conns, exposed_by_name.values())
        cur_conns = [c for c in alias_conns if c.dst.name in final_used] + cur_conns

    new_comb_conns = tuple(c for c in cur_conns if not c.clocked)
    if new_comb_conns != orig_comb_conns:
        new_comb_conns = tuple(topo_check_and_sort(new_comb_conns))

    fsm.logic = _logic
    fsm.comb_conns = new_comb_conns
    fsm.reg_conns = tuple(c for c in cur_conns if c.clocked)

    fsm._set_signals(cur_conns)
    fsm._signals = {name: fsm._signals[name] for name in orig_order if name in fsm._signals} | fsm._signals

    orphans: dict[str, Signal] = {}

    def _add_orphan(sig: Signal | None):
        if sig is None or sig.name in fsm._signals or sig.name in orphans:
            return
        orphans[sig.name] = sig.raw
        _add_orphan(sig.rst_if)
        if sig._dynamic_bias is not None:
            _add_orphan(sig._dynamic_bias[0])

    for sig in exposed_by_name.values():
        _add_orphan(sig)

    fsm.orphan_signals = tuple(orphans.values())
    fsm._has_emu = False
    return fsm

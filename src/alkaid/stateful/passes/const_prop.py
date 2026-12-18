from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from typing import TYPE_CHECKING

import numpy as np

from ...trace.ops import _quantize
from ...types import CombLogic, Precision
from ..ordering import topo_check_and_sort

if TYPE_CHECKING:
    from ..fsm import FSM, Conn, Signal


def _strip_zero_width(sig: Signal, memo: dict[int, Signal]) -> Signal:
    if (cached := memo.get(id(sig))) is not None:
        return cached
    rst_if = _strip_zero_width(sig.rst_if, memo) if sig.rst_if is not None else None
    if rst_if is not None and (rst_if.width == 0 or sig.raw.width == 0):
        rst_if = None
    dyn = None
    if sig._dynamic_bias is not None:
        idx = _strip_zero_width(sig._dynamic_bias[0], memo)
        dyn = None if idx.width == 0 or sig.width == 0 else (idx, sig._dynamic_bias[1])
    reg = False if sig.raw.width == 0 else sig.reg
    rst_to = None if sig.raw.width == 0 else sig._rst_to
    out = sig
    if rst_if is not sig.rst_if or rst_to is not sig._rst_to or dyn is not sig._dynamic_bias or reg != sig.reg:
        out = copy(sig)
        out.rst_if, out._rst_to, out._dynamic_bias, out.reg = rst_if, rst_to, dyn, reg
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

    orig = fsm
    subs = {k: propagate_constants(sub) for k, sub in fsm.submodules.items()}
    fsm = copy(fsm)
    fsm.logic = dict(fsm.logic)
    fsm.submodules = subs
    orig_comb_conns = fsm.comb_conns
    orig_order = tuple(fsm.signals)

    for name, comb in list(fsm.logic.items()):
        if comb.inp_kifs.sum() == 0 and comb.out_kifs.sum() > 0:
            del fsm.logic[name]
            rst_to = tuple(map(float, comb([0.0] * comb.shape[0], quantize=False)))
            const_sig = Signal(
                f'INTERNAL_{name}_const',
                exposed=False,
                precisions=tuple(qint.kif for qint in comb.out_qint),
                rst_to=rst_to,
                reg=True,
                mode='r',
            )
            fsm.add_signal(const_sig)
            fsm.replace(f'INTERNAL_{name}_outp', const_sig, _in_place=True)

    dropped_inp = {f'INTERNAL_{k}_inp' for k, c in list(fsm.logic.items()) if c.out_kifs.sum() == 0} | {
        s for s in fsm.signals if s.startswith('INTERNAL_') and s.endswith('_inp') and s[9:-4] not in fsm.logic
    }
    for k in [name for name, c in fsm.logic.items() if c.out_kifs.sum() == 0]:
        del fsm.logic[k]

    signals = fsm.signals
    memo: dict[int, Signal] = {}
    exposed = [_strip_zero_width(sig, memo) for sig in signals.values() if sig.exposed]
    sub_bound = [signals[t] for t in dict.fromkeys(v for _, pm in fsm.sub_insts for v in pm.values()) if t in signals]
    roots = (*exposed, *sub_bound)
    cur_conns = list(fsm.conns)
    taken = _referenced_names(cur_conns, roots)
    const_wires: dict[str, Signal] = {}
    alias_conns: list[Conn] = []

    def _to_wire(sig: Signal) -> Signal:
        if (w_raw := const_wires.get(sig.name)) is None:
            w_name = f'{sig.name}_wire'
            while w_name in taken:
                w_name = f'_{w_name}'
            taken.add(w_name)
            w_raw = Signal(w_name, exposed=False, precisions=sig.raw.precisions, reg=False, mode='rw')
            const_wires[sig.name] = w_raw
            alias_conns.append(Conn(sig.raw, w_raw))
        return w_raw[sig.view[0] : sig.view[1]]

    def _make_conn(src: Signal, dst: Signal, enable_if: Signal | None = None, alt_src: Signal | None = None) -> Conn:
        if alt_src is not None and src.reg != alt_src.reg:
            src, alt_src = (_to_wire(src), alt_src) if src.reg else (src, _to_wire(alt_src))
        return Conn(src, dst, enable_if=enable_if, alt_src=alt_src)

    while True:
        next_conns: list[Conn] = []
        for conn in cur_conns:
            if conn.dst.name in dropped_inp:
                continue
            dst = _strip_zero_width(conn.dst, memo)
            if dst.width == 0:
                continue
            en = _strip_zero_width(conn.enable_if, memo) if conn.enable_if is not None else None
            if en is not None and en.width == 0:
                if conn.alt_src is not None:
                    next_conns.append(Conn(_strip_zero_width(conn.alt_src, memo), dst))
                continue
            src = _strip_zero_width(conn.src, memo)
            alt = _strip_zero_width(conn.alt_src, memo) if conn.alt_src is not None else None
            next_conns.append(_make_conn(src, dst, enable_if=en, alt_src=alt))

        used = _referenced_names(next_conns, roots)
        dead = [name for name in fsm.logic if f'INTERNAL_{name}_outp' not in used]
        cur_conns = next_conns
        if not dead:
            break
        for name in dead:
            del fsm.logic[name]
            dropped_inp.add(f'INTERNAL_{name}_inp')

    zero_srcs = [s for c in cur_conns for s in (c.src, c.alt_src) if s is not None and not s.exposed and s.width == 0]
    if zero_srcs:
        max_size = max(s.size for s in zero_srcs)
        used = _referenced_names(cur_conns, roots)
        zero_name = 'INTERNAL_ZERO'
        while zero_name in used or zero_name in taken:
            zero_name = f'_{zero_name}'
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
                zero_sig[0 : c.src.size] if not c.src.exposed and c.src.width == 0 else c.src,
                c.dst,
                enable_if=c.enable_if,
                alt_src=(
                    zero_sig[0 : c.alt_src.size]
                    if c.alt_src is not None and not c.alt_src.exposed and c.alt_src.width == 0
                    else c.alt_src
                ),
            )
            for c in cur_conns
        ]

    if alias_conns:
        final_used = _referenced_names(cur_conns, roots)
        cur_conns = [c for c in alias_conns if c.dst.name in final_used] + cur_conns

    new_comb_conns = tuple(c for c in cur_conns if not c.clocked)
    if new_comb_conns != orig_comb_conns:
        new_comb_conns = tuple(topo_check_and_sort(new_comb_conns))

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

    for sig in exposed:
        _add_orphan(sig)

    fsm.orphan_signals = tuple(orphans.values())
    if (
        fsm.logic == orig.logic
        and fsm.comb_conns == orig.comb_conns
        and fsm.reg_conns == orig.reg_conns
        and fsm.orphan_signals == orig.orphan_signals
        and all(subs[k] is orig.submodules[k] for k in subs)
    ):
        return orig
    fsm._has_emu = False
    return fsm


def _specialize_comb(comb: CombLogic, fixed: Mapping[int, float]) -> CombLogic:
    from ...trace.fixed_variable import HWConfig
    from ...trace.fixed_variable_array import FVArray
    from ...trace.passes import _fast_optimize
    from ...trace.tracer import trace

    live = {op.data[0] for op in comb.ops if op.opcode == -1}
    hw, qints = HWConfig(comb.adder_size, comb.carry_size, -1), comb.inp_qint
    raw = list(np.asarray(FVArray.from_lhs(*np.array(qints).T, hwconf=hw, latency=comb.inp_latency).as_new()))
    inp_v = [0.0 if (i in fixed or i not in live) else v for i, v in enumerate(raw)]
    op_v = [float(_quantize(fixed[i], *qints[i].kif)) if i in fixed else inp_v[i] for i in range(len(raw))]
    traced = trace(FVArray(np.array(inp_v, dtype=object), hwconf=hw), comb(op_v, quantize=False), optimize=False)
    return _fast_optimize(traced, keep_dead_inputs=True)


def fold_invariant_lanes(fsm: FSM) -> FSM:
    """Fold combinational logic lanes fed by partial invariant signals across ``fsm`` and its submodules."""
    from ..fsm import _comb_io_signals

    subs = {k: fold_invariant_lanes(sub) for k, sub in fsm.submodules.items()}
    const: dict[tuple[str, int], float] = {
        (s.name, i): float(v)
        for s in fsm.signals.values()
        if s.reg and not s.exposed and not fsm.writes_into(s) and s.rst_if is None and s.rst_to is not None
        for i, v in enumerate(s.rst_to)
    }

    logic = dict(fsm.logic)
    changed = False
    while True:
        prev = len(const)
        for sig in fsm.signals.values():
            writes = fsm.writes_into(sig)
            if any(c.dst._dynamic_bias is not None or c.enable_if is not None for c in writes):
                continue
            for c in writes:
                if c.src._dynamic_bias is not None:
                    continue
                for off, prec in enumerate(c.dst.precisions):
                    lane = c.dst.view[0] + off
                    if sum(w.dst.view[0] <= lane < w.dst.view[1] for w in writes) != 1:
                        continue
                    if (val := const.get((c.src.name, c.src.view[0] + off))) is None:
                        continue
                    qval = float(_quantize(val, *prec))
                    if not c.clocked or (c.dst.rst_if is None and c.dst.rst_to is not None and c.dst.rst_to[off] == qval):
                        const[sig.name, lane] = qval

        step_changed = False
        for name, comb in list(logic.items()):
            inp_name, out_name = f'INTERNAL_{name}_inp', f'INTERNAL_{name}_outp'
            live = {op.data[0] for op in comb.ops if op.opcode == -1}
            fixed = (
                {i: 0.0 for i in live}
                if not fsm.writes_into(inp_name)
                else {i: const[inp_name, i] for i in live if (inp_name, i) in const}
            )
            if not fixed:
                continue
            spec = _specialize_comb(comb, fixed)
            if spec != comb:
                logic[name] = comb = spec
                changed = step_changed = True
            for lane, idx in enumerate(comb.out_idxs):
                if (op := comb.ops[idx]).opcode == 5:
                    const[out_name, lane] = float(op.data[0] * op.qint.step)
        if not step_changed and len(const) == prev:
            break

    if not changed:
        if all(subs[k] is fsm.submodules[k] for k in subs):
            return fsm
        out = copy(fsm)
        out._has_emu = False
        out.submodules = subs
        return out

    cur = copy(fsm)
    cur._has_emu = False
    cur.logic, cur.submodules = dict(logic), subs
    for name, comb in logic.items():
        if comb != fsm.logic[name]:
            for sig in _comb_io_signals(name, comb):
                cur.replace(sig.name, sig, _in_place=True)
    return propagate_constants(cur)

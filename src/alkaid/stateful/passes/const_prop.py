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
    attrs = {} if sig.raw.width == 0 else sig.attrs
    out = sig
    if (
        rst_if is not sig.rst_if
        or rst_to is not sig._rst_to
        or dyn is not sig._dynamic_bias
        or reg != sig.reg
        or attrs != sig.attrs
    ):
        out = copy(sig)
        out.rst_if, out._rst_to, out._dynamic_bias, out.reg, out.attrs = rst_if, rst_to, dyn, reg, attrs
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
    orig_io = (*fsm._inp_signal_names, *fsm._out_signal_names)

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
            fsm.replace(f'INTERNAL_{name}_outp', const_sig, _in_place=True)

    dropped_inp = {f'INTERNAL_{k}_inp' for k, c in list(fsm.logic.items()) if c.out_kifs.sum() == 0} | {
        s for s in fsm.signals if s.startswith('INTERNAL_') and s.endswith('_inp') and s[9:-4] not in fsm.logic
    }
    for k in [name for name, c in fsm.logic.items() if c.out_kifs.sum() == 0]:
        del fsm.logic[k]

    signals = fsm.signals
    memo: dict[int, Signal] = {}
    sub_bound = {n for _, pm in fsm.sub_insts for n in pm.values()}
    roots = [_strip_zero_width(s, memo) for s in signals.values() if s.exposed or s.name in sub_bound]
    cur_conns = list(fsm.conns)
    taken = _referenced_names(cur_conns, roots)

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
            next_conns.append(Conn(src, dst, enable_if=en, alt_src=alt))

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
            Conn(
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

    new_comb_conns = tuple(c for c in cur_conns if not c.clocked)
    if new_comb_conns != orig_comb_conns:
        new_comb_conns = tuple(topo_check_and_sort(new_comb_conns))

    fsm.comb_conns = new_comb_conns
    fsm.reg_conns = tuple(c for c in cur_conns if c.clocked)
    fsm._set_signals(fsm.conns, tuple(roots), orig_io)
    if (
        fsm.logic == orig.logic
        and fsm.comb_conns == orig.comb_conns
        and fsm.reg_conns == orig.reg_conns
        and fsm._signals == orig._signals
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
    from ..fsm import Signal, _bind_ports, _comb_io_signals

    memo: dict[tuple[int, tuple[tuple[tuple[str, int], float], ...]], tuple[FSM, dict[tuple[str, int], float]]] = {}

    def _fold(fsm: FSM, preset: tuple[tuple[tuple[str, int], float], ...]) -> tuple[FSM, dict[tuple[str, int], float]]:
        if (cached := memo.get((id(fsm), preset))) is not None:
            return cached

        preset_map = dict(preset)
        demoted = [p for p in fsm.inp_signals if p.size > 0 and all((p.name, i) in preset_map for i in range(p.size))]
        cur = copy(fsm) if demoted else fsm
        for p in demoted:
            rst = tuple(preset_map[p.name, i] for i in range(p.size))
            cur.replace(p.name, Signal(p.name, False, p.precisions, rst_to=rst, reg=True), _in_place=True)

        const: dict[tuple[str, int], float] = dict(preset_map)
        for s in cur.signals.values():
            if s.reg and not s.exposed and 'w' not in s.mode and s.rst_if is None and s.rst_to is not None:
                for i, v in enumerate(s.rst_to):
                    const[s.name, i] = float(v)

        logic = dict(cur.logic)
        logic_changed = False
        inst_subs = [cur.submodules[k] for k, _ in cur.sub_insts]
        inst_presets: list[tuple[tuple[tuple[str, int], float], ...] | None] = [None] * len(cur.sub_insts)
        while True:
            prev = len(const)
            for sig in cur.signals.values():
                writes = cur.writes_into(sig)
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
                    if not cur.writes_into(inp_name)
                    else {i: const[inp_name, i] for i in live if (inp_name, i) in const}
                )
                if fixed:
                    spec = _specialize_comb(comb, fixed)
                    if spec != comb:
                        logic[name] = comb = spec
                        logic_changed = step_changed = True
                for lane, idx in enumerate(comb.out_idxs):
                    if idx < 0:
                        const[out_name, lane] = 0.0
                    elif (op := comb.ops[idx]).opcode == 5:
                        scale = (2.0 ** comb.out_shifts[lane]) * (-1.0 if comb.out_negs[lane] else 1.0)
                        const[out_name, lane] = float(op.data[0] * op.qint.step * scale)

            for idx, (k, pm) in enumerate(cur.sub_insts):
                orig_sub = cur.submodules[k]
                if orig_sub.larp:
                    continue
                sub_in_list: list[tuple[tuple[str, int], float]] = []
                for p in orig_sub.inp_signals:
                    for i, prec in enumerate(p.precisions):
                        if (v := const.get((pm[p.name], i))) is not None:
                            sub_in_list.append(((p.name, i), float(_quantize(v, *prec))))
                sub_in = tuple(sub_in_list)
                if sub_in == inst_presets[idx]:
                    continue
                inst_presets[idx] = sub_in
                sub_opt, sub_const = _fold(orig_sub, sub_in)
                inst_subs[idx] = sub_opt
                for p in sub_opt.out_signals:
                    parent_precs = cur.signals[pm[p.name]].precisions
                    for i in range(p.size):
                        if (v := sub_const.get((p.name, i))) is not None:
                            const[pm[p.name], i] = float(_quantize(v, *parent_precs[i]))

            if not step_changed and len(const) == prev:
                break

        subs_changed = any(s is not cur.submodules[k] for (k, _), s in zip(cur.sub_insts, inst_subs))
        if not demoted and not logic_changed and not subs_changed:
            memo[id(fsm), preset] = (fsm, const)
            return fsm, const

        new_subs: dict[str, FSM] = {}
        new_insts: list[tuple[str, dict[str, str]]] = []
        key_by_id: dict[int, str] = {}
        for (k, pm), sub_opt in zip(cur.sub_insts, inst_subs):
            if (new_k := key_by_id.get(id(sub_opt))) is None:
                new_k, seq = k, 0
                while new_k in new_subs or (new_k != k and new_k in cur.submodules):
                    new_k, seq = f'{k}_{seq}', seq + 1
                key_by_id[id(sub_opt)] = new_k
                new_subs[new_k] = sub_opt
            new_insts.append((new_k, _bind_ports(sub_opt, pm)))

        out = copy(cur)
        out._has_emu = False
        out.logic, out.submodules, out.sub_insts = dict(logic), new_subs, tuple(new_insts)
        for name, comb in logic.items():
            if comb != cur.logic[name]:
                for sig in _comb_io_signals(name, comb):
                    out.replace(sig.name, sig, _in_place=True)
        if (
            demoted
            or logic_changed
            or any(len(s.inp_signals) != len(cur.submodules[k].inp_signals) for (k, _), s in zip(cur.sub_insts, inst_subs))
        ):
            out = propagate_constants(out)
        memo[id(fsm), preset] = (out, const)
        return out, const

    return _fold(fsm, ())[0]

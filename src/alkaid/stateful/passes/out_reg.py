from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..fsm import FSM, Signal


def demote_output_regs(fsm: FSM) -> FSM:
    """Replace registered output ports with internal registers driving output wires."""
    subs = tuple(demote_output_regs(sub) for sub in fsm.submodules)
    out_regs = [s for s in fsm.out_signals if s.reg]
    if not out_regs:
        if all(ns is os for ns, os in zip(subs, fsm.submodules)):
            return fsm
        out = copy(fsm)
        out.submodules = subs
        return out
    from ..fsm import FSM, Conn, Signal

    taken = {s.lower() for s in fsm.signals}
    renamed: dict[str, str] = {}
    for s in out_regs:
        name = f'{s.name}_reg'
        while name.lower() in taken:
            name += '0'
        taken.add(name.lower())
        renamed[s.name] = name

    def _remap(s: Signal) -> Signal:
        s = copy(s)
        if s.name in renamed:
            s.name, s.exposed, s.schedule = renamed[s.name], False, None
        if s.rst_if is not None:
            s.rst_if = _remap(s.rst_if)
        if s._dynamic_bias is not None:
            s._dynamic_bias = (_remap(s._dynamic_bias[0]), s._dynamic_bias[1])
        return s

    conns = [
        Conn(
            _remap(c.src),
            _remap(c.dst),
            _remap(c.enable_if) if c.enable_if is not None else None,
            _remap(c.alt_src) if c.alt_src is not None else None,
        )
        for c in fsm.comb_conns + fsm.reg_conns
    ] + [Conn(_remap(s), Signal(s.name, True, s._precisions, reg=False, schedule=s.schedule, mode='w')) for s in out_regs]
    return FSM(
        dict(fsm.logic),
        tuple(conns),
        tuple(_remap(s) for s in fsm.orphan_signals),
        _sorted=True,
        name=fsm.name,
        submodules=subs,
        larp=fsm.larp,
        _signal_order=fsm._signals,
    )

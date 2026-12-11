from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..fsm import FSM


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

    cur = copy(fsm)
    cur.submodules = subs
    taken = {s.lower() for s in cur.signals}
    tail: list[Conn] = []
    for orig in out_regs:
        name = f'{orig.name}_reg'
        while name.lower() in taken:
            name += '0'
        taken.add(name.lower())
        reg = copy(orig)
        reg.name, reg.exposed, reg.schedule = name, False, None
        cur.add_signal(reg)
        cur.replace(orig, reg, _in_place=True)
        tail.append(Conn(reg, Signal(orig.name, True, orig._precisions, reg=False, schedule=orig.schedule, mode='w')))
    return FSM(
        dict(cur.logic),
        cur.conns + tuple(tail),
        cur.orphan_signals,
        _sorted=True,
        name=cur.name,
        submodules=subs,
        larp=cur.larp,
        _signal_order=fsm._signals,
    )

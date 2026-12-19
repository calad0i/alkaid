from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..fsm import FSM


def demote_output_regs(fsm: FSM) -> FSM:
    """Replace registered output ports with internal registers driving output wires."""
    subs = {k: demote_output_regs(sub) for k, sub in fsm.submodules.items()}
    out_regs = [s for s in fsm.out_signals if s.reg]
    if not out_regs:
        if all(subs[k] is fsm.submodules[k] for k in subs):
            return fsm
        out = copy(fsm)
        out._has_emu = False
        out.submodules = subs
        return out
    from ..fsm import FSM, Conn, Signal

    cur = copy(fsm)
    cur._has_emu = False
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
        cur.replace(orig, reg, _in_place=True)
        tail.append(Conn(reg, Signal(orig.name, True, orig._precisions, reg=False, schedule=orig.schedule, mode='w')))
    return FSM(
        dict(cur.logic),
        cur.conns + tuple(tail),
        tuple(cur._signals.values()),
        _optimized=True,
        name=cur.name,
        submodules=subs,
        larp=cur.larp,
        _io_order=(*fsm._inp_signal_names, *fsm._out_signal_names),
        sub_insts=cur.sub_insts,
        meta=cur.meta,
    )

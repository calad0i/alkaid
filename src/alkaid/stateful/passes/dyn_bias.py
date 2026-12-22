from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from ..ordering import topo_check_and_sort

if TYPE_CHECKING:
    from ..fsm import FSM, Signal


def _bias_depth(sig: Signal) -> int:
    d = 0
    while sig._dynamic_bias is not None:
        d += 1
        sig = sig._dynamic_bias[0]
    return d


def unnest_dynamic_bias(fsm: FSM) -> FSM:
    """Hoist nested dynamic-bias index views into dedicated combinational wires."""
    subs = {k: unnest_dynamic_bias(sub) for k, sub in fsm.submodules.items()}
    roots = {s.rst_if for s in fsm.signals.values() if s.rst_if is not None}
    for c in fsm.conns:
        roots.update(s for s in (c.src, c.dst, c.enable_if, c.alt_src) if s is not None)
    nested: set[Signal] = set()
    for cur in roots:
        while cur._dynamic_bias is not None:
            cur = cur._dynamic_bias[0]
            if cur._dynamic_bias is not None:
                nested.add(cur)
    if not nested:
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
    for idx in sorted(nested, key=lambda s: (-_bias_depth(s), s.name, s.view)):
        name = f'{idx.name}_idx'
        while name.lower() in taken:
            name += '0'
        taken.add(name.lower())
        tmp = Signal(name, False, idx.precisions, reg=False)
        cur.replace(idx, tmp, side='src', _in_place=True)
        cur.comb_conns = (*cur.comb_conns, Conn(copy(idx), tmp))
    return FSM(
        dict(cur.logic),
        tuple(topo_check_and_sort(cur.comb_conns)) + cur.reg_conns,
        tuple(cur._signals.values()),
        _optimized=True,
        name=cur.name,
        submodules=subs,
        larp=cur.larp,
        _io_order=(*fsm._inp_signal_names, *fsm._out_signal_names),
        sub_insts=cur.sub_insts,
        meta=cur.meta,
    )

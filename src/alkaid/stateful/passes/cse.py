"""Common-subexpression elimination over FSM combinational logic blocks."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

from ..ordering import topo_check_and_sort
from .const_prop import propagate_constants

if TYPE_CHECKING:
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


def common_subexpression_elimination(fsm: FSM) -> FSM:
    """Merge combinational logic blocks with identical ALIR programs and input wiring to a fixpoint."""
    from ..fsm import _comb_io_signals

    subs = {k: common_subexpression_elimination(sub) for k, sub in fsm.submodules.items()}
    cur = fsm
    while True:
        buckets: dict[tuple, list[str]] = {}
        for name in cur.logic:
            buckets.setdefault(_input_wiring(cur, name), []).append(name)

        pairs: list[tuple[str, str]] = []
        for names in buckets.values():
            seen: list[str] = []
            for name in names:
                match = next((prev for prev in seen if cur.logic[prev] == cur.logic[name]), None)
                if match is None:
                    seen.append(name)
                else:
                    pairs.append((name, match))

        if not pairs:
            break
        if cur is fsm:
            cur = copy(fsm)
            cur._has_emu = False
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

    if cur is fsm:
        if all(subs[k] is fsm.submodules[k] for k in subs):
            return fsm
        out = copy(fsm)
        out._has_emu = False
        out.submodules = subs
        return out

    cur.submodules = subs
    cur.comb_conns = tuple(topo_check_and_sort(cur.comb_conns))
    return propagate_constants(cur)

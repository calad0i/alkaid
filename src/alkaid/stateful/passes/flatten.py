from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...types import CombLogic
    from ..fsm import FSM, Signal


def _map_name(name: str, prefix: str, pm: Mapping[str, str]) -> str:
    if name in pm:
        return pm[name]
    return f'INTERNAL_{prefix}{name.removeprefix("INTERNAL_")}' if name.startswith('INTERNAL_') else prefix + name


def _remap(
    sig: Signal,
    prefix: str,
    pm: Mapping[str, str],
    signals: dict[str, Signal],
    resets: dict[str, tuple[Signal, str, Mapping[str, str]]],
) -> Signal:
    target = _map_name(sig.name, prefix, pm)
    if (pending := resets.pop(target, None)) is not None:
        signals[target].rst_if = _remap(*pending, signals, resets)
    out = signals[target][sig.view[0] : sig.view[1]]
    out.mode = sig.mode
    if sig._dynamic_bias is not None:
        addr, mult = sig._dynamic_bias
        out._dynamic_bias = (_remap(addr, prefix, pm, signals, resets), mult)
    return out


def _sub_prefixes(fsm: FSM, parts: Sequence[FSM] | None = None) -> list[str]:
    """Return collision-free signal and logic prefixes for each submodule instance of ``fsm``."""
    if not fsm.sub_insts:
        return []
    flat_by_key = {k: flatten_fsm(sub) for k, sub in fsm.submodules.items()} if parts is None else None
    part_list = [flat_by_key[k] for k, _ in fsm.sub_insts] if flat_by_key is not None else list(parts or ())
    taken = set(fsm.signals)
    used = set(fsm.logic)
    prefixes: list[str] = []
    step = 0
    for (k, pm), part in zip(fsm.sub_insts, part_list):
        sub = fsm.submodules[k]
        while True:
            prefix = f'sub{step}_'
            step += 1
            sigs = {
                f'INTERNAL_{prefix}{n.removeprefix("INTERNAL_")}' if n.startswith('INTERNAL_') else prefix + n
                for n in part.signals
                if n not in pm
            }
            blocks = {prefix + b for b in (*part.logic, *sub.logic)}
            if sigs.isdisjoint(taken) and blocks.isdisjoint(used):
                taken |= sigs
                used |= blocks
                prefixes.append(prefix)
                break
    return prefixes


def flatten_fsm(fsm: FSM) -> FSM:
    """Inline all ``fsm.sub_insts`` recursively into a single flat FSM."""
    if not fsm.sub_insts:
        return fsm
    from ..fsm import FSM, Conn

    flat_by_key = {k: flatten_fsm(sub) for k, sub in fsm.submodules.items()}
    parts = [flat_by_key[k] for k, _ in fsm.sub_insts]
    prefixes = _sub_prefixes(fsm, parts)
    scopes: list[tuple[str, Mapping[str, str]]] = [('', {}), *zip(prefixes, (pm for _, pm in fsm.sub_insts))]
    logic: dict[str, CombLogic] = {}
    signals: dict[str, Signal] = {}
    resets: dict[str, tuple[Signal, str, Mapping[str, str]]] = {}

    for i, (part, (prefix, pm)) in enumerate(zip((fsm, *parts), scopes)):
        logic.update((prefix + name, comb) for name, comb in part.logic.items())
        for name, sig in part.signals.items():
            target = _map_name(name, prefix, pm)
            if i and name in pm:
                if 'r' in sig.mode:
                    signals[target].read()
                if 'w' in sig.mode:
                    signals[target].write()
                continue
            record = signals[target] = copy(sig.raw)
            record.name = target
            record.exposed = sig.exposed if not i else False
            if i:
                record.schedule = None
            record.rst_if, record._dynamic_bias = None, None
            if sig.rst_if is not None:
                resets[target] = (sig.rst_if, prefix, pm)

    for name in tuple(resets):
        if (pending := resets.pop(name, None)) is not None:
            signals[name].rst_if = _remap(*pending, signals, resets)

    conns: list[Conn] = []
    for part, (prefix, pm) in zip((fsm, *parts), scopes):
        for c in part.comb_conns + part.reg_conns:
            conns.append(
                Conn(
                    _remap(c.src, prefix, pm, signals, resets),
                    _remap(c.dst, prefix, pm, signals, resets),
                    None if c.enable_if is None else _remap(c.enable_if, prefix, pm, signals, resets),
                    None if c.alt_src is None else _remap(c.alt_src, prefix, pm, signals, resets),
                )
            )

    ports = tuple(sig for sig in signals.values() if sig.exposed)
    io_order = (*fsm._inp_signal_names, *fsm._out_signal_names)
    return FSM(logic, tuple(conns), ports, name=fsm.name, larp=fsm.larp, _io_order=io_order, meta=fsm.meta)

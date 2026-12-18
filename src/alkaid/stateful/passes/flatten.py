from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...types import CombLogic
    from ..fsm import FSM, Signal


def _sub_prefixes(fsm: FSM, parts: Sequence[FSM] | None = None) -> list[str]:
    """Return collision-free signal and logic prefixes for each submodule instance of ``fsm``."""
    if not fsm.sub_insts:
        return []
    flat_by_key = {k: flatten_fsm(sub) for k, sub in fsm.submodules.items()} if parts is None else None
    part_list = [flat_by_key[k] for k, _ in fsm.sub_insts] if flat_by_key is not None else list(parts or ())
    taken = set(fsm.signals) | {t for _, pm in fsm.sub_insts for t in pm.values()}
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
    port_maps = [pm for _, pm in fsm.sub_insts]
    logic: dict[str, CombLogic] = {}
    signals: dict[str, Signal] = {}
    links: dict[str, tuple[tuple[str, int, int] | None, tuple[str, int, int, int] | None]] = {}
    refs: list[tuple[tuple[str, int, int, str, tuple[str, int, int, int] | None] | None, ...]] = []

    for i, part in enumerate((fsm, *parts)):
        prefix, pm = (prefixes[i - 1], port_maps[i - 1]) if i else ('', {})

        def named(name: str, _prefix: str = prefix, _pm: dict[str, str] = pm) -> str:
            if name in _pm:
                return _pm[name]
            return f'INTERNAL_{_prefix}{name.removeprefix("INTERNAL_")}' if name.startswith('INTERNAL_') else _prefix + name

        def bias(sig: Signal) -> tuple[str, int, int, int] | None:
            if sig._dynamic_bias is None:
                return None
            address, mult = sig._dynamic_bias
            return (named(address.name), address.view[0], address.view[1], mult)

        logic.update((prefix + name, comb) for name, comb in part.logic.items())
        for name, sig in part.signals.items():
            target = named(name)
            if i and name in pm and target in signals:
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
            links[target] = (
                None if sig.rst_if is None else (named(sig.rst_if.name), sig.rst_if.view[0], sig.rst_if.view[1]),
                bias(sig),
            )
        for conn in part.comb_conns + part.reg_conns:
            ends = (conn.src, conn.dst, conn.enable_if, conn.alt_src)
            refs.append(
                tuple(
                    None if side is None else (named(side.name), side.view[0], side.view[1], side.mode, bias(side))
                    for side in ends
                )
            )

    for name, (rst_if, dynamic_bias) in links.items():
        if rst_if is not None:
            rst, lo, hi = rst_if
            signals[name].rst_if = signals[rst][lo:hi]
        if dynamic_bias is not None:
            address, lo, hi, mult = dynamic_bias
            signals[name]._dynamic_bias = (signals[address][lo:hi], mult)

    def _resolve(ref: tuple[str, int, int, str, tuple[str, int, int, int] | None]) -> Signal:
        name, lo, hi, mode, dyn = ref
        sig = signals[name][lo:hi]
        sig.mode = mode
        sig._dynamic_bias = None if dyn is None else (signals[dyn[0]][dyn[1] : dyn[2]], dyn[3])
        return sig

    conns = tuple(
        Conn(
            _resolve(src_ref),  # type: ignore
            _resolve(dst_ref),  # type: ignore
            None if en_ref is None else _resolve(en_ref),
            None if alt_ref is None else _resolve(alt_ref),
        )
        for src_ref, dst_ref, en_ref, alt_ref in refs
    )
    orphans = tuple(sig for sig in signals.values() if sig.exposed)
    return FSM(logic, conns, orphan_signals=orphans, name=fsm.name, larp=fsm.larp, _signal_order=fsm.signals, meta=fsm.meta)

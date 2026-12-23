from __future__ import annotations

from itertools import chain
from math import gcd
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from ....stateful import FSM, Signal


class _WordArray(NamedTuple):
    lanes_per_word: int
    num_words: int
    bits_per_word: int

    def uniform_init(self, sig: Signal) -> Signal | None:
        first = sig[0 : self.lanes_per_word]
        assert first.rst_to is not None
        return first if first.rst_to * self.num_words == sig.rst_to else None


_Arrays = dict[str, _WordArray]


def _word_array(sig: Signal, views: list[Signal]) -> _WordArray:
    if not sig.reg or sig.exposed or sig.rst_if is not None:
        raise ValueError('requires an internal register without synchronous reset')
    # Widest word aligned to every stride
    lanes = gcd(*(v._dynamic_bias[1] for v in views if v._dynamic_bias is not None))
    if not lanes:
        raise ValueError('needs a dynamic access to determine the word size')
    for view in views:
        if view.view[0] % lanes + view.size > lanes:
            raise ValueError('has an access crossing a word boundary')
        if view._dynamic_bias is not None:
            index, step = view._dynamic_bias
            if view.view[1] + ((1 << index.width) - 1) * step > sig.size:
                raise ValueError(f'can be indexed out of bounds by {index.name!r}')
    num_words = sig.size // lanes
    word = sig.precisions[:lanes]
    if num_words < 2 or word * num_words != sig.precisions:
        raise ValueError('requires at least two words with identical layouts')
    return _WordArray(lanes, num_words, sum(p.width for p in word))


def _unpacked_arrays(fsm: FSM) -> _Arrays:
    """None infers, True requires unpacked, False forces packed."""
    packed = {name for _, ports in fsm.sub_insts for name in ports.values()}
    uses: dict[str, list[Signal]] = {}
    resets = (sig.rst_if for sig in fsm.signals.values())
    connections = (side for conn in fsm.conns for side in (conn.src, conn.dst, conn.enable_if, conn.alt_src))
    for side in chain(resets, connections):
        if side is None:
            continue
        if side.reg and not side.exposed:
            uses.setdefault(side.name, []).append(side)
        if side._dynamic_bias is not None:
            packed.add(side._dynamic_bias[0].name)

    arrays = {}
    for name, sig in fsm.signals.items():
        requested = sig.attrs.get('alkaid::unpacked_array')
        assert requested is None or isinstance(requested, bool), f'Signal {name!r}: alkaid::unpacked_array must be bool'
        if requested is False or (requested is None and name not in uses):
            continue
        if name in packed:
            assert not requested, f'Unpacked array {name!r} cannot serve as an address or a submodule connection'
            continue
        try:
            arrays[name] = _word_array(sig, uses.get(name, []))
        except ValueError as exc:
            if requested:
                raise AssertionError(f'Unpacked array {name!r} {exc}') from exc
    return arrays


class _SignalRef(NamedTuple):
    name: str
    bit: int
    offset: str | None = None


def _bit_offset(sig: Signal, start: int = 0) -> int:
    return sum(p.width for p in sig._precisions[start : sig.view[0]])


def _signal_ref(sig: Signal, arrays: _Arrays, *, vhdl: bool) -> _SignalRef:
    array = arrays.get(sig.name)
    base = sig.view[0] // array.lanes_per_word if array else 0
    if sig._dynamic_bias is None:
        if array is None:
            return _SignalRef(sig.name, _bit_offset(sig))
        address = str(base)
    else:
        index, step = sig._dynamic_bias
        lo = _bit_offset(index)
        hi = lo + index.width - 1
        if vhdl:
            address = f'to_integer(unsigned({index.name}({hi} downto {lo})))'
        else:
            address = f'{index.name}[{hi}:{lo}]'
        if array is None:
            return _SignalRef(sig.name, _bit_offset(sig), f'{address} * {sig.jump_width}')

        # Avoid truncating scaled Verilog indices
        width = (array.num_words - 1).bit_length()
        literal = '' if vhdl else f"{width}'d"
        if not vhdl and index.width < width:
            address = f"{{{width - index.width}'d0, {address}}}"
        scale = step // array.lanes_per_word
        if scale != 1:
            address = f'{address} * {literal}{scale}'
        if base:
            address = f'{literal}{base} + {address}'
    name = f'{sig.name}({address})' if vhdl else f'{sig.name}[{address}]'
    return _SignalRef(name, _bit_offset(sig, base * array.lanes_per_word))

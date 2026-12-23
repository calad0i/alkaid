import gzip
import json
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from itertools import compress, pairwise
from pathlib import Path
from typing import Literal

import numpy as np
from quantizers import fixed_quantize

from ..types import CombLogic, JSONEncoder, Precision, _quantize
from .ordering import _spans, topo_check_and_sort
from .passes import flatten_fsm, general_optimization

FSM_SPEC_VERSION = 5


class Dir(Enum):
    IN = 1
    OUT = -1
    INTERNAL = 0


@dataclass
class ModuloSchedule:
    """Periodic validity schedule for an FSM port.

    Each schedule period denotes an independent frame evaluation,
    cross-frame state dependencies must not exist.
    """

    toggle: tuple[int, ...]
    period: int
    bias: int = field(init=False)

    def __post_init__(self):
        assert self.period >= 0, 'Period must be non-negative'
        toggle = self.toggle
        if self.period == 0:
            self.bias = 0
            self.toggle = (0,)
            return
        assert max(toggle) - min(toggle) < self.period, f'Toggle values ({toggle}) must be within one period ({self.period})'
        self.bias = min(toggle)
        self.toggle = tuple((t - self.bias) for t in toggle)

    @cached_property
    def valid_mask(self) -> tuple[bool, ...]:
        if self.period == 0:
            return (True,)
        valid = np.searchsorted(self.toggle, np.arange(self.period), side='right') % 2 == 1
        return valid.tolist()

    @cached_property
    def cum_valid_mask(self) -> tuple[int, ...]:
        cum_valid = np.cumsum(self.valid_mask)
        return cum_valid.tolist()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModuloSchedule):
            return False
        return self.toggle == other.toggle and self.period == other.period and self.bias == other.bias

    def __hash__(self) -> int:
        return hash((self.toggle, self.period, self.bias))

    def to_list(self):
        return [tuple(t + self.bias for t in self.toggle), self.period]

    def check(self, t: int) -> bool:
        if self.period == 0:
            return True
        return t >= self.bias and self.valid_mask[(t - self.bias) % self.period]

    def t_to_dense_idx(self, t: int) -> int:
        "t-th valid step to dense idx"
        if self.period == 0:
            return t
        t = t - self.bias
        if t < 0:
            return -1
        return self.cum_valid_mask[t % self.period] + (t // self.period) * self.cum_valid_mask[-1] - 1

    def n_valid_samples_between(self, t0: int, t1: int) -> int:
        "Number of valid steps between t0 (inclusive) and t1 (exclusive)"
        if t1 <= t0:
            return 0
        return self.t_to_dense_idx(t1 - 1) - self.t_to_dense_idx(t0 - 1)

    def dense_idx_to_t(self, idx: int) -> int:
        "idx-th valid step to t"
        if self.period == 0:
            return idx
        period_count = idx // self.cum_valid_mask[-1]
        idx_in_period = self.cum_valid_mask.index((idx % self.cum_valid_mask[-1]) + 1)
        return period_count * self.period + idx_in_period + self.bias


class Signal:
    def __init__(
        self,
        name: str,
        exposed: bool,
        precisions: tuple[Precision, ...] | tuple[tuple[bool | int, int, int], ...],
        rst_if: 'Signal | None' = None,
        rst_to: tuple[float, ...] | tuple[int, ...] | None = None,
        reg: bool = True,
        schedule: ModuloSchedule | None = None,
        mode: str = '',
        view: tuple[int, int] | None = None,
        attrs: Mapping[str, str | int | bool | None] | None = None,
        _dynamic_bias: 'tuple[Signal, int] | None' = None,
    ):
        assert mode in ('', 'r', 'w', 'rw'), 'Mode must be one of "", "r", "w", "rw"'
        self._rst_to: tuple[float, ...] | None = None
        if mode == 'r' and exposed:
            assert not reg, 'Input signal cannot be register. Capture to internal reg if needed'
        assert reg or (rst_if is None and rst_to is None), 'Wire signal cannot have reset'
        self._precisions = tuple(Precision(bool(k), int(i), int(f)) for k, i, f in precisions)
        if rst_to is not None:
            assert len(rst_to) == len(precisions), 'Reset value length must match precision length'
            self._rst_to = tuple(_quantize(x, *kif) for x, kif in zip(rst_to, self._precisions))
        elif rst_if is not None:
            self._rst_to = tuple(0.0 for _ in precisions)

        view = view or (0, len(precisions))
        self._dynamic_bias = None
        if _dynamic_bias is not None:
            idx, mult = _dynamic_bias
            mult = int(mult)
            self._dynamic_bias = (idx, mult)
            assert mult > 0, 'Dynamic bias multiplier must be positive'
            assert idx.size == 1
            prec = idx.precisions[0]
            assert not prec.signed and prec.fractional == 0
            i, j = view
            _prec0 = self._precisions[i:j]
            _prec1 = self._precisions[i : i + mult]
            n = j - i
            N = len(self._precisions)
            while N >= i + n:
                assert _prec0 == self._precisions[i : i + n] and (i + mult > N or _prec1 == self._precisions[i : i + mult]), (
                    'Dynamic bias requires repeated patterns in precision'
                )
                i += mult

        self.name = name
        self.exposed = exposed
        self.rst_if = rst_if
        self.reg = reg
        self.mode = mode
        self._view = view
        self.schedule = ModuloSchedule(*schedule) if isinstance(schedule, Sequence) else schedule
        self.attrs: dict[str, str | int | bool] = {}
        for key, value in (attrs or {}).items():
            if key == 'alkaid::unpacked_array' and value is None:
                continue
            assert isinstance(key, str) and key and isinstance(value, (str, int, bool))
            self.attrs[key] = value

    @property
    def jump_width(self) -> int:
        if self._dynamic_bias is None:
            return 0
        _, mult = self._dynamic_bias
        return sum(map(sum, self._precisions[self.view[0] : self.view[0] + mult]))

    @property
    def view(self) -> tuple[int, int]:
        return self._view

    @property
    def raw(self) -> 'Signal':
        if self.view == (0, len(self._precisions)) and self._dynamic_bias is None:
            return self
        r = copy(self)
        r._view = (0, len(self._precisions))
        r._dynamic_bias = None
        r.__dict__.pop('kif', None)
        return r

    def _attrs_key(self) -> tuple[tuple[str, str, str | int | bool], ...]:
        return tuple((k, type(v).__name__, v) for k, v in sorted(self.attrs.items()))

    def _key(self) -> tuple:
        return (
            self.name,
            self.exposed,
            self._precisions,
            self.rst_if,
            self._rst_to,
            self.reg,
            self.schedule,
            self.mode,
            self._view,
            self._attrs_key(),
            self._dynamic_bias,
        )

    def __hash__(self) -> int:
        return hash(self._key())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Signal) and self._key() == other._key()

    @property
    def size(self) -> int:
        return len(self.precisions)

    def to_list(self) -> list:
        """Serialize the signal to JSON-native types.

        ``rst_if`` is stored by name; the reference is re-linked on load.
        """
        return [
            self.name,
            self.exposed,
            [list(prec) for prec in self._precisions],
            self.rst_if.to_list() if self.rst_if is not None else None,
            list(self._rst_to) if self._rst_to is not None else None,
            self.reg,
            self.schedule.to_list() if self.schedule is not None else None,
            self.mode,
            dict(self.attrs),
            list(self.view),
            [self._dynamic_bias[0].to_list(), self._dynamic_bias[1]] if self._dynamic_bias is not None else None,
        ]

    @classmethod
    def from_list(cls, lst: list) -> 'Signal':
        name, exposed, precisions, _rst_if_name, rst_to, reg, schedule, mode, attrs, view, _dynamic_bias = lst
        if not isinstance(attrs, dict):
            from .._compat import upgrade_fsm_attrs

            attrs = upgrade_fsm_attrs(attrs)
        return cls(
            name,
            exposed,
            tuple(Precision(*prec) for prec in precisions),
            rst_if=Signal.from_list(_rst_if_name) if _rst_if_name is not None else None,
            rst_to=tuple(rst_to) if rst_to is not None else None,
            reg=reg,
            schedule=schedule,
            mode=mode,
            view=tuple(view),
            attrs=attrs,
            _dynamic_bias=(Signal.from_list(_dynamic_bias[0]), _dynamic_bias[1]) if _dynamic_bias is not None else None,
        )

    def __getitem__(self, idx: int | slice) -> 'Signal':
        if isinstance(idx, int):
            idx = slice(idx, idx + 1)
        assert idx.step is None or idx.step == 1, 'Step is not supported for Signal slicing'
        r = copy(self)
        r._view = (self.view[0] + idx.start, self.view[0] + idx.stop)
        r.__dict__.pop('kif', None)
        return r

    @cached_property
    def kif(self) -> np.ndarray:
        return np.array(self.precisions, dtype=np.int64).reshape(-1, 3).T

    @property
    def bitwidths(self) -> tuple[int, ...]:
        return tuple(sum(prec) for prec in self.precisions)

    @property
    def width(self) -> int:
        return sum(self.bitwidths)

    @property
    def precisions(self):
        return self._precisions[self.view[0] : self.view[1]]

    @property
    def rst_to(self):
        if self._rst_to is None:
            return None
        return self._rst_to[self.view[0] : self.view[1]]

    def __repr__(self):
        return f'Signal({self.name}[{self.view[0]}:{self.view[1]}])'

    def read(self):
        if 'r' not in self.mode:
            self.mode = 'r' + self.mode

    def write(self):
        if 'w' not in self.mode:
            self.mode = self.mode + 'w'


@dataclass
class Conn:
    src: Signal
    dst: Signal
    enable_if: Signal | None = None
    alt_src: Signal | None = None

    def __post_init__(self):
        if self.enable_if is not None:
            assert self.enable_if.size == 1 and self.enable_if.precisions[0] == Precision(False, 1, 0), (
                'Enable signal must be a single-bit boolean'
            )

        assert self.src.size == self.dst.size, 'Source and destination views must have the same width'

        if self.alt_src is not None:
            assert self.enable_if is not None, 'Alternative source requires enable_if'
            assert self.alt_src.size == self.dst.size, 'Alternative source view must match destination width'
        if not self.clocked and self.enable_if is not None:
            assert self.alt_src is not None, 'Unclocked connection with enable_if requires alt_src (no comb latch)'

    @property
    def clocked(self) -> bool:
        return self.dst.reg

    def to_dict(self) -> dict:
        return {
            'src': self.src.to_list(),
            'dst': self.dst.to_list(),
            'enable_if': self.enable_if.to_list() if self.enable_if is not None else None,
            'alt_src': self.alt_src.to_list() if self.alt_src is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'Conn':
        return cls(
            Signal.from_list(d['src']),
            Signal.from_list(d['dst']),
            Signal.from_list(d['enable_if']) if d['enable_if'] is not None else None,
            Signal.from_list(d['alt_src']) if d['alt_src'] is not None else None,
        )


def _comb_io_signals(name: str, comb: CombLogic) -> tuple[Signal, Signal]:
    prec_in = tuple(qint.kif for qint in comb.inp_qint)
    prec_out = tuple(qint.kif for qint in comb.out_qint)
    sig_in = Signal(f'INTERNAL_{name}_inp', False, prec_in, reg=False, mode='r')
    sig_out = Signal(f'INTERNAL_{name}_outp', False, prec_out, reg=False, mode='w')
    return sig_in, sig_out


def _check_single_assignment(fsm: 'FSM') -> None:
    """Raise on overlapping drivers or undriven wires / uninitialized registers."""
    sigs = fsm.signals
    writes: dict[str, list[tuple[int, int, str]]] = {}
    for i, conn in enumerate(fsm.conns):
        for lo, hi in _spans(conn.dst):
            writes.setdefault(conn.dst.name, []).append((lo, hi, f'conn #{i}'))
    for tag, comb in fsm.logic.items():
        inp, outp = _comb_io_signals(tag, comb)
        sigs.setdefault(inp.name, inp)
        writes.setdefault(outp.name, []).append((0, outp.size, f'logic {tag}'))
    for i, (k, pm) in enumerate(fsm.sub_insts):
        for p in fsm.submodules[k].out_signals:
            writes.setdefault(pm[p.name], []).append((0, p.size, f'sub #{i}'))
    for name, sig in sigs.items():
        ws = sorted(writes.get(name, []) + ([(0, sig.size, 'input')] if sig.exposed and sig.mode == 'r' else []))
        for (s0, e0, i0), (s1, e1, i1) in zip(ws, ws[1:]):
            assert e0 <= s1, f'Double assignment on {name}[{max(s0, s1)}:{min(e0, e1)}] by {i0} and {i1}'
        if not sig.reg or sig._rst_to is None:
            assert sum(sum(sig.bitwidths[s:e]) for s, e, _ in ws) == sig.width, f'Unassigned bits on {name}'


def _is_narrowing(src: Signal | None, dst: Signal) -> bool:
    return src is not None and bool(np.any((src.kif > dst.kif) & (src.kif.sum(0) > 0)))


def _init_buf(sig: Signal) -> np.ndarray:
    buf = np.zeros(sig.size, dtype=np.float64)
    if sig.rst_to is not None:
        buf[:] = sig.rst_to
    return buf


def _non_reset_consumers(fsm: 'FSM') -> set[str]:
    used: set[str] = set()
    for conn in fsm.conns:
        for side in (conn.src, conn.dst, conn.enable_if, conn.alt_src):
            if side is not None:
                used.add(side.name)
    for sig in fsm.signals.values():
        if sig._dynamic_bias is not None:
            used.add(sig._dynamic_bias[0].name)
        if sig.rst_if is not None and sig.rst_if.raw.width != 1:
            used.add(sig.rst_if.name)
    return used


def _bind_ports(sub: 'FSM', pm: Mapping[str, str]) -> dict[str, str]:
    ports = {p.name: pm.get(p.name, p.name) for p in (*sub.inp_signals, *sub.out_signals)}
    return ports


def _freeze(obj):
    if isinstance(obj, (CombLogic, FSM)):
        return obj
    if hasattr(obj, 'to_dict'):
        return _freeze(obj.to_dict())
    if hasattr(obj, 'to_list'):
        return _freeze(obj.to_list())
    if isinstance(obj, dict):
        return tuple((k, _freeze(obj[k])) for k in sorted(obj))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(x) for x in obj)
    return obj


def _sync_mode(sig: Signal, sigs: Mapping[str, Signal]) -> Signal:
    if sig.name not in sigs:
        return sig
    out = copy(sig)
    out.mode = sigs[sig.name].mode
    out.rst_if = _sync_mode(sig.rst_if, sigs) if sig.rst_if is not None else None
    out._dynamic_bias = (_sync_mode(sig._dynamic_bias[0], sigs), sig._dynamic_bias[1]) if sig._dynamic_bias is not None else None
    return out


class FSM:
    """Finite state machine with combinational logic blocks, connections, and optional sub-FSMs.

    Notes
    -----
    The following invariants hold on every constructed ``FSM`` (need not be re-checked downstream):

    - ``_signals`` (exposed as ``signals``) maps every signal name in sorted key order to its raw form, include conn derived ones and sub_insts exclusive nets, plus collapsed io ports. Unread internal declarations are omitted. ``_inp_signal_names`` and ``_out_signal_names`` hold the ordered boundary io port names.
    - no signal lane has more than one driver, and every non-zero-bit lane of every wire and uninitialized register has exactly one driver. Input ports are never registers.
    - ``comb_conns`` are topologically ordered (acyclic at interval granularity).
    - ``submodules`` retains only keys referenced by ``sub_insts``, and each ``(key, port_map)`` in
      ``sub_insts`` totally maps every child ``inp_signals`` and ``out_signals`` port. ``larp=True`` placeholders
      always have defined ``name`` and no ``submodules``.
    - Canonicalized FSMs (true except in some passes): ``name`` is a nonempty ``str`` unique per distinct ``FSM`` across the hierarchy. All ``out_signals`` are wires, all ``internal_signals`` have ``width > 0``.
    """

    def __init__(
        self,
        logic: dict[str, CombLogic],
        conns: tuple[Conn, ...],
        extra_signals: Sequence[Signal] = (),
        _optimized: bool = False,
        name: str | None = None,
        submodules: Mapping[str, 'FSM'] | None = None,
        larp: bool = False,
        _io_order: Iterable[str] = (),
        sub_insts: Sequence[tuple[str, Mapping[str, str]]] | None = None,
        meta: str | None = None,
    ):
        """Finite State Machine

        Parameters
        ----------
        logic : dict[str, CombLogic]
            Combinational logic blocks, tag->CombLogic
        conns : tuple[Conn, ...]
            Wires. Special names: INTERNAL_{tag}_inp and INTERNAL_{tag}_outp are for io of combinational logic blocks.
            Ones registered in .sub_insts are connected to sub-fsms.
        extra_signals : Sequence[Signal], optional
            Boundary I/O ports and non-conn signals connected to submodules.
        _optimized : bool, optional
            If conns are canonically sorted and general optimization passes are run, by default False
        name : str | None, optional
            Unique key / HDL module name. Respected only on top-level FSM and LARPers, always autogen'ed on submodules.
        submodules : Mapping[str, FSM] | None, optional
            Sub-FSM definitions, key->FSM, by default None
        larp : bool, optional
            If the FSM module is functionally equivalent to a the named primitive/macro (which shall emit as it), by default False
        _io_order : Iterable[str], optional
            If provided, boundary I/O port names follow this order first, by default ()
        sub_insts : Sequence[tuple[str, Mapping[str, str]]] | None, optional
            Sub-FSM instances as (sub_key, port_map) pairs, by default None as identity-mapped instance per submodule
        meta : str | None, optional
            Human-readable metadata to be emitted as HDL comment, by default None
        """

        self.meta: str | None = meta
        self.larp: bool = bool(larp)
        assert not self.larp or name is not None, 'LARP placeholder FSM requires a name'
        self.name: str = name or ('fsm_0' if _optimized else '')
        self.logic: dict[str, CombLogic] = dict(logic)
        subs = dict(submodules) if submodules is not None else {}
        raw_subs = [(k, {}) for k in subs] if sub_insts is None else sub_insts
        self.sub_insts: tuple[tuple[str, dict[str, str]], ...] = tuple((k, _bind_ports(subs[k], pm)) for k, pm in raw_subs)
        self.submodules: dict[str, FSM] = {k: subs[k] for k in dict.fromkeys(k for k, _ in self.sub_insts)}
        assert not (self.larp and self.submodules), 'LARP placeholder FSM cannot contain submodules'

        comb_conns = tuple(conn for conn in conns if not conn.clocked)
        self.reg_conns = tuple(conn for conn in conns if conn.clocked)
        if not _optimized:
            comb_conns = tuple(topo_check_and_sort(comb_conns))
        self.comb_conns = comb_conns

        self._set_signals(conns, tuple(extra_signals), tuple(_io_order))
        _check_single_assignment(self)
        if not _optimized:
            opt = general_optimization(self)
            if opt is not self:
                self.__dict__.update(opt.__dict__)
                _check_single_assignment(self)

        self._has_emu = False

    @property
    def signals(self) -> dict[str, Signal]:
        return self._signals

    @property
    def inp_signals(self) -> tuple[Signal, ...]:
        return tuple(self._signals[n] for n in self._inp_signal_names)

    def _sole_reset_names(self) -> set[str]:
        sub_rst_ports = {k: {p.name for p in sub.reset_signals} for k, sub in self.submodules.items()}
        sub_rsts = {pm[p] for k, pm in self.sub_insts for p in sub_rst_ports[k]}
        sub_other = {t for k, pm in self.sub_insts for p, t in pm.items() if p not in sub_rst_ports[k]}
        rst_used = {sig.rst_if.name for sig in self.signals.values() if sig.rst_if is not None} | sub_rsts
        return rst_used - _non_reset_consumers(self) - sub_other

    @property
    def reset_signals(self) -> tuple[Signal, ...]:
        sole_rsts = self._sole_reset_names()
        return tuple(sig for sig in self.inp_signals if sig.name in sole_rsts)

    @property
    def fed_signals(self) -> tuple[Signal, ...]:
        sole_rsts = self._sole_reset_names()
        return tuple(sig for sig in self.inp_signals if sig.name not in sole_rsts)

    @property
    def out_signals(self) -> tuple[Signal, ...]:
        return tuple(self._signals[n] for n in self._out_signal_names)

    @property
    def internal_signals(self) -> tuple[Signal, ...]:
        return tuple(sorted([sig for sig in self._signals.values() if not sig.exposed], key=lambda s: (s.reg, s.name)))

    def _set_signals(
        self, conns: tuple[Conn, ...], extra_signals: tuple[Signal, ...] = (), io_order: tuple[str, ...] = ()
    ) -> None:
        for conn in conns:
            if not (conn.dst.exposed and conn.dst.mode == 'r'):
                conn.dst.write()
        for conn in conns:
            for sig in (conn.src, conn.enable_if, conn.alt_src):
                if sig is not None:
                    sig.read()

        signals: dict[str, Signal] = {}
        seen_refs: dict[int, Signal] = {}

        def _add_signal(sig: Signal):
            if id(sig) in seen_refs:
                return
            seen_refs[id(sig)] = sig
            if sig.rst_if is not None:
                sig.rst_if.read()
                _add_signal(sig.rst_if)
                signals[sig.rst_if.name].read()
            if sig._dynamic_bias is not None:
                bias_sig, _ = sig._dynamic_bias
                bias_sig.read()
                _add_signal(bias_sig)
                signals[bias_sig.name].read()
            if sig.name not in signals:
                signals[sig.name] = copy(sig.raw)
            else:
                cur = signals[sig.name]
                assert (cur._precisions, cur.reg, cur.exposed, cur.rst_if, cur._rst_to, cur._attrs_key()) == (
                    sig._precisions,
                    sig.reg,
                    sig.exposed,
                    sig.rst_if,
                    sig._rst_to,
                    sig._attrs_key(),
                ), f'Conflicting declarations for signal {sig.name!r}'
                if 'r' in sig.mode:
                    cur.read()
                if 'w' in sig.mode and not (cur.exposed and cur.mode == 'r'):
                    cur.write()

        for conn in conns:
            for sig in conn.src, conn.dst, conn.enable_if, conn.alt_src:
                if sig is not None:
                    _add_signal(sig)

        sub_bound = {n for _, pm in self.sub_insts for n in pm.values()}
        for s in extra_signals:
            if (s.exposed or s.name in sub_bound) and s.name not in signals:
                _add_signal(s)

        for is_read in (False, True):
            for k, pm in self.sub_insts:
                sub = self.submodules[k]
                for p in sub.inp_signals if is_read else sub.out_signals:
                    n = pm[p.name]
                    if n not in signals:
                        _add_signal(Signal(n, False, p._precisions, reg=False))
                    if is_read:
                        signals[n].read()
                    elif not (signals[n].exposed and signals[n].mode == 'r'):
                        signals[n].write()

        for sig in seen_refs.values():
            sig.mode = signals[sig.name].mode
        self._signals = {n: signals[n] for n in sorted(signals)}
        rank = {n: i for i, n in enumerate(io_order)}
        self._inp_signal_names: list[str] = sorted(
            (n for n, s in self._signals.items() if s.exposed and s.mode == 'r'), key=lambda n: rank.get(n, len(rank))
        )
        self._out_signal_names: list[str] = sorted(
            (n for n, s in self._signals.items() if s.exposed and 'w' in s.mode), key=lambda n: rank.get(n, len(rank))
        )

    @property
    def conns(self) -> tuple[Conn, ...]:
        return self.comb_conns + self.reg_conns

    def writes_into(self, sig: Signal | str) -> tuple[Conn, ...]:
        name = sig if isinstance(sig, str) else sig.name
        return tuple(c for c in self.conns if c.dst.name == name)

    def reads_from(self, sig: Signal | str) -> tuple[Conn, ...]:
        name = sig if isinstance(sig, str) else sig.name
        return tuple(
            c
            for c in self.conns
            if any(
                s is not None and (s.name == name or (s._dynamic_bias is not None and s._dynamic_bias[0].name == name))
                for s in (c.src, c.enable_if, c.alt_src)
            )
            or (c.dst._dynamic_bias is not None and c.dst._dynamic_bias[0].name == name)
        )

    def uses(self, sig: Signal | str) -> tuple[Conn, ...]:
        writes = self.writes_into(sig)
        seen = {id(c) for c in writes}
        return writes + tuple(c for c in self.reads_from(sig) if id(c) not in seen)

    def replace(
        self,
        sig: Signal | str,
        new_sig: Signal | str,
        *,
        side: Literal['src', 'dst'] | None = None,
        exact_match: bool | None = None,
        _in_place: bool = False,
    ) -> 'FSM':
        """Replace ``sig`` with ``new_sig``, optionally restricted by ``side`` and ``exact_match``.
        Viewed ``sig`` (sliced or dynamically biased) forces ``exact_match=True``; raw/name ``sig`` defaults to ``False``."""
        old = sig if isinstance(sig, str) else sig.name
        new = new_sig if isinstance(new_sig, str) else new_sig.name
        sigs = self.signals
        assert not isinstance(new_sig, str) or new in sigs, f'Replacement signal {new!r} must be present in FSM'
        is_view = isinstance(sig, Signal) and sig is not sig.raw
        assert not (is_view and exact_match is False), 'Viewed signal replacement requires exact_match=True'
        exact = True if is_view else bool(exact_match)
        if old not in sigs or (old == new and isinstance(new_sig, str) and not is_view):
            return self
        pat = sigs[old] if isinstance(sig, str) else _sync_mode(sig, sigs)
        rep = sigs[new] if isinstance(new_sig, str) else new_sig
        if exact:
            assert rep.size == pat.size, f'Exact replacement size {rep.size} must match target size {pat.size}'
        else:
            assert rep is rep.raw and rep.size == sigs[old].size, 'Whole-signal replacement requires a same-size raw signal'

        def _sub(orig: Signal, role: str = '') -> Signal:
            rst = _sub(orig.rst_if, 'src') if orig.rst_if is not None else None
            dyn = None if orig._dynamic_bias is None else (_sub(orig._dynamic_bias[0], 'src'), orig._dynamic_bias[1])
            if (orig == pat if exact else orig.name == old) and (side is None or role == side):
                if exact:
                    return copy(rep)
                out = rep[orig.view[0] : orig.view[1]]
                out._dynamic_bias = dyn
                return out
            if rst is not orig.rst_if or (dyn is not None and dyn[0] is not orig._dynamic_bias[0]):  # type: ignore[index]
                out = copy(orig)
                out.rst_if, out._dynamic_bias = rst, dyn
                return out
            return orig

        conns = tuple(
            Conn(
                _sub(c.src, 'src'),
                _sub(c.dst, 'dst'),
                _sub(c.enable_if, 'src') if c.enable_if is not None else None,
                _sub(c.alt_src, 'src') if c.alt_src is not None else None,
            )
            for c in self.conns
        )
        insts_list: list[tuple[str, dict[str, str]]] = []
        for k, pm in self.sub_insts:
            sub_sigs = self.submodules[k]._signals
            new_pm: dict[str, str] = {}
            for p, t in pm.items():
                role = 'src' if sub_sigs[p].mode == 'r' else 'dst'
                if (sigs[t] == pat if exact else t == old) and (side is None or side == role):
                    assert rep is rep.raw, 'Submodule port replacement requires a raw signal'
                    new_pm[p] = new
                else:
                    new_pm[p] = t
            insts_list.append((k, new_pm))
        insts = tuple(insts_list)

        extra = tuple(_sub(s) for s in self._signals.values())
        io_order = tuple(
            dict.fromkeys(
                new if (k == old and side is None and not exact) else k
                for k in (*self._inp_signal_names, *self._out_signal_names)
            )
        )
        if _in_place:
            self.comb_conns = tuple(c for c in conns if not c.clocked)
            self.reg_conns = tuple(c for c in conns if c.clocked)
            self.sub_insts = insts
            self._set_signals(conns, extra, io_order)
            self._has_emu = False
            return self
        return FSM(
            dict(self.logic),
            conns,
            extra,
            name=self.name,
            submodules=self.submodules,
            larp=self.larp,
            _io_order=io_order,
            sub_insts=insts,
            meta=self.meta,
        )

    def _partition(self, sig: Signal | str, mask: Sequence[bool] | np.ndarray, *, names: tuple[str, str]) -> 'FSM':
        """Split an internal register into (selected, remainder), keeping the original name as a read wire."""
        name = sig if isinstance(sig, str) else sig.name
        assert name in self.signals, f'Signal {name!r} must be present in FSM'
        reg = self.signals[name]
        assert not reg.exposed, f'Cannot break down exposed port {name!r}'
        assert reg.reg, f'Cannot break down wire {name!r}'
        for key, ports in self.sub_insts:
            assert all(ports[p.name] != name for p in self.submodules[key].out_signals), (
                f'Cannot break down submodule output {name!r}'
            )

        selected = np.asarray(mask, dtype=bool)
        assert selected.shape == (reg.size,), f'Mask length must match {name!r} size {reg.size}'
        if not reg.width or selected.all() or not selected.any():
            return self
        assert names[0] != names[1], f'Partition names must be distinct: {names!r}'
        pins = {f'INTERNAL_{tag}_{suffix}' for tag in self.logic for suffix in ('inp', 'outp')}
        assert set(names).isdisjoint(self.signals.keys() | pins), f'Partition name collision: {names!r}'

        def part(part_name: str, lanes: np.ndarray) -> Signal:
            precs = tuple(compress(reg.precisions, lanes))
            reset = None if reg.rst_to is None else tuple(compress(reg.rst_to, lanes))
            return Signal(part_name, False, precs, rst_if=reg.rst_if, rst_to=reset, attrs=reg.attrs)

        picked, remainder = part(names[0], selected), part(names[1], ~selected)
        counts = np.cumsum(np.insert(selected, 0, False))

        def remap(lo: int, hi: int) -> Signal:
            start, end = int(counts[lo]), int(counts[hi])
            if start == end:
                return remainder[lo - start : hi - end]
            assert end - start == hi - lo
            return picked[start:end]

        wire = Signal(name, False, reg.precisions, reg=False)
        cuts = [0, *(np.flatnonzero(np.diff(selected)) + 1).tolist(), reg.size]
        reads = [Conn(remap(lo, hi), wire[lo:hi]) for lo, hi in pairwise(cuts) if wire[lo:hi].width]
        writes = []
        for conn in self.reg_conns:
            if conn.dst.name != name:
                writes.append(conn)
                continue
            assert conn.dst._dynamic_bias is None, 'Cannot break down signal with dynamic-bias writes'
            if conn.dst.width:
                writes.append(Conn(conn.src, remap(*conn.dst.view), conn.enable_if, conn.alt_src))

        out = copy(self)
        out.comb_conns = (*reads, *self.comb_conns)
        out.reg_conns = tuple(writes)
        out.replace(name, wire, _in_place=True)
        _check_single_assignment(out)
        return out

    @property
    def wires(self) -> dict[str, Signal]:
        return {name: sig for name, sig in self.signals.items() if not sig.reg}

    @property
    def regs(self) -> dict[str, Signal]:
        return {name: sig for name, sig in self.signals.items() if sig.reg}

    @property
    def clocked_regs(self) -> dict[str, Signal]:
        driven = {c.dst.name for c in self.reg_conns}
        return {name: sig for name, sig in self.signals.items() if name in driven or sig.rst_if is not None}

    @property
    def has_clocked_regs(self) -> bool:
        return bool(self.clocked_regs) or any(sub.has_clocked_regs for sub in self.submodules.values())

    @property
    def reg_bits(self) -> int:
        return sum(sig.width for sig in self.clocked_regs.values()) + sum(self.submodules[k].reg_bits for k, _ in self.sub_insts)

    @property
    def scheduled(self) -> bool:
        return all(s.schedule is not None for s in self.fed_signals + self.out_signals)

    @property
    def II(self) -> int | None:
        if not self.scheduled:
            return None
        periods = {s.schedule.period for s in self.inp_signals + self.out_signals if s.schedule is not None}
        assert len(periods) <= 1, 'All scheduled signals must have the same period'
        return periods.pop() if periods else None

    @property
    def latency(self) -> int | None:
        """!!! If reporting end-to-end latency, if outputs are registered, substract 1 cycle for delay of the module itself."""
        if self.scheduled and self.out_signals:
            return max(s.schedule.bias for s in self.out_signals)  # type: ignore[union-attr]
        return None

    def to_dict(self) -> dict:
        combs: dict[str, CombLogic] = {}
        comb_keys: dict[CombLogic, str] = {}
        fsms: dict[str, dict] = {}

        def _pack(node: FSM) -> None:
            for sub in node.submodules.values():
                if sub.name not in fsms:
                    _pack(sub)
            for k, cl in node.logic.items():
                combs[comb_keys.setdefault(cl, k)] = cl
            conn_sigs = {s.name for c in node.conns for s in (c.src, c.dst, c.enable_if, c.alt_src) if s is not None}
            fsms[node.name] = {
                'meta': node.meta,
                'logic': {k: comb_keys[cl] for k, cl in node.logic.items()},
                'conns': node.comb_conns + node.reg_conns,
                'signal_order': node._inp_signal_names + node._out_signal_names,
                'extra_signals': [s for n, s in node._signals.items() if n not in conn_sigs],
                'submodules': {k: sub.name for k, sub in node.submodules.items()},
                'sub_insts': [[k, dict(pm)] for k, pm in node.sub_insts],
                'larp': node.larp,
            }

        _pack(self)
        return {'meta': 'ALIRFSM', 'spec_version': FSM_SPEC_VERSION, 'fsm': {'combs': combs, 'fsms': fsms}}

    @staticmethod
    def upgrade_dict(dump: dict) -> dict:
        from .._compat import compatible_fsm_upgrade_versions, upgrade_fsm_data

        if dump.get('meta') != 'ALIRFSM':
            raise ValueError(f'Unknown FSM type {dump.get("meta")}')
        spec_version = dump.get('spec_version')
        if spec_version == FSM_SPEC_VERSION:
            return dump
        try:
            data = upgrade_fsm_data(dump['fsm'], spec_version, FSM_SPEC_VERSION)
        except ValueError as exc:
            versions = ', '.join(map(str, compatible_fsm_upgrade_versions()))
            raise ValueError(
                f'Cannot handle FSM spec version {spec_version}; current version: {FSM_SPEC_VERSION}, '
                f'compatible upgrade versions: {versions}'
            ) from exc
        return {'meta': 'ALIRFSM', 'spec_version': FSM_SPEC_VERSION, 'fsm': data}

    @classmethod
    def from_dict(cls, d: dict) -> 'FSM':
        assert d['meta'] == 'ALIRFSM', 'Not an ALIR FSM'
        payload = cls.upgrade_dict(d)['fsm']
        combs = {ck: CombLogic.from_dict(cl, raw=True) for ck, cl in payload['combs'].items()}
        by_name: dict[str, FSM] = {}
        for name, f in payload['fsms'].items():
            raw_extra = f.get('extra_signals', f.get('orphan_signals', ()))
            by_name[name] = cls(
                {k: combs[ck] for k, ck in f['logic'].items()},
                tuple(Conn.from_dict(c) for c in f['conns']),
                tuple(Signal.from_list(s) for s in raw_extra),
                _optimized=True,
                name=name,
                submodules={k: by_name[sk] for k, sk in f['submodules'].items()},
                larp=bool(f['larp']),
                _io_order=f['signal_order'],
                sub_insts=tuple((k, pm) for k, pm in f['sub_insts']),
                meta=f['meta'],
            )
        return next(reversed(by_name.values()))

    def save(self, path: str | Path, compresslevel: int = 6):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if str(path).endswith('.gz'):
            with gzip.open(path, 'wt', encoding='utf-8', compresslevel=compresslevel) as f:
                json.dump(self, f, cls=JSONEncoder, separators=(',', ':'))
        else:
            with open(path, 'w') as f:
                json.dump(self, f, cls=JSONEncoder, separators=(',', ':'))

    @classmethod
    def load(cls, path: str | Path):
        """Load from a JSON file; accepts gzip (detected by magic bytes)."""
        with open(path, 'rb') as fb:
            head = fb.read(2)
            fb.seek(0)
            if head == b'\x1f\x8b':  # gzip magic bytes
                data = json.loads(gzip.decompress(fb.read()).decode('utf-8'))
            else:
                data = json.loads(fb.read().decode('utf-8'))
        return cls.from_dict(data)

    def _init_emu(self):
        if not self._has_emu:
            self._emu = FSMEmu(self)
            self._has_emu = True

    def run(
        self,
        data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
        steps: int | None = None,
        scheduled: bool | None = None,
        output_only: bool = True,
        extra_steps: int = 0,
    ) -> dict[str, np.ndarray]:
        self._init_emu()
        return self._emu.run(data, steps=steps, scheduled=scheduled, output_only=output_only, extra_steps=extra_steps)

    def predict(
        self, data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray
    ) -> dict[str, np.ndarray]:
        """Evaluate scheduled frames. Each period denotes an independent frame without cross-frame state dependencies."""
        self._init_emu()
        return self._emu.predict(data)

    def _key(self) -> tuple:
        return (
            self.name if self.larp else None,
            self.logic,
            self.comb_conns,
            self.reg_conns,
            self._signals,
            self._inp_signal_names,
            self._out_signal_names,
            self.submodules,
            self.sub_insts,
            self.larp,
        )

    def __hash__(self) -> int:
        return hash(_freeze(self._key()))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FSM) and self._key() == other._key()


class FSMEmu:
    def __init__(self, fsm: FSM):
        self.fsm = flatten_fsm(fsm)
        self._t = 0
        self._init_buffers()

    def _init_buffers(self):
        self.buffers: dict[str, np.ndarray] = {sig.name: _init_buf(sig) for sig in self.fsm.signals.values()}
        self._last_in: dict[str, np.ndarray] = {}
        self._conn_kifs: dict[tuple[int, int], np.ndarray] = {
            (id(conn), id(src_sig)): conn.dst.kif
            for conn in self.fsm.comb_conns + self.fsm.reg_conns
            for src_sig in (conn.src, conn.alt_src)
            if _is_narrowing(src_sig, conn.dst)
        }

    def _eval_buf(self, name: str):
        if not (name.startswith('INTERNAL_') and name.endswith('_outp')):
            return self.buffers[name]
        base = name.removeprefix('INTERNAL_').removesuffix('_outp')
        val_in = self.buffers[f'INTERNAL_{base}_inp']
        last = self._last_in.get(base)
        if last is not None and np.array_equal(last, val_in):
            return self.buffers[name]
        if last is None:
            self._last_in[base] = val_in.copy()
        else:
            last[:] = val_in
        self.buffers[name][:] = self.fsm.logic[base].predict(val_in, n_threads=1, ignore_lookup_oob=True)
        return self.buffers[name]

    def _get_bias(self, sig: Signal) -> int:
        if sig._dynamic_bias is None:
            return 0
        bias_sig, mult = sig._dynamic_bias
        bias_val = self._eval_buf(bias_sig.name)[bias_sig.view[0] + self._get_bias(bias_sig)]
        return int(bias_val) * mult

    def _is_reset(self, sig: Signal) -> bool:
        if sig.rst_if is None:
            return False
        rst = sig.rst_if
        rst_val = self._eval_buf(rst.name)
        # active-high: reset asserted when the rst_if line is 1
        return bool(rst_val[rst.view[0] + self._get_bias(rst)])

    def _eval_conn(self, conn: Conn, staged: dict[str, np.ndarray] | None = None):
        staged = staged if staged is not None else self.buffers
        if self._is_reset(conn.dst):
            return
        src_sig = conn.src
        if conn.enable_if is not None:
            en = conn.enable_if
            cond = self._eval_buf(en.name)[en.view[0] + self._get_bias(en)]
            if not cond:
                if conn.alt_src is None:
                    return  # load-enable hold
                src_sig = conn.alt_src
        src = self._eval_buf(src_sig.name)
        dst = staged[conn.dst.name]
        _bias_src, _bias_dst = self._get_bias(src_sig), self._get_bias(conn.dst)
        s_src = slice(src_sig.view[0] + _bias_src, src_sig.view[1] + _bias_src)
        s_dst = slice(conn.dst.view[0] + _bias_dst, conn.dst.view[1] + _bias_dst)
        kif = self._conn_kifs.get((id(conn), id(src_sig)))
        if kif is not None:
            dst[s_dst] = fixed_quantize(src[s_src], *kif, round_mode='TRN', overflow_mode='WRAP')
        else:
            dst[s_dst] = src[s_src]

    def eval(self):
        for conn in self.fsm.comb_conns:
            self._eval_conn(conn)

    def tick(self):
        staged: dict[str, np.ndarray] = {sig.name: self.buffers[sig.name].copy() for sig in self.fsm.signals.values() if sig.reg}
        for conn in self.fsm.reg_conns:
            self._eval_conn(conn, staged)
        resets = {name for name in staged if self._is_reset(self.fsm.signals[name])}
        for name, buf in staged.items():
            if name in resets:
                rst_to = self.fsm.signals[name].rst_to
                self.buffers[name][:] = rst_to
            else:
                self.buffers[name][:] = buf
        self._t += 1

    def soft_reset(self):
        for sig in self.fsm.reset_signals:
            self.buffers[sig.name][:] = 0
        for sig in self.fsm.signals.values():
            if sig.rst_if is not None and sig.rst_if.exposed:
                self.buffers[sig.name][:] = sig.rst_to
        self._last_in.clear()
        self._t = 0

    def canonicalize_inp_data(
        self, data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray
    ) -> dict[str, np.ndarray]:
        datamap: dict[str, np.ndarray]
        fed = self.fsm.fed_signals
        if isinstance(data, np.ndarray):
            ports = fed or self.fsm.inp_signals
            assert len(ports) == 1, 'Data array provided for multiple input signals'
            datamap = {ports[0].name: data}
        elif isinstance(data, Sequence) and not isinstance(data, Mapping):
            assert len(data) > 0, 'Data sequence cannot be empty'
            _data = data[0]
            if isinstance(_data, Mapping):
                datamap = {k: np.concatenate([d[k] for d in data]) for k in _data.keys()}
            else:
                assert isinstance(_data, np.ndarray)
                assert len(fed) <= len(data) <= len(self.fsm.inp_signals)
                ports = (
                    self.fsm.inp_signals
                    if len(data) == len(self.fsm.inp_signals)
                    else (fed + self.fsm.reset_signals)[: len(data)]
                )
                datamap = {port.name: data[i] for i, port in enumerate(ports)}  # type: ignore
        else:
            assert isinstance(data, Mapping)
            datamap = {k: np.asarray(v) for k, v in data.items()}
        return datamap

    def run(
        self,
        data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
        steps: int | None = None,
        scheduled: bool | None = None,
        output_only: bool = True,
        extra_steps: int = 0,
    ) -> dict[str, np.ndarray]:

        t0 = self._t
        data = self.canonicalize_inp_data(data)
        fed = self.fsm.fed_signals

        for port in fed:
            assert port.name in data, f'Missing input port {port.name} in data'

        all_scheduled = self.fsm.scheduled
        scheduled = scheduled if scheduled is not None else all_scheduled
        if scheduled:
            assert all_scheduled, 'Scheduled run requires all input and output signals to have schedules'

        if steps is None:
            ports = tuple(p for p in self.fsm.inp_signals if p.name in data and (not scheduled or p.schedule is not None))
            if scheduled:
                steps = min(
                    (
                        p.schedule.dense_idx_to_t(p.schedule.t_to_dense_idx(t0 - 1) + n) + 1 - t0  # type: ignore[union-attr]
                        if (n := len(data[p.name]))
                        else 0
                        for p in ports
                    ),
                    default=0,
                )
            else:
                steps = min((len(data[p.name]) for p in ports), default=0)

        results = dict[str, np.ndarray]()
        for port in self.fsm.out_signals:
            if scheduled:
                n_outputs = port.schedule.n_valid_samples_between(t0, t0 + steps + extra_steps)  # type: ignore
            else:
                n_outputs = steps + extra_steps
            results[port.name] = np.empty((n_outputs, port.size), dtype=np.float64)
        if not output_only:
            for port in self.fsm.internal_signals:
                results[port.name] = np.empty((steps + extra_steps, port.size), dtype=np.float64)

        for _ in range(steps + extra_steps):
            for port in self.fsm.inp_signals:
                if port.name not in data:
                    continue
                if scheduled:
                    if port.schedule is None or not port.schedule.check(self._t):
                        continue
                    idx = port.schedule.n_valid_samples_between(t0, self._t + 1) - 1
                else:
                    idx = self._t - t0
                if idx < len(data[port.name]):
                    self.buffers[port.name][:] = fixed_quantize(
                        np.ravel(data[port.name][idx]), *port.kif, round_mode='TRN', overflow_mode='WRAP'
                    )

            self.eval()

            for port in self.fsm.out_signals:
                if scheduled:
                    if not port.schedule.check(self._t):  # type: ignore
                        continue
                    idx = port.schedule.n_valid_samples_between(t0, self._t + 1) - 1  # type: ignore
                else:
                    idx = self._t - t0
                results[port.name][idx] = self.buffers[port.name]

            if not output_only:
                for port in self.fsm.internal_signals:
                    results[port.name][self._t - t0] = self.buffers[port.name]

            self.tick()
            self.eval()

        return results

    def predict(
        self,
        data: Mapping[str, np.ndarray] | Sequence[np.ndarray] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Evaluate scheduled frames. Each period denotes an independent frame without cross-frame state dependencies."""
        _period = set()
        for port in self.fsm.fed_signals + self.fsm.out_signals:
            assert port.schedule is not None, f'Port {port.name} does not have a schedule'
            _period.add(port.schedule.period)
        assert len(_period) == 1, 'All signals must have the same schedule period'
        extra_steps = max((port.schedule.bias for port in self.fsm.out_signals), default=0)  # type: ignore[union-attr]
        self.soft_reset()
        return self.run(data, extra_steps=extra_steps, scheduled=True, output_only=True)

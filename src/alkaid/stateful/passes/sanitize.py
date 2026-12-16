from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING
from warnings import warn

if TYPE_CHECKING:
    from ..fsm import FSM, Signal

_VHDL_IDENT_RE = re.compile(r'^[A-Za-z](?:_?[A-Za-z0-9])*$')
_VERILOG_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

VHDL_KEYWORDS: frozenset[str] = frozenset(
    """abs access after alias all and architecture array assert assume assume_guarantee attribute
    begin block body buffer bus case component configuration constant context cover default disconnect
    downto else elsif end entity exit fairness file for force function generate generic group guarded
    if impure in inertial inout is label library linkage literal loop map mod nand new next nor not
    null of on open or others out package parameter port postponed private procedure process property
    protected pure range record register reject release rem report restrict restrict_guarantee return
    rol ror select sequence severity shared signal sla sll sra srl strong subtype then to transport
    type unaffected units until use variable view vmode vpkg vprop vunit wait when while with xnor xor""".split()
)

VHDL_STD_NAMES: frozenset[str] = frozenset(
    {
        'and_reduce',
        'clk',
        'ieee',
        'or_reduce',
        'rising_edge',
        'shreg_extract',
        'signed',
        'std',
        'std_logic',
        'std_logic_vector',
        'string',
        'to_integer',
        'unsigned',
        'work',
    }
)

VERILOG_KEYWORDS: frozenset[str] = frozenset(
    """accept_on alias always always_comb always_ff always_latch and assert assign assume automatic
    before begin bind bins binsof bit break buf bufif0 bufif1 byte
    case casex casez cell chandle checker class clocking cmos config const constraint context continue
    cover covergroup coverpoint cross
    deassign default defparam design disable dist do
    edge else end endcase endchecker endclass endclocking endconfig endfunction endgenerate endgroup
    endinterface endmodule endpackage endprimitive endprogram endproperty endspecify endsequence
    endtable endtask enum event expect export extends extern
    final first_match for force foreach forever fork forkjoin function
    generate genvar global
    highz0 highz1
    if iff ifnone ignore_bins illegal_bins implements import incdir include initial inout input
    inside instance int integer interconnect interface intersect
    join join_any join_none
    large let liblist library local localparam logic longint
    macromodule matches medium modport module
    nand negedge nettype new nexttime nmos nor noshowcancelled not notif0 notif1 null
    or output
    package packed parameter pmos posedge primitive priority program property protected pull0 pull1
    pulldown pullup pulsestyle_ondetect pulsestyle_onevent pure
    rand randc randcase randsequence rcmos real realtime ref reg reject_on release repeat restrict
    return rnmos rpmos rtran rtranif0 rtranif1
    s_always s_eventually s_nexttime s_until s_until_with scalared sequence shortint shortreal
    showcancelled signed small soft solve specify specparam static string strong strong0 strong1 struct
    super supply0 supply1 sync_accept_on sync_reject_on
    table tagged task this throughout time timeprecision timeunit tran tranif0 tranif1 tri tri0 tri1
    triand trior trireg type typedef
    union unique unique0 unsigned until until_with untyped use uwire
    var vectored virtual void
    wait wait_order wand weak weak0 weak1 while wildcard wire with within wor
    xnor xor""".split()
)

VERILOG_STD_NAMES: frozenset[str] = frozenset({'clk'})

HDL_STATIC_UNITS: frozenset[str] = frozenset(
    {
        'binop',
        'multiplier',
        'mux',
        'negative',
        'shift_adder',
        'ternary_adder',
    }
)


@dataclass(frozen=True)
class _FlavorSpec:
    ident_re: re.Pattern[str]
    keywords: frozenset[str]
    std_names: frozenset[str]
    norm: Callable[[str], str]
    inst_prefix: str


_FLAVOR_SPECS: dict[str, _FlavorSpec] = {
    'vhdl': _FlavorSpec(
        ident_re=_VHDL_IDENT_RE,
        keywords=VHDL_KEYWORDS,
        std_names=VHDL_STD_NAMES,
        norm=str.lower,
        inst_prefix='inst_',
    ),
    'verilog': _FlavorSpec(
        ident_re=_VERILOG_IDENT_RE,
        keywords=VERILOG_KEYWORDS,
        std_names=VERILOG_STD_NAMES,
        norm=lambda s: s,
        inst_prefix='_inst_',
    ),
}


def _get_spec(flavor: str) -> _FlavorSpec:
    spec = _FLAVOR_SPECS.get(flavor)
    if spec is None:
        raise ValueError(f'Unsupported HDL flavor {flavor!r}')
    return spec


def hdl_unit_reserved(flavor: str, *, comb: bool = False) -> frozenset[str]:
    """Return reserved module/entity names for ``flavor`` ('verilog' or 'vhdl')."""
    spec = _get_spec(flavor)
    base = spec.keywords | spec.std_names | HDL_STATIC_UNITS
    return base | frozenset({'model_inp', 'model_out'}) if comb else base


def sanitize_hdl_ident(
    name: str,
    taken: set[str] | None = None,
    *,
    flavor: str = 'vhdl',
    reserved: Collection[str] = (),
    prefix: str = 'p',
    _stacklevel: int = 2,
) -> str:
    """Sanitize ``name`` into a valid, collision-free HDL identifier for ``flavor``."""
    spec = _get_spec(flavor)
    norm = spec.norm
    forbidden = spec.keywords | {norm(r) for r in reserved}
    key = norm(name)
    if spec.ident_re.fullmatch(name) and key not in forbidden and (taken is None or key not in taken):
        if taken is not None:
            taken.add(key)
        return name

    if flavor == 'vhdl':
        stem = re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')
        if not stem:
            stem = prefix
        elif not ('A' <= stem[0] <= 'Z' or 'a' <= stem[0] <= 'z'):
            stem = f'{prefix}_{stem}'
    else:
        stem = re.sub(r'[^A-Za-z0-9_]+', '_', name)
        if not stem or not stem.strip('_'):
            stem = prefix
        elif '0' <= stem[0] <= '9':
            stem = f'{prefix}_{stem}'

    candidate = stem
    idx = 1
    while norm(candidate) in forbidden or (taken is not None and norm(candidate) in taken):
        candidate = f'{stem}_{idx}'
        idx += 1

    if taken is not None:
        taken.add(norm(candidate))
    if candidate != name:
        warn(f'{flavor.upper()} identifier {name!r} sanitized to {candidate!r}', stacklevel=_stacklevel)
    return candidate


def _sanitize_map(names: Iterable[str], taken: set[str], reserved: set[str], *, flavor: str) -> dict[str, str]:
    spec = _get_spec(flavor)
    norm = spec.norm
    items = list(names)
    keep: set[str] = set()
    for name in items:
        key = norm(name)
        if spec.ident_re.fullmatch(name) and key not in taken:
            keep.add(name)
            taken.add(key)
    return {
        name: name if name in keep else sanitize_hdl_ident(name, taken=taken, flavor=flavor, reserved=reserved, _stacklevel=4)
        for name in items
    }


def _rename_fsm(
    fsm: FSM,
    logic_map: dict[str, str],
    sig_map: dict[str, str],
    submodules: dict[str, FSM] | None = None,
    sub_insts: tuple[tuple[str, dict[str, str]], ...] | None = None,
) -> FSM:
    from ..fsm import FSM, Conn

    def _rename_sig(sig: Signal) -> Signal:
        out_sig = copy(sig)
        out_sig.name = sig_map.get(sig.name, sig.name)
        if sig.rst_if is not None:
            out_sig.rst_if = _rename_sig(sig.rst_if)
        if sig._dynamic_bias is not None:
            out_sig._dynamic_bias = (_rename_sig(sig._dynamic_bias[0]), sig._dynamic_bias[1])
        return out_sig

    if submodules is None:
        submodules = fsm.submodules
    if sub_insts is None:
        sub_insts = tuple((k, {p: sig_map.get(t, t) for p, t in pm.items()}) for k, pm in fsm.sub_insts)

    conns = tuple(
        Conn(
            _rename_sig(conn.src),
            _rename_sig(conn.dst),
            None if conn.enable_if is None else _rename_sig(conn.enable_if),
            None if conn.alt_src is None else _rename_sig(conn.alt_src),
        )
        for conn in fsm.comb_conns + fsm.reg_conns
    )
    logic = {logic_map.get(key, key): comb for key, comb in fsm.logic.items()}
    orphan_signals = tuple(_rename_sig(sig) for sig in fsm.orphan_signals)
    out = FSM(
        logic,
        conns,
        orphan_signals=orphan_signals,
        _optimized=True,
        name=fsm.name,
        submodules=submodules,
        larp=fsm.larp,
        sub_insts=sub_insts,
    )
    out._signals = {sig_map.get(key, key): _rename_sig(sig) for key, sig in fsm._signals.items()}
    return out


def sanitize_hdl_fsm(fsm: FSM, flavor: str = 'vhdl', top_name: str | None = None) -> FSM:
    """Lower FSM logic and signal names to valid, collision-free HDL identifiers for ``flavor``."""
    from ...codegen.rtl.verilog.lookup import lookup_name, lookup_ops

    spec = _get_spec(flavor)
    norm = spec.norm
    table_names = {norm(lookup_name(comb, op)) for comb in fsm.logic.values() for op in lookup_ops(comb)}
    unit_reserved = {norm(s) for s in hdl_unit_reserved(flavor, comb=True)} | table_names
    sig_reserved = {norm(s) for s in (spec.keywords | spec.std_names)}
    if top_name is not None:
        top_norm = norm(top_name)
        unit_reserved |= {top_norm, f'{top_norm}_wrapper', f'{top_norm}_tables'}
        sig_reserved |= {top_norm, f'{top_norm}_wrapper', norm(f'V{top_norm}_wrapper'), f'{top_norm}_inst'}
    if fsm.name is not None:
        self_norm = norm(fsm.name)
        unit_reserved |= {self_norm, f'{self_norm}_wrapper', f'{self_norm}_tables'}
        sig_reserved |= {self_norm, f'{self_norm}_wrapper', norm(f'V{self_norm}_wrapper'), f'{self_norm}_inst'}
    sub_taken = set(unit_reserved)
    sub_names = {
        k: sanitize_hdl_ident(sub.name, taken=sub_taken, flavor=flavor, reserved=unit_reserved, _stacklevel=3)
        if sub.name is not None
        else None
        for k, sub in fsm.submodules.items()
    }
    logic_reserved = unit_reserved | {norm(n) for n in sub_names.values() if n is not None}
    sub_inst_prefix = '_sub' if flavor == 'verilog' else 'inst_sub'
    for i in range(len(fsm.sub_insts)):
        sig_reserved.add(norm(f'{sub_inst_prefix}{i}'))

    logic_map = _sanitize_map(fsm.logic, set(logic_reserved), logic_reserved, flavor=flavor)

    logic_io_signals: set[str] = set()
    sig_map: dict[str, str] = {}
    sig_taken = set(sig_reserved)
    for name, san in logic_map.items():
        sig_taken.add(norm(f'{spec.inst_prefix}{san}'))
        for suffix in ('inp', 'outp'):
            key = f'INTERNAL_{name}_{suffix}'
            if key in fsm.signals:
                logic_io_signals.add(key)
                san_key = f'INTERNAL_{san}_{suffix}'
                sig_map[key] = san_key
                sig_taken.add(norm(san_key))

    all_sig_names = list(dict.fromkeys([*fsm.signals, *(t for _, pm in fsm.sub_insts for t in pm.values())]))
    sig_map |= _sanitize_map((s for s in all_sig_names if s not in logic_io_signals), sig_taken, sig_reserved, flavor=flavor)

    new_subs: dict[str, FSM] = {}
    for k, sub in fsm.submodules.items():
        sub_aligned = sub
        if (sub_name := sub_names[k]) is not None and sub_aligned.name != sub_name:
            sub_aligned = copy(sub_aligned)
            sub_aligned.name = sub_name
        new_subs[k] = sanitize_hdl_fsm(sub_aligned, flavor=flavor, top_name=top_name)

    new_sub_insts = tuple(
        (
            k,
            {
                sp.name: sig_map.get(pm[op.name], pm[op.name])
                for op, sp in zip(
                    (*fsm.submodules[k].inp_signals, *fsm.submodules[k].out_signals),
                    (*new_subs[k].inp_signals, *new_subs[k].out_signals),
                )
            },
        )
        for k, pm in fsm.sub_insts
    )

    if (
        all(k == v for k, v in logic_map.items())
        and all(k == v for k, v in sig_map.items())
        and all(new_subs[k] is fsm.submodules[k] for k in new_subs)
        and new_sub_insts == fsm.sub_insts
    ):
        return fsm
    return _rename_fsm(fsm, logic_map, sig_map, submodules=new_subs, sub_insts=new_sub_insts)

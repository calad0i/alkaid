from collections.abc import Sequence

import numpy as np

from ....stateful import FSM, Conn, Signal
from ....stateful.passes import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from ....types import Precision
from .._utils import _all_combs
from .._utils.unpacked import _Arrays, _signal_ref, _unpacked_arrays
from ..verilog.io_map import BitMap, gen_io_map
from .comb import comb_logic_gen
from .lookup import lookup_source


def _rst_literal(sig: Signal) -> str:
    assert sig.rst_to is not None
    shift = 0
    value = 0
    for rst, prec in zip(sig.rst_to, sig.precisions):
        width = sum(prec)
        raw = round(float(rst) * (2.0**prec.fractional)) & ((1 << width) - 1)
        value |= raw << shift
        shift += width
    chunk = 1 << 16
    pieces = [
        f'"{value >> lo & (1 << min(chunk, sig.width - lo)) - 1:0{min(chunk, sig.width - lo)}b}"'
        for lo in range(0, sig.width, chunk)
    ]
    return pieces[0] if len(pieces) == 1 else f'({" & ".join(reversed(pieces))})'


def _padded_prec(precs: Sequence[Precision]) -> Precision:
    nz = [p for p in precs if sum(p) > 0]
    if not nz:
        return Precision(False, 0, 1)
    kif = np.max(nz, axis=0)
    return Precision(bool(kif[0]), int(kif[1]), int(kif[2]))


def _idx(i: int, offset: str | None) -> str:
    if offset is None:
        return str(i)
    return f'({offset})' if i == 0 else f'(({offset}) + {i})'


def _bits(name: str, lo: int, hi: int, offset: str | None = None) -> str:
    return f'{name}({_idx(hi - 1, offset)} downto {_idx(lo, offset)})'


def _single_bit(sig: Signal, unpacked: _Arrays) -> str:
    assert sig.size == 1 and sig.width == 1
    name, off, dyn = _signal_ref(sig, unpacked, vhdl=True)
    return f'{name}({_idx(off, dyn)})'


def _mapped_assignments(
    io_map: list[BitMap],
    src: str,
    dst: str,
    src_offset: str | None = None,
    dst_offset: str | None = None,
) -> list[str]:
    lines = []
    for (ii, ji), (io, jo) in io_map:
        lhs = _bits(dst, io, jo, dst_offset)
        if ji - ii == jo - io:
            rhs = _bits(src, ii, ji, src_offset)
        elif ji - ii == 1:
            rhs = f'(others => {src}({_idx(ii, src_offset)}))'
        else:
            assert ii == ji == -1, f'Unexpected map entry: {(ii, ji), (io, jo)}'
            rhs = "(others => '0')"
        lines.append(f'{lhs} <= {rhs};')
    return lines


def _assignments(src: Signal, dst: Signal, unpacked: _Arrays) -> list[str]:
    source = _signal_ref(src, unpacked, vhdl=True)
    target = _signal_ref(dst, unpacked, vhdl=True)
    io_map, _ = gen_io_map(src.precisions, dst.precisions, True, source.bit, target.bit)
    return _mapped_assignments(io_map, source.name, target.name, source.offset, target.offset)


def _conn_block(conn: Conn, indent: int, unpacked: _Arrays) -> str:
    pad = ' ' * indent
    src_lines = _assignments(conn.src, conn.dst, unpacked)

    if conn.enable_if is None:
        return '\n'.join(f'{pad}{line}' for line in src_lines)

    inner = ' ' * (indent + 4)
    src = '\n'.join(f'{inner}{line}' for line in src_lines)
    if conn.alt_src is None:
        return f"""{pad}if {_single_bit(conn.enable_if, unpacked)} = '1' then
{src}
{pad}end if;"""

    lines = _assignments(conn.alt_src, conn.dst, unpacked)
    alt = '\n'.join(f'{inner}{line}' for line in lines)
    return f"""{pad}if {_single_bit(conn.enable_if, unpacked)} = '1' then
{src}
{pad}else
{alt}
{pad}end if;"""


def _conn_stmt(conn: Conn, unpacked: _Arrays) -> str:
    if conn.enable_if is None:
        return _conn_block(conn, 4, unpacked)
    return f"""    process(all) begin
{_conn_block(conn, 8, unpacked)}
    end process;"""


def _register_process(fsm: FSM, unpacked: _Arrays) -> str:
    conns_by_dst: dict[str, list[Conn]] = {}
    for conn in fsm.reg_conns:
        conns_by_dst.setdefault(conn.dst.name, []).append(conn)

    sections = []
    for sig in fsm.signals.values():
        if not sig.reg:
            continue
        body = '\n'.join(_conn_block(conn, 12, unpacked) for conn in conns_by_dst.get(sig.name, ()))
        if sig.rst_if is not None and sig.rst_to is not None:
            body = body or '            null;'
            sections.append(
                f"        if {_single_bit(sig.rst_if, unpacked)} = '1' then\n"
                f'            {sig.name} <= {_rst_literal(sig)};\n'
                f'        else\n'
                f'{body}\n'
                f'        end if;'
            )
        elif body:
            sections.append(body)

    if not sections:
        return ''
    body = '\n'.join(sections)
    return f"""
    process(clk) begin
        if rising_edge(clk) then
{body}
        end if;
    end process;"""


def _header(fsm: FSM, entity: str, pad: bool, attributes: Sequence[str] = ()) -> str:
    def width(sig: Signal) -> int:
        return sig.size * sum(_padded_prec(sig.precisions)) if pad else sig.width

    ports = [f'{sig.name}: in std_logic_vector({width(sig) - 1} downto 0)' for sig in fsm.inp_signals if pad or sig.width]
    if fsm.has_clocked_regs:
        ports = ['clk: in std_logic'] + ports
    ports += [f'{sig.name}: out std_logic_vector({width(sig) - 1} downto 0)' for sig in fsm.out_signals if pad or sig.width]
    if not ports:
        return f'entity {entity} is\nend entity {entity};'
    decls = ''.join(f'\n    {decl}' for decl in attributes)
    ports_str = ';\n    '.join(ports)
    return f"""entity {entity} is port(
    {ports_str}
);{decls}
end entity {entity};"""


def fsm_logic_gen(
    fsm: FSM,
    name: str,
    print_latency=False,
    timescale: str | None = None,
    comb_logic_gen_fn=None,
    *,
    _top: bool = True,
):
    if _top:
        name = sanitize_hdl_ident(name, flavor='vhdl', reserved=hdl_unit_reserved('vhdl'))
        fsm = sanitize_hdl_fsm(fsm, flavor='vhdl', top_name=name)
    del timescale
    comb_logic_gen_fn = comb_logic_gen_fn or comb_logic_gen

    unpacked = _unpacked_arrays(fsm)
    used_names = {name.lower(), *(key.lower() for key in fsm.signals)}
    used_names.update(key.lower() for sig in fsm.signals.values() for key in sig.attrs)
    declarations = []
    for sig in fsm.internal_signals:
        array = unpacked.get(sig.name)
        if array:
            typ = sanitize_hdl_ident(f'array_{sig.name}', used_names)
            declarations.append(
                f'type {typ} is array (0 to {array.num_words - 1}) of std_logic_vector({array.bits_per_word - 1} downto 0);'
            )
        else:
            typ = f'std_logic_vector({sig.width - 1} downto 0)'
        init = ''
        if sig.reg and sig.rst_to is not None:
            if array is None:
                init = f' := {_rst_literal(sig)}'
            elif (word := array.uniform_init(sig)) is not None:
                init = f' := (others => {_rst_literal(word)})'
            else:
                fn = sanitize_hdl_ident(f'init_{sig.name}', used_names)
                width = array.bits_per_word
                declarations.append(f"""function {fn} return {typ} is
        constant data: std_logic_vector({sig.width - 1} downto 0) := {_rst_literal(sig)};
        variable words: {typ};
    begin
        for i in words'range loop
            words(i) := data((i + 1) * {width} - 1 downto i * {width});
        end loop;
        return words;
    end function;""")
                init = f' := {fn}'
        declarations.append(f'signal {sig.name}: {typ}{init};')
    # VHDL takes a port's attribute specification in its entity only, and the architecture sees the entity's declarations.
    port_attributes: list[str] = []
    declared_attrs: dict[str, str] = {}
    live_ports = [sig for sig in (*fsm.inp_signals, *fsm.out_signals) if sig.width > 0]
    for sigs, dest in ((live_ports, port_attributes), (fsm.internal_signals, declarations)):
        for sig in sigs:
            for k, v in sig.attrs.items():
                if k.startswith('alkaid::'):
                    continue
                key = k.lower()
                if isinstance(v, bool):
                    typ, lit = 'boolean', 'true' if v else 'false'
                elif isinstance(v, int):
                    typ, lit = 'integer', str(v)
                else:
                    typ, lit = 'string', f'"{v}"'
                if key not in declared_attrs:
                    declared_attrs[key] = typ
                    dest.append(f'attribute {key}: {typ};')
                else:
                    assert declared_attrs[key] == typ, f'Conflicting VHDL types for attribute {key!r}'
                dest.append(f'attribute {key} of {sig.name}: signal is {lit};')

    instances = [
        f'inst_{logic}: entity work.{logic} port map(model_inp=>INTERNAL_{logic}_inp, model_out=>INTERNAL_{logic}_outp);'
        for logic in fsm.logic
    ]
    for i, (k, pm) in enumerate(fsm.sub_insts):
        sub = fsm.submodules[k]
        ports = [s for s in (*sub.inp_signals, *sub.out_signals) if s.width]
        pins = ['clk=>clk'] * sub.has_clocked_regs + [f'{s.name}=>{pm[s.name]}' for s in ports]
        instances.append(f'inst_sub{i}: entity work.{sub.name} port map({", ".join(pins)});')
    body = '\n    '.join(instances + [_conn_stmt(conn, unpacked) for conn in fsm.comb_conns])
    decls = '\n    '.join(declarations)

    ret: dict[str, str] = {}
    for sub in fsm.submodules.values():
        if sub.larp:
            continue
        sub_ret = fsm_logic_gen(sub, sub.name, print_latency, None, comb_logic_gen_fn, _top=False)
        ret.update(sub_ret)

    for logic, comb in fsm.logic.items():
        ret[logic] = comb_logic_gen_fn(comb, logic, print_latency=print_latency, timescale=None)
    if _top and comb_logic_gen_fn is comb_logic_gen:
        table_source = lookup_source(_all_combs(fsm))
        if table_source:
            ret[f'{name}_tables'] = table_source
    assert name not in ret, f'FSM name {name} conflicts with generated logic name'
    meta_comment = ''.join(f'-- {line}\n' for line in fsm.meta.splitlines()) if fsm.meta else ''
    ret[name] = f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

{meta_comment}{_header(fsm, name, False, port_attributes)}

architecture rtl of {name} is
    {decls}
begin
    {body}{_register_process(fsm, unpacked)}

end architecture rtl;
"""
    return ret


def gen_io_map_sugar(precs: Sequence[Precision], direction: str, merge: bool):
    assert direction in ('inp', 'out')
    uniform = [_padded_prec(precs)] * len(precs)
    precs0, precs1 = (uniform, precs) if direction == 'inp' else (precs, uniform)
    return gen_io_map(precs0, precs1, merge=merge)


def generate_io_wrapper(fsm: FSM, module_name: str, timescale: str | None = None):
    module_name = sanitize_hdl_ident(module_name, flavor='vhdl', reserved=hdl_unit_reserved('vhdl'))
    fsm = sanitize_hdl_fsm(fsm, flavor='vhdl', top_name=module_name)
    del timescale
    inp_sigs = [sig for sig in fsm.inp_signals if sig.width]
    out_sigs = [sig for sig in fsm.out_signals if sig.width]
    ports = inp_sigs + out_sigs
    packed = {sig.name: f'p{i}' for i, sig in enumerate(ports)}
    declarations = [f'signal {packed[sig.name]}: std_logic_vector({sig.width - 1} downto 0);' for sig in ports]

    assignments = []
    for sig in inp_sigs:
        assignments += _mapped_assignments(
            gen_io_map_sugar(sig.precisions, direction='inp', merge=True)[0], sig.name, packed[sig.name]
        )
    for sig in fsm.out_signals:
        if sig.width:
            assignments += _mapped_assignments(
                gen_io_map_sugar(sig.precisions, direction='out', merge=True)[0], packed[sig.name], sig.name
            )
        else:
            assignments.append(f"{sig.name} <= (others => '0');")

    port_map = [f'{sig.name}=>{packed[sig.name]}' for sig in ports]
    if fsm.has_clocked_regs:
        port_map = ['clk=>clk'] + port_map

    decls = '\n    '.join(declarations)
    assigns = '\n    '.join(assignments)
    if port_map:
        port_map_str = ',\n        '.join(port_map)
        inst = f"""{module_name}_inst: entity work.{module_name} port map(
        {port_map_str}
    );"""
    else:
        inst = f'{module_name}_inst: entity work.{module_name};'
    return f"""library ieee;
use ieee.std_logic_1164.all;

{_header(fsm, f'{module_name}_wrapper', True)}

architecture rtl of {module_name}_wrapper is
    {decls}
begin
    {assigns}

    {inst}

end architecture rtl;
"""

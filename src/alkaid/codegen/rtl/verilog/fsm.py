from collections.abc import Sequence

import numpy as np

from ....stateful import FSM, Conn, Signal
from ....stateful.passes import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from ....types import Precision
from .._utils import _all_combs
from .._utils.unpacked import _Arrays, _signal_ref, _unpacked_arrays, _WordArray
from .comb import comb_logic_gen
from .io_map import BitMap, gen_io_map
from .lookup import lookup_source


def _rst_bin(sig: Signal) -> str:
    assert sig.rst_to is not None
    s = 0
    number = 0
    for val, p in zip(sig.rst_to, sig.precisions):
        w = sum(p)
        n = round(float(val) * (2.0**p.fractional)) & ((1 << w) - 1)
        number = n << s | number
        s += w
    width, chunk = sig.width, 1 << 16
    pieces = [f"{min(chunk, width - lo)}'h{number >> lo & (1 << chunk) - 1:X}" for lo in range(0, width, chunk)]
    return pieces[0] if len(pieces) == 1 else f'{{{", ".join(reversed(pieces))}}}'


def gen_assignments(
    map_out: list[BitMap],
    name_inp: str,
    name_out: str,
    clocked: bool,
    inp_offset: str | None = None,
    out_offset: str | None = None,
):
    def to_assign_str(name_inp: str, name_out: str):
        if not clocked:
            return f'assign {name_out} = {name_inp};'
        else:
            return f'{name_out} <= {name_inp};'

    assignments = []
    for (ii, ji), (io, jo) in map_out:
        _name_out = _name(name_out, io, jo, out_offset)
        if ji - ii == jo - io:
            _name_inp = _name(name_inp, ii, ji, inp_offset)
        elif ji - ii == 1:
            bit = f'{name_inp}[{ii} + {inp_offset}]' if inp_offset is not None else f'{name_inp}[{ii}]'
            _name_inp = f'{{{jo - io}{{{bit}}}}}'
        else:
            assert ii == ji == -1, f'Unexpected map_out entry: {(ii, ji), (io, jo)}'
            _name_inp = f"{jo - io}'b0"
        assignments.append(to_assign_str(_name_inp, _name_out))
    return assignments


def _name(name: str, lo: int, hi: int, offset: str | None) -> str:
    if offset is None:
        return f'{name}[{hi - 1}:{lo}]'
    start = f'{lo} + {offset}' if lo else offset
    return f'{name}[{start} +: {hi - lo}]'


def _single_bit(sig: Signal, unpacked: _Arrays) -> str:
    assert sig.size == 1 and sig.width == 1
    name, off, dyn = _signal_ref(sig, unpacked, vhdl=False)
    if dyn is not None:
        return _name(name, off, off + 1, dyn)
    return f'{name}[{off}]' if sig.raw.width > 1 else name


def _mapped_range_expr(map_out: list[BitMap], name_inp: str, lo: int, hi: int, inp_offset: str | None) -> str:
    (ii, ji), (io, jo) = next(b for b in map_out if b.dst[0] <= lo < b.dst[1])
    if ii == ji == -1:
        return f"{hi - lo}'b0"
    if ji - ii == jo - io:
        return _name(name_inp, ii + lo - io, ii + hi - io, inp_offset)
    return f'{{{hi - lo}{{{_name(name_inp, ii, ji, inp_offset)}}}}}'


def gen_assignments_conn(conn: Conn, indent: int, unpacked: _Arrays) -> str:
    pad = ' ' * indent
    enable_sig_name = _single_bit(conn.enable_if, unpacked) if conn.enable_if is not None else None
    src = _signal_ref(conn.src, unpacked, vhdl=False)
    dst = _signal_ref(conn.dst, unpacked, vhdl=False)
    src_map, _ = gen_io_map(conn.src.precisions, conn.dst.precisions, True, src.bit, dst.bit)
    alt_lines = None
    if conn.alt_src is not None:
        alt = _signal_ref(conn.alt_src, unpacked, vhdl=False)
        alt_map, _ = gen_io_map(conn.alt_src.precisions, conn.dst.precisions, True, alt.bit, dst.bit)
        if not conn.clocked:
            bounds = sorted({bit for bm in src_map + alt_map for bit in bm.dst})
            return '\n'.join(
                f'{pad}assign {_name(dst.name, lo, hi, dst.offset)} = {enable_sig_name} ? '
                f'{_mapped_range_expr(src_map, src.name, lo, hi, src.offset)} : '
                f'{_mapped_range_expr(alt_map, alt.name, lo, hi, alt.offset)};'
                for lo, hi in zip(bounds, bounds[1:])
            )
        alt_lines = gen_assignments(alt_map, alt.name, dst.name, True, alt.offset, dst.offset)

    src_lines = gen_assignments(src_map, src.name, dst.name, conn.clocked, src.offset, dst.offset)
    if enable_sig_name is None:
        return '\n'.join(f'{pad}{line}' for line in src_lines)

    inner = ' ' * (indent + 4)
    src_str = '\n'.join(f'{inner}{line}' for line in src_lines)
    if alt_lines is None:
        return f'{pad}if ({enable_sig_name}) begin\n{src_str}\n{pad}end'

    alt_str = '\n'.join(f'{inner}{line}' for line in alt_lines)
    return f'{pad}if ({enable_sig_name}) begin\n{src_str}\n{pad}end else begin\n{alt_str}\n{pad}end'


def _register_block(fsm: FSM, unpacked: _Arrays) -> str:
    conns_by_dst: dict[str, list[Conn]] = {}
    for conn in fsm.reg_conns:
        conns_by_dst.setdefault(conn.dst.name, []).append(conn)

    sections = []
    for sig in fsm.signals.values():
        if not sig.reg:
            continue
        body = '\n'.join(
            gen_assignments_conn(conn, 12 if sig.rst_if is not None else 8, unpacked) for conn in conns_by_dst.get(sig.name, ())
        )
        if sig.rst_if is not None:
            rst = f'        if ({_single_bit(sig.rst_if, unpacked)}) begin\n            {sig.name} <= {_rst_bin(sig)};'
            sections.append(f'{rst}\n        end else begin\n{body}\n        end' if body else f'{rst}\n        end')
        elif body:
            sections.append(body)

    if not sections:
        return ''
    return '\n\n    always @(posedge clk) begin\n' + '\n'.join(sections) + '\n    end'


def _padded_prec(prec: Sequence[Precision]) -> Precision:
    nz = [p for p in prec if sum(p) > 0]
    if not nz:
        return Precision(False, 0, 1)
    kif = np.max(nz, axis=0)
    return Precision(bool(kif[0]), int(kif[1]), int(kif[2]))


def _fmt_attr_val(v: str | int | bool) -> str:
    if isinstance(v, bool):
        return '1' if v else '0'
    if isinstance(v, int):
        return str(v)
    return f'"{v}"'


def _fmt_attrs(sig: Signal) -> str | None:
    items = [f'{k} = {_fmt_attr_val(v)}' for k, v in sig.attrs.items() if not k.startswith('alkaid::')]
    return f'(* {", ".join(items)} *)' if items else None


def _to_def_str(
    sig: Signal, pad=False, force_wire: bool = False, port: str | None = None, *, array: _WordArray | None = None
) -> str:
    if array:
        width = array.bits_per_word
    elif not pad:
        width = sig.width
    else:
        width = sig.size * sum(_padded_prec(sig.precisions))
    kind = 'reg' if sig.reg and not force_wire else 'wire'
    attrs = _fmt_attrs(sig) if not pad else None
    _type = ' '.join(filter(None, (attrs, port, kind)))
    suffix = f' [0:{array.num_words - 1}]' if array else ''
    return f'{_type} [{width - 1}:0] {sig.name}{suffix}'


def to_header(fsm: FSM, name: str, pad: bool):
    inputs = [_to_def_str(sig, pad, port='input') for sig in fsm.inp_signals if pad or sig.width]

    if fsm.has_clocked_regs:
        inputs = ['input clk'] + inputs

    outputs = [_to_def_str(sig, pad, force_wire=pad, port='output') for sig in fsm.out_signals if pad or sig.width]

    io_defs = ',\n    '.join(inputs + outputs)
    module_header = f'module {name} (\n    {io_defs}\n);' if io_defs else f'module {name} ();'
    if pad:
        module_header = f'// verilator lint_off UNUSEDSIGNAL\n{module_header}\n// verilator lint_on UNUSEDSIGNAL'
    return module_header


def fsm_logic_gen(
    fsm: FSM,
    name: str,
    print_latency=False,
    timescale: str | None = '`timescale 1 ns / 1 ps',
    comb_logic_gen_fn=None,
    *,
    _top: bool = True,
):
    if _top:
        name = sanitize_hdl_ident(name, flavor='verilog', reserved=hdl_unit_reserved('verilog'))
        fsm = sanitize_hdl_fsm(fsm, flavor='verilog', top_name=name)
    comb_logic_gen_fn = comb_logic_gen_fn or comb_logic_gen

    # header def

    module_header = to_header(fsm, name, False)
    if fsm.meta:
        meta_comment = '\n'.join(f'// {line}' for line in fsm.meta.splitlines())
        module_header = f'{meta_comment}\n{module_header}'

    # signal declare

    unpacked = _unpacked_arrays(fsm)
    intermediate = [f'{_to_def_str(sig, array=unpacked.get(sig.name))};' for sig in fsm.internal_signals]
    signal_defs = '    ' + '\n    '.join(intermediate)

    # comb logic

    comb_ops = [
        f'{name} _inst_{name} (.model_inp(INTERNAL_{name}_inp), .model_out(INTERNAL_{name}_outp));' for name in fsm.logic.keys()
    ]

    # Sub-FSM inst

    for i, (k, pm) in enumerate(fsm.sub_insts):
        sub = fsm.submodules[k]
        ports = [s for s in (*sub.inp_signals, *sub.out_signals) if s.width]
        pins = ['.clk(clk)'] * sub.has_clocked_regs + [f'.{s.name}({pm[s.name]})' for s in ports]
        comb_ops.append(f'{sub.name} _sub{i} ({", ".join(pins)});')

    # connections

    conns = [gen_assignments_conn(conn, 4, unpacked) for conn in fsm.comb_conns]
    reg_assignment_block = _register_block(fsm, unpacked)

    # initial

    rst_lines: list[str] = []
    used_names = set(fsm.signals)
    init_index = None
    for sig in fsm.signals.values():
        if not (sig.reg and sig.rst_to is not None):
            continue
        array = unpacked.get(sig.name)
        if array is None:
            rst_lines.append(f'{sig.name} = {_rst_bin(sig)};')
            continue
        if init_index is None:
            init_index = sanitize_hdl_ident('init_idx', used_names, flavor='verilog')
            signal_defs += f'\n    integer {init_index};'
        i = init_index
        if (word := array.uniform_init(sig)) is not None:
            value = _rst_bin(word)
        else:
            data = sanitize_hdl_ident(f'init_{sig.name}', used_names, flavor='verilog')
            signal_defs += f'\n    localparam [{sig.width - 1}:0] {data} = {_rst_bin(sig)};'
            value = f'{data}[{i} * {array.bits_per_word} +: {array.bits_per_word}]'
        rst_lines.append(f'for ({i} = 0; {i} < {array.num_words}; {i} = {i} + 1) {sig.name}[{i}] = {value};')
    if rst_lines:
        rst_assignments_str = '\n        '.join(rst_lines)
        initial = f"""\n\n    initial begin
        {rst_assignments_str}
    end"""
    else:
        initial = ''

    module_body = '\n'.join([signal_defs, '', *(f'    {op}' for op in comb_ops), '', *conns]) + reg_assignment_block + initial

    module = f'{module_header}\n\n{module_body}\n\nendmodule\n'
    if timescale:
        module = f'{timescale}\n\n{module}'

    ret: dict[str, str] = {}

    for sub in fsm.submodules.values():
        if sub.larp:
            continue
        sub_ret = fsm_logic_gen(sub, sub.name, print_latency, timescale, comb_logic_gen_fn, _top=False)
        ret.update(sub_ret)

    for _name, comb in fsm.logic.items():
        ret[_name] = comb_logic_gen_fn(comb, _name, print_latency=print_latency, timescale=timescale)
    if _top and comb_logic_gen_fn is comb_logic_gen:
        table_source = lookup_source(_all_combs(fsm), timescale=timescale)
        if table_source:
            ret[f'{name}_tables'] = table_source
    assert name not in ret, f'FSM name {name} conflicts with logic name'
    ret[name] = module
    return ret


def gen_io_map_sugar(precs: Sequence[Precision], direction: str, merge: bool):
    assert direction in ('inp', 'out')
    precs_uniform = [_padded_prec(precs)] * len(precs)
    precs0, precs1 = (precs_uniform, precs) if direction == 'inp' else (precs, precs_uniform)
    return gen_io_map(precs0, precs1, merge=merge)


def generate_io_wrapper(fsm: FSM, module_name: str, timescale: str | None = '`timescale 1 ns / 1 ps'):
    module_name = sanitize_hdl_ident(module_name, flavor='verilog', reserved=hdl_unit_reserved('verilog'))
    fsm = sanitize_hdl_fsm(fsm, flavor='verilog', top_name=module_name)

    inp_sigs = [sig for sig in fsm.inp_signals if sig.width]
    out_sigs = [sig for sig in fsm.out_signals if sig.width]
    ports = inp_sigs + out_sigs

    header = to_header(fsm, f'{module_name}_wrapper', True)
    declares = [f'wire [{signal.width - 1}:0] {signal.name}_packed;' for signal in ports]
    assignments = []
    for sig in inp_sigs:
        map_inp, _ = gen_io_map_sugar(sig.precisions, direction='inp', merge=True)
        assignments += gen_assignments(map_inp, sig.name, f'{sig.name}_packed', False)
    for sig in fsm.out_signals:
        if sig.width:
            map_out, _ = gen_io_map_sugar(sig.precisions, direction='out', merge=True)
            assignments += gen_assignments(map_out, f'{sig.name}_packed', sig.name, False)
        else:
            assignments.append(f"assign {sig.name} = {sig.size}'b0;")

    port_assignments = [f'.{signal.name}({signal.name}_packed)' for signal in ports]
    if fsm.has_clocked_regs:
        port_assignments = ['.clk(clk)'] + port_assignments
    if port_assignments:
        port_assignments_str = ',\n        '.join(port_assignments)
        port_assignments_str = f'{module_name} {module_name}_inst (\n        {port_assignments_str}\n    );'
    else:
        port_assignments_str = f'{module_name} {module_name}_inst ();'

    module_body = '\n    '.join(declares) + '\n\n    ' + '\n    '.join(assignments) + '\n\n    ' + port_assignments_str
    module = f'{header}\n\n{module_body}\n\nendmodule\n'
    if timescale:
        module = f'{timescale}\n\n{module}'
    return module

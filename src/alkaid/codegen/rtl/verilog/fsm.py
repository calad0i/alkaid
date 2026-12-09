from collections.abc import Sequence

import numpy as np

from ....stateful import FSM, Conn, Signal
from ....stateful.passes import hdl_unit_reserved, sanitize_hdl_fsm, sanitize_hdl_ident
from ....types import Precision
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


def _bit_offset(sig: Signal) -> int:
    return sum(sum(p) for p in sig.raw.precisions[: sig.view[0]])


def _get_dyn_offset(sig: Signal) -> str | None:
    """Verilog bit-offset expression `idx * jump_width` for a dynamically-biased view, else None."""
    if sig._dynamic_bias is None:
        return None
    idx = sig._dynamic_bias[0]
    lo = _bit_offset(idx)
    hi = lo + sum(idx.bitwidths)
    return f'{idx.name}[{hi - 1}:{lo}] * {sig.jump_width}'


def _single_bit(sig: Signal) -> str:
    assert sig.size == 1 and sig.width == 1
    if sig._dynamic_bias is not None:
        return _name(sig.name, _bit_offset(sig), _bit_offset(sig) + 1, _get_dyn_offset(sig))
    return f'{sig.name}[{_bit_offset(sig)}]' if sig.raw.width > 1 else sig.name


def _mapped_bit_expr(map_out: list[BitMap], name_inp: str, dst_bit: int, inp_offset: str | None) -> str:
    for (ii, ji), (io, jo) in map_out:
        if not io <= dst_bit < jo:
            continue
        if ii == ji == -1:
            return "1'b0"
        if ji - ii == 1:
            return _name(name_inp, ii, ji, inp_offset)
        return _name(name_inp, ii + dst_bit - io, ii + dst_bit - io + 1, inp_offset)
    raise AssertionError(f'No source bit mapped to destination bit {dst_bit}')


def gen_mux_assignments_conn(conn: Conn, enable_sig_name: str, dst_off: str | None) -> list[str]:
    assert conn.alt_src is not None
    src_map, _ = gen_io_map(conn.src.precisions, conn.dst.precisions, True, _bit_offset(conn.src), _bit_offset(conn.dst))
    alt_map, _ = gen_io_map(conn.alt_src.precisions, conn.dst.precisions, True, _bit_offset(conn.alt_src), _bit_offset(conn.dst))
    src_off = _get_dyn_offset(conn.src)
    alt_off = _get_dyn_offset(conn.alt_src)
    dst_lo = _bit_offset(conn.dst)
    assignments = []
    for bit in range(dst_lo, dst_lo + conn.dst.width):
        dst = _name(conn.dst.name, bit, bit + 1, dst_off)
        src = _mapped_bit_expr(src_map, conn.src.name, bit, src_off)
        alt = _mapped_bit_expr(alt_map, conn.alt_src.name, bit, alt_off)
        assignments.append(f'assign {dst} = {enable_sig_name} ? {src} : {alt};')
    return assignments


def gen_assignments_conn(conn: Conn, indent: int = 4) -> str:
    pad = ' ' * indent
    src_off, dst_off = _get_dyn_offset(conn.src), _get_dyn_offset(conn.dst)
    esig = conn.enable_if
    enable_sig_name = _single_bit(esig) if esig is not None else None
    if not conn.clocked and conn.alt_src is not None:
        assert enable_sig_name is not None
        return '\n'.join(f'{pad}{line}' for line in gen_mux_assignments_conn(conn, enable_sig_name, dst_off))

    io_map, _ = gen_io_map(conn.src.precisions, conn.dst.precisions, True, _bit_offset(conn.src), _bit_offset(conn.dst))
    src_lines = gen_assignments(io_map, conn.src.name, conn.dst.name, conn.clocked, src_off, dst_off)
    if enable_sig_name is None:
        return '\n'.join(f'{pad}{line}' for line in src_lines)

    inner = ' ' * (indent + 4)
    src_str = '\n'.join(f'{inner}{line}' for line in src_lines)
    if conn.alt_src is None:
        return f'{pad}if ({enable_sig_name}) begin\n{src_str}\n{pad}end'

    alt_io_map, _ = gen_io_map(
        conn.alt_src.precisions, conn.dst.precisions, True, _bit_offset(conn.alt_src), _bit_offset(conn.dst)
    )
    alt_lines = gen_assignments(
        alt_io_map, conn.alt_src.name, conn.dst.name, conn.clocked, _get_dyn_offset(conn.alt_src), dst_off
    )
    alt_str = '\n'.join(f'{inner}{line}' for line in alt_lines)
    return f'{pad}if ({enable_sig_name}) begin\n{src_str}\n{pad}end else begin\n{alt_str}\n{pad}end'


def _register_block(fsm: FSM) -> str:
    conns_by_dst: dict[str, list[Conn]] = {}
    for conn in fsm.reg_conns:
        conns_by_dst.setdefault(conn.dst.name, []).append(conn)

    sections = []
    for sig in fsm.signals.values():
        if not sig.reg:
            continue
        body = '\n'.join(
            gen_assignments_conn(conn, 12 if sig.rst_if is not None else 8) for conn in conns_by_dst.get(sig.name, ())
        )
        if sig.rst_if is not None:
            rst = f'        if ({_single_bit(sig.rst_if)}) begin\n            {sig.name} <= {_rst_bin(sig)};'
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


def _to_def_str(sig: Signal, pad=False, force_wire: bool = False, port: str | None = None) -> str:
    if not pad:
        width = sig.width
    else:
        width = sig.size * sum(_padded_prec(sig.precisions))
    kind = 'reg' if sig.reg and not force_wire else 'wire'
    _type = ' '.join(filter(None, (sig.attrs, port, kind)))
    return f'{_type} [{width - 1}:0] {sig.name}'


def to_header(fsm: FSM, name: str, pad: bool):
    inputs = [_to_def_str(sig, pad, port='input') for sig in fsm.inp_signals if pad or sig.width]

    need_clk = any(sig.reg for sig in fsm.signals.values())
    if need_clk:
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
    no_shreg: bool = False,
):
    name = sanitize_hdl_ident(name, flavor='verilog', reserved=hdl_unit_reserved('verilog'))
    fsm = sanitize_hdl_fsm(fsm, flavor='verilog', top_name=name)
    comb_logic_gen_fn = comb_logic_gen_fn or comb_logic_gen

    if no_shreg:
        for sig in fsm.signals.values():
            if not sig.reg:
                continue
            sig.attrs = '(* shreg_extract = "no" *)'

    # header def

    module_header = to_header(fsm, name, False)

    # signal declare

    intermediate = [f'{_to_def_str(sig)};' for sig in fsm.internal_signals]
    signal_defs = '    ' + '\n    '.join(intermediate)

    # comb logic

    comb_ops = [
        f'{name} _inst_{name} (.model_inp(INTERNAL_{name}_inp), .model_out(INTERNAL_{name}_outp));' for name in fsm.logic.keys()
    ]

    # connections

    conns = [gen_assignments_conn(conn, 4) for conn in fsm.comb_conns]
    reg_assignment_block = _register_block(fsm)

    # initial

    sig_need_initial = [sig for sig in fsm.signals.values() if sig.reg and sig.rst_to is not None]
    rst_values = [_rst_bin(sig) for sig in sig_need_initial]
    rst_assignments_str = '\n        '.join([f'{sig.name} = {rst_val};' for sig, rst_val in zip(sig_need_initial, rst_values)])
    if sig_need_initial:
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
    for _name, comb in fsm.logic.items():
        ret[_name] = comb_logic_gen_fn(comb, _name, print_latency=print_latency, timescale=timescale)
    if comb_logic_gen_fn is comb_logic_gen:
        table_source = lookup_source(list(fsm.logic.values()), timescale=timescale)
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

    clocked = any(sig.reg for sig in fsm.signals.values())
    port_assignments = [f'.{signal.name}({signal.name}_packed)' for signal in ports]
    if clocked:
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

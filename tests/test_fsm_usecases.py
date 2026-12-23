import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from alkaid.codegen import RTLModel
from alkaid.stateful import FSM, Conn, ModuloSchedule, Signal
from alkaid.stateful.fsm import FSMEmu, _comb_io_signals
from alkaid.stateful.passes import demote_output_regs, unnest_dynamic_bias
from alkaid.trace import FVArray, trace
from alkaid.trace.ops import quantize
from alkaid.trace.passes import optimize


def _require_verilator():
    if shutil.which('verilator') is None:
        pytest.skip('verilator not found')


def _require_hdl(flavor: str):
    _require_verilator()
    if flavor == 'vhdl' and shutil.which('ghdl') is None:
        pytest.skip('ghdl not found')


@pytest.fixture(params=('verilog', 'vhdl'))
def rtl_flavor(request):
    flavor = request.param
    _require_hdl(flavor)
    return flavor


def _fsmemu_step_run(emu: FSMEmu, data: dict, steps: int) -> dict[str, np.ndarray]:
    """Cycle-accurate Python reference from the emulator's current state."""
    out = {p.name: np.empty((steps, p.size), dtype=np.float64) for p in emu.fsm.out_signals}
    for step in range(steps):
        for p in emu.fsm.inp_signals:
            emu.buffers[p.name][:] = data[p.name][step]
        emu.eval()
        for p in emu.fsm.out_signals:
            out[p.name][step] = emu.buffers[p.name]
        emu.tick()
        emu.eval()
    return out


def _fsmemu_run(fsm: FSM, data: dict, steps: int) -> dict[str, np.ndarray]:
    emu = FSMEmu(fsm)
    emu.soft_reset()
    return _fsmemu_step_run(emu, data, steps)


def _rtl_step_run(emu: RTLModel, data: dict, steps: int) -> dict[str, np.ndarray]:
    """Exercise the RTL binder's scalar step API from the DUT's current state."""
    data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
    out = {p.name: np.empty((steps, p.size), dtype=np.float64) for p in emu.fsm.out_signals}
    for step in range(steps):
        for p in emu.fsm.inp_signals:
            samples = data[p.name]
            value = samples[step] if samples.ndim == 1 and p.size == 1 else samples.reshape(samples.shape[0], p.size)[step]
            emu.set_port(p.name, value)
        emu.eval()
        for p in emu.fsm.out_signals:
            out[p.name][step] = emu.get_port(p.name)
        emu.tick()
        emu.eval()
    return out


def _run_both(fsm: FSM, data: dict, prj_name: str, path, flavor: str, steps: int | None = None) -> tuple[dict, dict]:
    """Compare the Verilated emulator against the cycle-accurate Python reference."""
    path = Path(path)
    if steps is None:
        steps = min(len(data[p.name]) for p in fsm.inp_signals)
    data = {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}
    tail = max((p.schedule.bias for p in fsm.out_signals if p.schedule is not None), default=0)
    ref_emu = FSMEmu(fsm)
    ref_emu.soft_reset()
    ref = ref_emu.run(data, steps=steps, extra_steps=tail)
    emu = RTLModel(fsm, path, prj_name=prj_name, flavor=flavor)
    emu.compile(nproc=1)
    emu.soft_reset()
    got = emu.run(data, steps=steps, extra_steps=tail)
    ref_step = _fsmemu_step_run(ref_emu, data, steps)
    step_got = _rtl_step_run(emu, data, steps)
    for name, expected in ref_step.items():
        np.testing.assert_array_equal(step_got[name], expected)
    return ref, got


def _trace_comb(k, i, f, expr):
    """Trace a CombLogic from an N-input FVArray; ``expr(inp)`` returns the (scalar) output."""
    inp = FVArray.from_kif(np.asarray(k), np.asarray(i), np.asarray(f))
    return optimize(trace(inp, expr(inp), optimize=False))


# --------------------------------------------------------------------------- MAC


def _mac_fsm():
    """acc <= acc + a*b  (8-bit unsigned operands, 20-bit accumulator)."""
    comb = _trace_comb([0, 0, 0], [20, 8, 8], [0, 0, 0], lambda x: quantize(x[0] + x[1] * x[2], 0, 20, 0))
    sin, sout = _comb_io_signals('mac', comb)
    a = Signal('a', True, ((0, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    b = Signal('b', True, ((0, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    acc = Signal('acc', False, ((0, 20, 0),), reg=True, mode='rw', rst_to=(0,))
    y = Signal('y', True, ((0, 20, 0),), reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    conns = (
        Conn(acc, sin[0:1]),
        Conn(a, sin[1:2]),
        Conn(b, sin[2:3]),
        Conn(sout, acc),  # clocked accumulate
        Conn(acc, y),
    )
    return FSM({'mac': comb}, conns)


def test_mac_accumulator(temp_directory, rtl_flavor):
    rng = np.random.default_rng(1)
    n = 24
    a = rng.integers(0, 16, n).astype(np.float64)
    b = rng.integers(0, 16, n).astype(np.float64)
    fsm = _mac_fsm()
    ref, got = _run_both(fsm, {'a': a, 'b': b}, 'mac_top', Path(temp_directory) / rtl_flavor / 'mac', rtl_flavor)
    np.testing.assert_array_equal(got['y'], ref['y'])
    np.testing.assert_array_equal(got['y'][:, 0], np.cumsum(a * b))  # no overflow at these magnitudes


# --------------------------------------------------------------------------- FIR


def _fir_fsm(coeffs):
    """y = sum_i coeff[i] * tap[i]; taps are a delay line fed from x (constant-coeff dot product)."""
    n = len(coeffs)
    comb = _trace_comb([1] * n, [8] * n, [0] * n, lambda x: quantize(np.dot(x, coeffs), 1, 16, 4))
    sin, sout = _comb_io_signals('fir', comb)
    x = Signal('x', True, ((1, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    taps = [Signal(f'tap{i}', False, ((1, 8, 0),), reg=True, mode='rw', rst_to=(0,)) for i in range(n)]
    y = Signal('y', True, ((1, 16, 4),), reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    conns = [Conn(x, taps[0])]
    conns += [Conn(taps[i - 1], taps[i]) for i in range(1, n)]  # shift register
    conns += [Conn(taps[i], sin[i : i + 1]) for i in range(n)]
    conns.append(Conn(sout, y))
    return FSM({'fir': comb}, tuple(conns))


def test_fir_filter(temp_directory, rtl_flavor):
    coeffs = [0.5, 0.25, 0.125]  # exactly representable with 4 fractional bits
    fsm = _fir_fsm(coeffs)
    rng = np.random.default_rng(2)
    x = rng.integers(-128, 128, 30).astype(np.float64)
    ref, got = _run_both(fsm, {'x': x}, 'fir_top', Path(temp_directory) / rtl_flavor / 'fir', rtl_flavor)
    np.testing.assert_array_equal(got['y'], ref['y'])

    # NumPy reference: y[n] = sum_i coeff[i] * x[n-i] (exact at these coefficients/inputs).
    expected = np.zeros(len(x))
    for n in range(len(x)):
        expected[n] = sum(coeffs[i] * x[n - i] for i in range(len(coeffs)) if n - i >= 0)
    np.testing.assert_array_equal(got['y'][:, 0], expected)


# --------------------------------------------------------------------------- IIR


def _iir_fsm(a=0.5, b=0.5):
    """Single-pole feedback: y <= quantize(b*x + a*y_prev), driven by a CombLogic block."""
    comb = _trace_comb([1, 1], [8, 8], [4, 4], lambda v: quantize(v[0] * b + v[1] * a, 1, 8, 4))
    sin, sout = _comb_io_signals('iir', comb)
    x = Signal('x', True, ((1, 8, 4),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    yreg = Signal('yreg', False, ((1, 8, 4),), reg=True, mode='rw', rst_to=(0,))
    y = Signal('y', True, ((1, 8, 4),), reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    conns = (
        Conn(x, sin[0:1]),
        Conn(yreg, sin[1:2]),  # y_prev feedback
        Conn(sout, yreg),  # clocked
        Conn(yreg, y),
    )
    return FSM({'iir': comb}, conns)


def test_iir_filter(temp_directory, rtl_flavor):
    fsm = _iir_fsm(a=0.5, b=0.5)
    # Impulse then zeros: y = 0.5, 0.25, 0.125, 0.0625, 0, ... (truncates below the 1/16 grid).
    x = np.zeros(8, dtype=np.float64)
    x[0] = 1.0
    ref, got = _run_both(fsm, {'x': x}, 'iir_top', Path(temp_directory) / rtl_flavor / 'iir', rtl_flavor)
    np.testing.assert_array_equal(got['y'], ref['y'])
    np.testing.assert_array_equal(got['y'][:, 0], np.array([0.5, 0.25, 0.125, 0.0625, 0.0, 0.0, 0.0, 0.0]))


# ----------------------------------------------------------------------- Counter


def _counter_fsm():
    """4-bit up counter using the load-enable shorthand; wraps mod 16."""
    comb = _trace_comb([0], [4], [0], lambda x: quantize(x[0] + 1.0, 0, 4, 0))  # +1 mod 16
    sin, sout = _comb_io_signals('inc', comb)
    rst = Signal('rst', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')  # active-high reset
    en = Signal('en', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    count = Signal('count', False, ((0, 4, 0),), reg=True, mode='rw', rst_if=rst, rst_to=(0,))
    y = Signal('y', True, ((0, 4, 0),), reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    conns = (
        Conn(count, sin[0:1]),
        Conn(sout, count, enable_if=en),  # count <= count+1 when en, otherwise hold
        Conn(count, y),
    )
    return FSM({'inc': comb}, conns)


def test_verilog_dynamic_alt_src_enable(temp_directory):
    a = Signal('a', True, ((0, 4, 0),), reg=False, mode='r')
    b = Signal('b', True, ((0, 4, 0),), reg=False, mode='r')
    sel = Signal('sel', True, ((0, 1, 0),), reg=False, mode='r')
    y = Signal('y', True, ((0, 4, 0),), reg=False, mode='w')
    fsm = FSM({}, (Conn(a, y, enable_if=sel, alt_src=b),))

    path = Path(temp_directory) / 'verilog' / 'dynamic_alt_src_mux'
    RTLModel(fsm, path, prj_name='dynamic_alt_src_mux', flavor='verilog').write()
    top = (path / 'src' / 'dynamic_alt_src_mux.v').read_text()

    assert 'if (sel)' not in top
    assert 'assign y[3:0] = sel ? a[3:0] : b[3:0];' in top
    assert top.count(' ? ') == 1


@pytest.mark.parametrize('flavor', ('verilog', 'vhdl'))
def test_sliced_controls_use_packed_bit_offsets(temp_directory, flavor):
    _require_hdl(flavor)
    din = Signal('din', True, ((0, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    dout = Signal('dout', True, ((0, 8, 0),) * 2, reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    controls = Signal('controls', True, ((0, 4, 0), (0, 1, 0), (0, 2, 0)), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    resets = Signal('resets', True, ((0, 4, 0), (0, 1, 0), (0, 2, 0)), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    memory_dyn = Signal(
        'memory',
        False,
        ((0, 8, 0),) * 5,
        reg=True,
        mode='rw',
        rst_if=resets[1:2],
        rst_to=(0, 0, 0, 0, 7),
        view=(0, 1),
        _dynamic_bias=(controls[2:3], 1),
    )
    memory_tail = memory_dyn.raw[4:5]
    fsm = FSM(
        {},
        (
            Conn(din, memory_dyn, enable_if=controls[1:2]),
            Conn(din, memory_tail, enable_if=controls[1:2]),
            Conn(memory_dyn, dout[0:1]),
            Conn(memory_tail, dout[1:2]),
        ),
    )

    path = Path(temp_directory) / flavor / 'sliced_control_offsets'
    model = RTLModel(fsm, path, prj_name='sliced_control_offsets', flavor=flavor)
    model.write()
    suffix = 'v' if flavor == 'verilog' else 'vhd'
    top = (path / 'src' / f'sliced_control_offsets.{suffix}').read_text()

    if flavor == 'verilog':
        assert 'if (resets[4]) begin' in top
        assert 'if (controls[4]) begin' in top
        assert 'r0[controls[6:5] * 8 +: 8] <= din[7:0];' in top
        assert 'assign dout[7:0] = r0[controls[6:5] * 8 +: 8];' in top
    else:
        dynamic_offset = 'to_integer(unsigned(controls(6 downto 5))) * 8'
        assert "if resets(4) = '1' then" in top
        assert "if controls(4) = '1' then" in top
        assert f'r0((({dynamic_offset}) + 7) downto ({dynamic_offset})) <= din(7 downto 0);' in top
        assert f'dout(7 downto 0) <= r0((({dynamic_offset}) + 7) downto ({dynamic_offset}));' in top

    data = {
        'din': np.array([0, 42, 9, 7, 0, 0], dtype=np.float64),
        'controls': np.array([[0, 0, 2], [0, 1, 2], [0, 0, 2], [0, 1, 1], [0, 0, 1], [0, 0, 2]], dtype=np.float64),
        'resets': np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]], dtype=np.float64),
    }
    ref, got = _run_both(fsm, data, 'sliced_control_offsets', path, flavor)
    np.testing.assert_array_equal(got['dout'], ref['dout'])
    np.testing.assert_array_equal(got['dout'][:, 0], np.array([0, 42, 0, 7, 42, 0], dtype=np.float64))
    np.testing.assert_array_equal(got['dout'][:, 1], np.array([7, 42, 42, 7, 7, 7], dtype=np.float64))


@pytest.mark.parametrize('consumer_first', (False, True))
def test_computed_dynamic_bias_ordering_is_connection_order_independent(consumer_first):
    src_index_in = Signal('src_index_in', True, ((0, 2, 0),), reg=False, mode='r')
    dst_index_in = Signal('dst_index_in', True, ((0, 2, 0),), reg=False, mode='r')
    src_index = Signal('src_index', False, ((0, 2, 0),), reg=False, mode='rw')
    dst_index = Signal('dst_index', False, ((0, 2, 0),), reg=False, mode='rw')
    source = Signal(
        'source',
        True,
        ((0, 8, 0),) * 4,
        reg=False,
        mode='r',
        view=(0, 1),
        _dynamic_bias=(src_index, 1),
    )
    destination = Signal(
        'destination',
        True,
        ((0, 8, 0),) * 4,
        reg=False,
        mode='w',
        view=(0, 1),
        _dynamic_bias=(dst_index, 1),
    )
    producers = (Conn(src_index_in, src_index), Conn(dst_index_in, dst_index))
    consumer = Conn(source, destination)
    conns = (consumer, *producers) if consumer_first else (*producers, consumer)
    assert FSM({}, (consumer, *producers)) == FSM({}, (*producers, consumer))
    emu = FSMEmu(FSM({}, conns))
    emu.buffers['src_index_in'][:] = 2
    emu.buffers['dst_index_in'][:] = 3
    emu.buffers['source'][:] = (11, 22, 33, 44)
    emu.buffers['destination'][:] = 0
    emu.eval()

    np.testing.assert_array_equal(emu.buffers['destination'], np.array([0, 0, 0, 33], dtype=np.float64))


def test_fsm_wire_topoordering(temp_directory, rtl_flavor):
    s0 = ModuloSchedule((0,), 1)
    comb = _trace_comb([0, 0], [8, 8], [0, 0], lambda x: quantize(x[0] + x[1], 0, 8, 0))
    comb_in, comb_out = _comb_io_signals('comb', comb)
    idx_comb = _trace_comb([0], [1], [0], lambda x: quantize(x[0], 0, 1, 0))
    idx_cin, idx_cout = _comb_io_signals('idx_comb', idx_comb)

    din = Signal('din', True, ((0, 8, 0),) * 4, reg=False, schedule=s0, mode='r')
    sel = Signal('sel', True, ((0, 1, 0),) * 2, reg=False, schedule=s0, mode='r')
    idx_in = Signal('idx_in', True, ((0, 1, 0),), reg=False, schedule=s0, mode='r')

    en = Signal('en', False, ((0, 1, 0),) * 2, reg=False, mode='rw')
    src_a = Signal('src_a', False, ((0, 8, 0),), reg=False, mode='rw')
    src_b = Signal('src_b', False, ((0, 8, 0),), reg=False, mode='rw')
    mux_y = Signal('mux_y', False, ((0, 8, 0),), reg=False, mode='rw')
    chain = Signal('chain', False, ((0, 8, 0),) * 2, reg=False, mode='rw')
    internal_wire = Signal('INTERNAL_wire', False, ((0, 8, 0),), reg=False, mode='rw')
    idx = Signal('idx', False, ((0, 1, 0),), reg=False, mode='rw')
    en_dyn = Signal('en', False, ((0, 1, 0),) * 2, reg=False, mode='rw', view=(0, 1), _dynamic_bias=(idx, 1))
    tmp = Signal('tmp', False, ((0, 8, 0),), reg=False, mode='rw')
    lanes = Signal('lanes', False, ((0, 8, 0),) * 4, reg=False, mode='rw')
    lanes_dyn = Signal('lanes', False, ((0, 8, 0),) * 4, reg=False, mode='rw', view=(1, 2), _dynamic_bias=(idx_cout, 2))

    dout = Signal('dout', True, ((0, 8, 0),), reg=False, schedule=s0, mode='w')
    sum_out = Signal('sum_out', True, ((0, 8, 0),), reg=False, schedule=s0, mode='w')

    conns = (
        Conn(lanes_dyn, dout),
        Conn(comb_out, sum_out),
        Conn(lanes[2:3], comb_in[1:2]),
        Conn(din[2:3], lanes[2:3]),
        Conn(internal_wire, comb_in[0:1]),
        Conn(chain[1:2], internal_wire),
        Conn(chain[0:1], chain[1:2]),
        Conn(mux_y, chain[0:1]),
        Conn(src_a, mux_y, enable_if=en_dyn, alt_src=src_b),
        Conn(din[0:1], src_a),
        Conn(din[1:2], src_b),
        Conn(sel, en),
        Conn(din[0:1], lanes[0:1]),
        Conn(din[1:2], lanes[1:2]),
        Conn(idx_in, idx),
        Conn(idx, idx_cin),
        Conn(tmp, lanes[3:4]),
        Conn(din[3:4], tmp),
    )
    logic = {'comb': comb, 'idx_comb': idx_comb}
    fsm = FSM(logic, conns)

    data = {
        'din': np.array([[10, 20, 30, 40], [11, 22, 33, 44], [5, 6, 7, 8], [200, 100, 50, 90]], dtype=np.float64),
        'sel': np.array([[0, 1], [0, 1], [0, 1], [1, 0]], dtype=np.float64),
        'idx_in': np.array([1, 0, 1, 0], dtype=np.float64),
    }
    ref, got = _run_both(fsm, data, 'wire_topo', Path(temp_directory) / rtl_flavor / 'wire_topo', rtl_flavor)
    np.testing.assert_array_equal(got['dout'], ref['dout'])
    np.testing.assert_array_equal(got['sum_out'], ref['sum_out'])
    np.testing.assert_array_equal(got['dout'][:, 0], np.array([40, 22, 8, 100], dtype=np.float64))
    np.testing.assert_array_equal(got['sum_out'][:, 0], np.array([40, 55, 12, 250], dtype=np.float64))

    gap_conns = (*conns[:3], Conn(lanes_dyn, lanes[2:3]), *conns[4:])
    gap_got = _fsmemu_run(FSM(logic, gap_conns), data, 4)
    np.testing.assert_array_equal(gap_got['dout'][:, 0], np.array([40, 22, 8, 100], dtype=np.float64))
    np.testing.assert_array_equal(gap_got['sum_out'][:, 0], np.array([50, 44, 13, 44], dtype=np.float64))

    with pytest.raises(ValueError, match='Double assignment'):
        FSM({}, (Conn(din[0:2], lanes[0:2]), Conn(din[1:3], lanes[1:3])))
    with pytest.raises(ValueError, match='self-loop at INTERNAL_'):
        FSM({'comb': comb}, (Conn(comb_out, comb_in[0:1]),))
    with pytest.raises(ValueError, match='self-loop on lanes'):
        FSM({}, (Conn(lanes_dyn, lanes[3:4]),))
    with pytest.raises(ValueError, match='Combinational loop among conns'):
        FSM({}, (Conn(src_a, src_b), Conn(src_b, src_a)))
    r0 = Signal('r', False, ((0, 8, 0),) * 2, reg=True, rst_to=(1, 2), view=(0, 1))
    r1 = Signal('r', False, ((0, 8, 0),) * 2, reg=True, rst_to=(1, 9), view=(1, 2))
    with pytest.raises(AssertionError, match='Conflicting declarations'):
        FSM({}, (Conn(din[0:1], r0), Conn(din[1:2], r1)))
    a0 = Signal('ra', False, ((0, 8, 0),) * 2, reg=False, view=(0, 1), attrs={'keep': 'true'})
    a1 = Signal('ra', False, ((0, 8, 0),) * 2, reg=False, view=(1, 2))
    with pytest.raises(AssertionError, match='Conflicting declarations'):
        FSM({}, (Conn(din[0:1], a0), Conn(din[1:2], a1)))


@pytest.mark.parametrize('reader_first', (False, True))
def test_fsm_wire_dynamic_span_bounds(reader_first: bool):
    lane = ((0, 4, 0),)
    x = Signal('x', True, lane, reg=False, mode='r')
    idx = Signal('i', True, ((0, 1, 0),), reg=False, mode='r')
    w_dyn = Signal('w', False, lane * 2, reg=False, view=(0, 1), _dynamic_bias=(idx, 1))
    w_hi = Signal('w', False, lane * 2, reg=False, view=(1, 2))
    y = Signal('y', True, lane, reg=False, mode='w')
    conns = (Conn(w_hi, y), Conn(x, w_dyn)) if reader_first else (Conn(x, w_dyn), Conn(w_hi, y))
    stim = {'x': np.array([[5.0], [9.0]]), 'i': np.ones((2, 1))}
    np.testing.assert_array_equal(FSM({}, conns).run(stim, scheduled=False)['y'].ravel(), [5.0, 9.0])

    # 1-bit index on 4-lane wire: [0:1]+i reaches [0:2], disjoint from [2:3]+w_dyn reaching [2:4].
    v_lo_w = Signal('v', False, lane * 4, reg=False, view=(0, 1), _dynamic_bias=(idx, 1))
    v_lo_r = Signal('v', False, lane * 4, reg=False, view=(0, 1), _dynamic_bias=(idx, 1))
    v_hi_w = Signal('v', False, lane * 4, reg=False, view=(2, 3), _dynamic_bias=(w_dyn, 1))
    v_top = Signal('v', False, lane * 4, reg=False, view=(3, 4))
    disjoint = (
        (Conn(v_top, y), Conn(v_lo_r, v_hi_w), Conn(x, v_lo_w), Conn(idx, w_dyn))
        if reader_first
        else (Conn(idx, w_dyn), Conn(x, v_lo_w), Conn(v_lo_r, v_hi_w), Conn(v_top, y))
    )
    raw_disjoint = FSM({}, disjoint, _optimized=True)
    assert 'w_idx' in unnest_dynamic_bias(raw_disjoint).signals
    np.testing.assert_array_equal(FSM({}, disjoint).run(stim, scheduled=False)['y'].ravel(), [5.0, 9.0])
    if not reader_first:
        np.testing.assert_array_equal(raw_disjoint.run(stim, scheduled=False)['y'].ravel(), [5.0, 9.0])

    # Stride-2 (mult > hi - lo) non-coalesced spans: even lanes {0, 2} and odd lanes {1, 3} are disjoint.
    s_even = Signal('s', False, lane * 4, reg=False, view=(0, 1), _dynamic_bias=(idx, 2))
    s_odd = Signal('s', False, lane * 4, reg=False, view=(1, 2), _dynamic_bias=(idx, 2))
    even_odd = (
        (Conn(s_odd, y), Conn(s_even, s_odd), Conn(x, s_even))
        if reader_first
        else (Conn(x, s_even), Conn(s_even, s_odd), Conn(s_odd, y))
    )
    np.testing.assert_array_equal(FSM({}, even_odd).run(stim, scheduled=False)['y'].ravel(), [5.0, 9.0])

    with pytest.raises(ValueError, match=r'^Combinational self-loop on w \(conn #0\)$'):
        FSM({}, (Conn(w_hi, w_dyn),))
    with pytest.raises(ValueError, match='Combinational loop'):
        FSM({}, (Conn(v_top, w_hi), Conn(x, v_hi_w)))
    with pytest.raises(ValueError, match=r'^Double assignment on w\[1:2\] by conns #0 and #1$'):
        FSM({}, (Conn(x, w_dyn), Conn(x, w_hi)))


def test_counter(temp_directory, rtl_flavor):
    fsm = _counter_fsm()
    # Count up past the 4-bit wrap, hold while disabled, then synchronous reset (active-high).
    rst = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.float64)
    en = np.array([1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.float64)
    ref, got = _run_both(fsm, {'rst': rst, 'en': en}, 'cnt_top', Path(temp_directory) / rtl_flavor / 'cnt', rtl_flavor)
    np.testing.assert_array_equal(got['y'], ref['y'])

    expected, c = [], 0
    for k in range(len(en)):
        c = 0 if rst[k] == 1 else ((c + 1) % 16 if en[k] else c)
        expected.append(c)
    np.testing.assert_array_equal(got['y'][:, 0], np.array(expected, dtype=np.float64))

    meta = json.loads((Path(temp_directory) / rtl_flavor / 'cnt' / 'metadata.json').read_text())
    assert meta['reg_bits'] == 4
    assert 'clock_period' in meta


def test_plain_comb_rtl_model(temp_directory, rtl_flavor):
    comb = _trace_comb(
        [1, 1],
        [7, 7],
        [0, 0],
        lambda x: FVArray(np.array([quantize(x[0] + x[1], 1, 8, 0), quantize(x[0] * 0 + 5, 0, 4, 0)])),
    )
    path = Path(temp_directory) / rtl_flavor / 'plain_comb'
    model = RTLModel(comb, path, prj_name='plain_comb', flavor=rtl_flavor)
    model.compile(nproc=1)

    assert model.reg_bits == 0
    assert model.latency == 0
    assert (path / 'model/comb.json.gz').exists()
    assert not (path / 'src/plain_comb.xdc').exists()
    assert not (path / 'src/plain_comb.sdc').exists()
    suffix = 'v' if rtl_flavor == 'verilog' else 'vhd'
    assert 'clk' not in (path / f'src/plain_comb.{suffix}').read_text()

    meta = json.loads((path / 'metadata.json').read_text())
    assert 'cost' in meta
    assert 'reg_bits' not in meta
    assert 'clock_period' not in meta

    rng = np.random.default_rng(42)
    x = rng.integers(-64, 64, size=(16, 2)).astype(np.float64)
    np.testing.assert_array_equal(model.predict(x, n_threads=2), comb.predict(x))

    c_comb = _trace_comb([1], [7], [0], lambda x: quantize(x[0] * 0 + 5, 0, 4, 0))
    c_path = Path(temp_directory) / rtl_flavor / 'const_comb'
    c_model = RTLModel(c_comb, c_path, prj_name='const_comb', flavor=rtl_flavor)
    c_model.write()
    assert c_model.reg_bits == 0 and not (c_path / 'src/const_comb.xdc').exists()
    assert 'clk' not in (c_path / f'src/const_comb.{suffix}').read_text()


def test_soft_reset_follows_registered_reset_control(temp_directory):
    _require_verilator()
    identity = _trace_comb([0], [4], [0], lambda x: quantize(x[0], 0, 4, 0))
    identity_in, identity_out = _comb_io_signals('identity', identity)
    rst = Signal('rst', True, ((0, 1, 0),), reg=False, mode='r')
    data = Signal('data', True, ((0, 4, 0),), reg=False, mode='r')
    rst_q = Signal('rst_q', False, ((0, 1, 0),) * 2, rst_to=(0, 0))
    ctrl = Signal('ctrl', False, ((0, 1, 0),) * 3, reg=False)
    state = Signal('state', False, ((0, 4, 0),), reg=True, mode='rw', rst_if=ctrl[2], rst_to=(0,))
    y = Signal('y', True, ((0, 4, 0),), reg=False, mode='w')
    fsm = FSM(
        {'identity': identity},
        (
            Conn(data, rst_q[0]),
            Conn(rst, rst_q[1]),
            Conn(data, ctrl[0]),
            Conn(rst_q, ctrl[1:3]),
            Conn(data, identity_in),
            Conn(identity_out, state),
            Conn(state, y),
        ),
        _optimized=True,
    )

    path = Path(temp_directory) / 'verilog' / 'registered_reset_control'
    model = RTLModel(fsm, path, prj_name='registered_reset_control', flavor='verilog')
    model.compile(nproc=1)

    config = (path / 'sim' / 'fsm_config.hh').read_text()
    assert 'static constexpr size_t n_reset_signals = 1;' in config
    assert 'static constexpr size_t reset_assert_cycles = 2;' in config

    model.set_port('rst', 0)
    model.set_port('data', 9)
    model.eval()
    model.tick()
    model.eval()
    assert model.get_port('y', scalar=True) == 9

    model.soft_reset()
    assert model.t == 0
    assert model.get_port('rst', scalar=True) == 0
    assert model.get_port('y', scalar=True) == 0


# -------------------------------------------------------------------------- FIFO


def _fifo_fsm(w=8, depth=4):
    """Circular FIFO: mem[wptr] <= din each cycle, wptr/rptr advance only on wr_en/rd_en,
    dout = mem[rptr]. The gated registers use the load-enable shorthand; the memory uses
    dynamic-bias addressing."""
    a = (depth - 1).bit_length()
    word = (0, w, 0)
    inc = _trace_comb([0], [a], [0], lambda x: quantize(x[0] + 1.0, 0, a, 0))  # +1 mod depth
    siw, sow = _comb_io_signals('incw', inc)
    sir, sor = _comb_io_signals('incr', inc)

    wr_en = Signal('wr_en', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    rd_en = Signal('rd_en', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    din = Signal('din', True, (word,), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    dout = Signal('dout', True, (word,), reg=False, schedule=ModuloSchedule((depth,), 1), mode='w')

    wptr = Signal('wptr', False, ((0, a, 0),), reg=True, mode='rw', rst_to=(0,))
    rptr = Signal('rptr', False, ((0, a, 0),), reg=True, mode='rw', rst_to=(0,))
    mem_w = Signal('mem', False, (word,) * depth, reg=True, view=(0, 1), _dynamic_bias=(wptr, 1))
    mem_r = Signal('mem', False, (word,) * depth, reg=True, view=(0, 1), _dynamic_bias=(rptr, 1))

    conns = (
        Conn(din, mem_w, enable_if=wr_en),  # mem[wptr] <= din when wr_en, otherwise hold
        Conn(wptr, siw[0:1]),
        Conn(sow, wptr, enable_if=wr_en),  # wptr advances only on wr_en
        Conn(rptr, sir[0:1]),
        Conn(sor, rptr, enable_if=rd_en),  # rptr advances only on rd_en
        Conn(mem_r, dout),  # dout = mem[rptr] (comb, dynamic bias)
    )
    return FSM({'incw': inc, 'incr': inc}, conns)


def test_sync_fifo(temp_directory, rtl_flavor):
    w, depth = 8, 4
    fsm = _fifo_fsm(w, depth)
    rng = np.random.default_rng(7)

    # Fill the FIFO, then drain it: the drained dout sequence must equal what was pushed.
    pushed = rng.integers(0, 1 << w, depth).astype(np.float64)
    wr_en = np.concatenate([np.ones(depth), np.zeros(depth)])
    rd_en = np.concatenate([np.zeros(depth), np.ones(depth)])
    din = np.concatenate([pushed, np.zeros(depth)])

    out_dir = Path(temp_directory) / rtl_flavor / 'fifo'
    ref, got = _run_both(fsm, {'wr_en': wr_en, 'rd_en': rd_en, 'din': din}, 'fifo_top', out_dir, rtl_flavor)
    src = (out_dir / 'src' / f'fifo_top.{"v" if rtl_flavor == "verilog" else "vhd"}').read_text()
    assert ('[0:3];' if rtl_flavor == 'verilog' else 'is array (0 to 3) of std_logic_vector(7 downto 0)') in src
    # First-word-fall-through: mem[rptr] shows each stored word the cycle before its pop
    # completes, so the head walks the FIFO in push order over the drain.
    np.testing.assert_array_equal(got['dout'], ref['dout'])
    np.testing.assert_array_equal(got['dout'][:depth, 0], pushed)


def _dynamic_reset_fsm(w=8, depth=4):
    a = (depth - 1).bit_length()
    word = (0, w, 0)
    rst = Signal('rst', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    wr_en = Signal('wr_en', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    addr = Signal('addr', True, ((0, a, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    din = Signal('din', True, (word,), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    dout = Signal('dout', True, (word,), reg=False, schedule=ModuloSchedule((1,), 1), mode='w')
    mem = Signal(
        'mem',
        False,
        (word,) * depth,
        reg=True,
        mode='rw',
        rst_if=rst,
        rst_to=(0,) * depth,
        view=(0, 1),
        _dynamic_bias=(addr, 1),
    )
    return FSM({}, (Conn(din, mem, enable_if=wr_en), Conn(mem, dout)))


def test_dynamic_view_reset_load_enable(temp_directory, rtl_flavor):
    fsm = _dynamic_reset_fsm()
    data = {
        'rst': np.array([1, 0, 0, 1], dtype=np.float64),
        'wr_en': np.array([0, 1, 0, 0], dtype=np.float64),
        'addr': np.array([0, 2, 2, 2], dtype=np.float64),
        'din': np.array([0, 42, 0, 0], dtype=np.float64),
    }
    out_dir = Path(temp_directory) / rtl_flavor / 'dyn_rst'
    ref, got = _run_both(fsm, data, 'dyn_rst_top', out_dir, rtl_flavor)
    src = (out_dir / 'src' / f'dyn_rst_top.{"v" if rtl_flavor == "verilog" else "vhd"}').read_text()
    assert ('reg [31:0]' if rtl_flavor == 'verilog' else 'std_logic_vector(31 downto 0)') in src
    np.testing.assert_array_equal(got['dout'], ref['dout'])
    np.testing.assert_array_equal(got['dout'][:, 0], np.array([0, 42, 42, 0], dtype=np.float64))


# ----------------------------------------------------------- 2x2 systolic array


def _systolic2x2_fsm():
    """Output-stationary 2x2 systolic matmul C = A @ B.

    Each PE(i,j) holds an accumulator and a MAC block (acc <= acc + a_in*b_in); `a`
    operands flow left->right and `b` operands flow top->bottom through pass-through
    registers.  Driven with the standard skewed operand streams, the four accumulators
    settle to the four entries of C.
    """
    logic, sin, sout = {}, {}, {}
    for i in range(2):
        for j in range(2):
            comb = _trace_comb([1, 1, 1], [18, 7, 7], [0, 0, 0], lambda x: quantize(x[0] + x[1] * x[2], 1, 18, 0))
            logic[f'mac{i}{j}'] = comb
            sin[i, j], sout[i, j] = _comb_io_signals(f'mac{i}{j}', comb)

    ar = [Signal(f'ar{i}', True, ((1, 7, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r') for i in range(2)]
    bc = [Signal(f'bc{j}', True, ((1, 7, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r') for j in range(2)]
    en = Signal('en', True, ((0, 1, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    # Only the edge PEs forward operands: areg[i] passes A across row i, breg[j] passes B down col j.
    areg = [Signal(f'areg{i}', False, ((1, 7, 0),), reg=True, mode='rw', rst_to=(0,)) for i in range(2)]
    breg = [Signal(f'breg{j}', False, ((1, 7, 0),), reg=True, mode='rw', rst_to=(0,)) for j in range(2)]
    acc = {ij: Signal(f'acc{ij[0]}{ij[1]}', False, ((1, 18, 0),), reg=True, mode='rw', rst_to=(0,)) for ij in sin}
    cout = {
        ij: Signal(f'c{ij[0]}{ij[1]}', True, ((1, 18, 0),), reg=False, schedule=ModuloSchedule((1,), 1), mode='w') for ij in sin
    }

    def a_in(i, j):
        return ar[i] if j == 0 else areg[i]  # column 0 from the left edge, else from the left neighbor's register

    def b_in(i, j):
        return bc[j] if i == 0 else breg[j]  # row 0 from the top edge, else from the upper neighbor's register

    conns = [Conn(ar[i], areg[i], enable_if=en) for i in range(2)] + [Conn(bc[j], breg[j], enable_if=en) for j in range(2)]
    for i in range(2):
        for j in range(2):
            ai, bi = a_in(i, j), b_in(i, j)
            conns += [Conn(acc[i, j], sin[i, j][0:1]), Conn(ai, sin[i, j][1:2]), Conn(bi, sin[i, j][2:3])]
            conns += [Conn(sout[i, j], acc[i, j], enable_if=en), Conn(acc[i, j], cout[i, j])]
    return FSM(logic, tuple(conns))


def test_systolic_2x2(temp_directory, rtl_flavor):
    fsm = _systolic2x2_fsm()
    rng = np.random.default_rng(11)
    A = rng.integers(-8, 8, (2, 2)).astype(np.float64)
    B = rng.integers(-8, 8, (2, 2)).astype(np.float64)
    z = 0.0
    # Standard skewed feed: row i of A enters left edge i cycles late; col j of B likewise.
    base = {
        'ar0': np.array([A[0, 0], A[0, 1], z, z, z, z]),
        'ar1': np.array([z, A[1, 0], A[1, 1], z, z, z]),
        'bc0': np.array([B[0, 0], B[1, 0], z, z, z, z]),
        'bc1': np.array([z, B[0, 1], B[1, 1], z, z, z]),
    }
    data = {name: np.insert(stream, 2, stream[2]) for name, stream in base.items()}
    data['en'] = np.array([1, 1, 0, 1, 1, 1, 1], dtype=np.float64)
    ref, got = _run_both(fsm, data, 'sys_top', Path(temp_directory) / rtl_flavor / 'sys', rtl_flavor, steps=7)
    for ij in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        np.testing.assert_array_equal(got[f'c{ij[0]}{ij[1]}'], ref[f'c{ij[0]}{ij[1]}'])
    c_emu = np.array([[got[f'c{i}{j}'][-1, 0] for j in range(2)] for i in range(2)])
    np.testing.assert_array_equal(c_emu, A @ B)


# --------------------------------------------------------- DSP multiply-add


def _dsp_madd_scheduled_fsm():
    """Pipelined DSP multiply-add y = a*b + c with c skewed by two cycles."""
    mul = _trace_comb([1, 1], [8, 8], [0, 0], lambda x: quantize(x[0] * x[1], 1, 16, 0))
    add = _trace_comb([1, 1], [16, 16], [0, 0], lambda x: quantize(x[0] + x[1], 1, 17, 0))
    sin_mul, sout_mul = _comb_io_signals('mul', mul)
    sin_add, sout_add = _comb_io_signals('add', add)

    a = Signal('a', True, ((1, 8, 0),), reg=False, schedule=ModuloSchedule((0, 1), 2), mode='r')
    b = Signal('b', True, ((1, 8, 0),), reg=False, schedule=ModuloSchedule((0, 1), 2), mode='r')
    c = Signal('c', True, ((1, 16, 0),), reg=False, schedule=ModuloSchedule((2, 3), 2), mode='r')
    y = Signal('y', True, ((1, 17, 0),), reg=False, schedule=ModuloSchedule((4, 5), 2), mode='w')

    areg = Signal('areg', False, ((1, 8, 0),), reg=True, mode='rw', rst_to=(0,))
    breg = Signal('breg', False, ((1, 8, 0),), reg=True, mode='rw', rst_to=(0,))
    mreg = Signal('mreg', False, ((1, 16, 0),), reg=True, mode='rw', rst_to=(0,))
    creg = Signal('creg', False, ((1, 16, 0),), reg=True, mode='rw', rst_to=(0,))
    preg = Signal('preg', False, ((1, 17, 0),), reg=True, mode='rw', rst_to=(0,))
    conns = (
        Conn(a, areg),
        Conn(b, breg),
        Conn(areg, sin_mul[0:1]),
        Conn(breg, sin_mul[1:2]),
        Conn(sout_mul, mreg),
        Conn(c, creg),
        Conn(mreg, sin_add[0:1]),
        Conn(creg, sin_add[1:2]),
        Conn(sout_add, preg),
        Conn(preg, y),
    )
    return FSM({'mul': mul, 'add': add}, conns)


def test_scheduled_run_dsp_madd(temp_directory, rtl_flavor):
    fsm = _dsp_madd_scheduled_fsm()
    rng = np.random.default_rng(19)
    a = rng.integers(-64, 64, 6).astype(np.float64)
    b = rng.integers(-64, 64, 6).astype(np.float64)
    c = rng.integers(-1024, 1024, 6).astype(np.float64)
    data = {'a': a, 'b': b, 'c': c}
    expected = (a * b + c)[:, None]

    ref = FSMEmu(fsm)
    ref.soft_reset()
    ref_out = ref.run(data, extra_steps=4, scheduled=True)
    np.testing.assert_array_equal(ref_out['y'], expected)

    path = Path(temp_directory) / rtl_flavor / 'scheduled_dsp_madd'
    emu = RTLModel(fsm, path, prj_name='dsp_madd_top', flavor=rtl_flavor)
    emu.compile(nproc=1)
    emu.soft_reset()
    got = emu.run(data, extra_steps=4, scheduled=True)
    np.testing.assert_array_equal(got['y'], ref_out['y'])
    np.testing.assert_array_equal(got['y'], expected)


# -------------------------------------------------------------


def _pair_sum_scheduled_fsm():
    """Accumulate pairs: output x[0]+x[1], x[2]+x[3], ... on every other cycle."""
    add = _trace_comb([1, 1], [9, 8], [0, 0], lambda x: quantize(x[0] + x[1], 1, 9, 0))
    sin_add, sout_add = _comb_io_signals('add', add)
    toggle = _trace_comb([0], [1], [0], lambda x: quantize(x[0] + 1.0, 0, 1, 0))
    sin_toggle, sout_toggle = _comb_io_signals('toggle', toggle)

    inp = Signal('inp', True, ((1, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 2), mode='r')
    y = Signal('y', True, ((1, 9, 0),), reg=False, schedule=ModuloSchedule((2, 3), 2), mode='w')
    acc = Signal('acc', False, ((1, 9, 0),), reg=True, mode='rw', rst_to=(0,))
    phase = Signal('phase', False, ((0, 1, 0),), reg=True, mode='rw', rst_to=(0,))
    conns = (
        Conn(acc, sin_add[0:1]),
        Conn(inp, sin_add[1:2]),
        Conn(sout_add, acc, enable_if=phase, alt_src=inp),
        Conn(phase, sin_toggle[0:1]),
        Conn(sout_toggle, phase),
        Conn(acc, y),
    )
    return FSM({'add': add, 'toggle': toggle}, conns)


def test_scheduled_run_pair_sum(temp_directory, rtl_flavor):
    fsm = _pair_sum_scheduled_fsm()
    data = {'inp': np.array([2, -3, 4, 5, -6, 7], dtype=np.float64)}
    expected = np.array([[-1], [9], [1]], dtype=np.float64)
    tail = 2

    ref = FSMEmu(fsm)
    ref.soft_reset()
    ref_out = ref.run(data, scheduled=True, extra_steps=tail)
    np.testing.assert_array_equal(ref_out['y'], expected)

    path = Path(temp_directory) / rtl_flavor / 'scheduled_pair_sum'
    emu = RTLModel(
        fsm,
        path,
        prj_name='pair_sched_top',
        flavor=rtl_flavor,
    )
    emu.compile(nproc=1)
    emu.soft_reset()
    got = emu.run(data, scheduled=True, extra_steps=tail)
    np.testing.assert_array_equal(got['y'], ref_out['y'])
    np.testing.assert_array_equal(got['y'], expected)


def test_hdl_identifier_sanitization(temp_directory, rtl_flavor):
    comb = _trace_comb([0, 0], [8, 8], [0, 0], lambda x: quantize(x[0] + x[1], 0, 9, 0))
    sin, sout = _comb_io_signals('0-blk_', comb)
    inp = Signal('0in', True, ((0, 8, 0),), reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    sig_kw = Signal('module', False, ((0, 8, 0),), reg=False, mode='rw')
    sig_a = Signal('a-b', False, ((0, 8, 0),), reg=True, mode='rw', rst_to=(0,))
    sig_b = Signal('a_b', False, ((0, 9, 0),), reg=True, mode='rw', rst_to=(0,))
    out = Signal('out-put_', True, ((0, 9, 0),), reg=True, schedule=ModuloSchedule((3,), 1), mode='w', rst_to=(5,))
    fsm = FSM(
        {'0-blk_': comb},
        (
            Conn(inp, sig_kw),
            Conn(sig_kw, sig_a),
            Conn(sig_a, sin[0:1]),
            Conn(inp, sin[1:2]),
            Conn(sout, sig_b),
            Conn(sig_b, out),
        ),
        _optimized=True,
    )
    fsm = demote_output_regs(fsm)

    path = Path(temp_directory) / rtl_flavor / 'adversarial_names'
    with pytest.warns(UserWarning):
        model = RTLModel(fsm, path, prj_name='0-bad-top_', flavor=rtl_flavor)
        model.compile(nproc=1)

    assert list(model.fsm.logic) == ['0-blk_']
    x = np.array([3, 7, 11, 5, 9, 2], dtype=np.float64)
    ref_emu = FSMEmu(fsm)
    ref_emu.soft_reset()
    ref = ref_emu.run({'0in': x}, steps=len(x), extra_steps=3)
    model.soft_reset()
    assert model.get_port('out-put_', scalar=True) == 5.0
    got = model.run({'0in': x}, steps=len(x), extra_steps=3)
    np.testing.assert_array_equal(got['out-put_'], ref['out-put_'])


def test_zero_bit_const_prop_orphan_and_disjoint_io(temp_directory, rtl_flavor):
    z_comb = _trace_comb([0], [4], [0], lambda x: quantize(x[0] * 0, 0, 0, 0))
    c_comb = _trace_comb([0], [0], [0], lambda x: quantize(x[0] * 0 + 3, 0, 2, 0))
    add_comb = _trace_comb([0, 0], [4, 2], [0, 0], lambda x: quantize(x[0] + x[1], 0, 5, 0))
    sz_in, sz_out = _comb_io_signals('zblk', z_comb)
    sc_in, sc_out = _comb_io_signals('cblk', c_comb)
    sa_in, sa_out = _comb_io_signals('add', add_comb)

    s0 = ModuloSchedule((0,), 1)
    s1 = ModuloSchedule((1,), 1)
    x = Signal('x', True, ((0, 4, 0),), reg=False, schedule=s0, mode='r')
    orphan_in = Signal('orphan_in', True, ((0, 4, 0),), reg=False, schedule=s0, mode='r')
    z_ctrl = Signal('z_ctrl', True, ((0, 0, 0),), reg=False, schedule=s0, mode='r')
    hi_in = Signal('hi_in', True, ((0, 4, -2),), reg=False, schedule=s0, mode='r')
    z_int = Signal('z_int', False, ((0, 0, 0),), reg=True, mode='rw', rst_if=z_ctrl, rst_to=(0,))
    acc = Signal('acc', False, ((0, 5, 0),), reg=True, mode='rw', rst_if=z_ctrl, rst_to=(0,))
    y = Signal('y', True, ((0, 5, 0),), reg=False, schedule=s1, mode='w')
    z_out = Signal('z_out', True, ((0, 0, 0),), reg=False, schedule=s1, mode='w')
    lo_out = Signal('lo_out', True, ((0, -2, 4),), reg=False, schedule=s0, mode='w')

    conns = (
        Conn(orphan_in, sz_in), Conn(sz_out, z_int), Conn(z_int, z_out), Conn(z_int, sc_in),
        Conn(x, sa_in[0:1]), Conn(sc_out, sa_in[1:2]), Conn(sa_out, acc), Conn(acc, y), Conn(hi_in, lo_out),
    )  # fmt: skip
    fsm = FSM({'zblk': z_comb, 'cblk': c_comb, 'add': add_comb}, conns)
    assert all(s.width > 0 for s in fsm.internal_signals)
    conn_sigs = {s.name for c in fsm.conns for s in (c.src, c.dst, c.enable_if, c.alt_src) if s is not None}
    assert set(fsm._inp_signal_names + fsm._out_signal_names) - conn_sigs == {'orphan_in', 'z_ctrl', 'z_out'}
    save_path = Path(temp_directory) / f'{rtl_flavor}.json.gz'
    fsm.save(save_path)
    assert FSM.load(save_path) == fsm

    data = {
        'x': np.array([0, 1, 2, 5, 10], dtype=np.float64),
        'orphan_in': np.array([9, 8, 7, 6, 5], dtype=np.float64),
        'z_ctrl': np.zeros(5, dtype=np.float64),
        'hi_in': np.array([0, 4, 8, 12, 4], dtype=np.float64),
    }
    ref, got = _run_both(fsm, data, 'zero_disjoint_top', Path(temp_directory) / rtl_flavor / 'zero_disjoint', rtl_flavor)
    np.testing.assert_array_equal(got['y'], ref['y'])
    np.testing.assert_array_equal(got['y'][:, 0], data['x'] + 3.0)
    np.testing.assert_array_equal(got['lo_out'], 0.0)
    np.testing.assert_array_equal(got['z_out'], ref['z_out'])


@pytest.mark.parametrize('ext', ('.json', '.json.gz'))
def test_load_design_roundtrip(tmp_path, ext: str):
    from alkaid import CombLogic, load_design

    comb = _trace_comb([1, 1], [8, 8], [0, 0], lambda v: quantize(v[0] + v[1], 1, 9, 0))
    fsm = _counter_fsm()
    comb_path = tmp_path / f'comb{ext}'
    fsm_path = tmp_path / f'fsm{ext}'
    comb.save(comb_path)
    fsm.save(fsm_path)

    loaded_comb = load_design(comb_path)
    loaded_fsm = load_design(fsm_path)
    assert isinstance(loaded_comb, CombLogic) and loaded_comb == comb
    assert isinstance(loaded_fsm, FSM) and loaded_fsm == fsm

    if ext == '.json':
        bad_path = tmp_path / 'bad.json'
        bad_path.write_text(json.dumps({'meta': 'Bogus'}))
        with pytest.raises(ValueError, match='Unknown model type'):
            load_design(bad_path)


def test_sole_reset_ports_and_resumed_scheduled_run(temp_directory, rtl_flavor):
    word = ((1, 8, 0),)
    s_in, s_out = ModuloSchedule((0, 1), 2), ModuloSchedule((3, 4), 2)
    rst0 = Signal('rst0', True, ((0, 1, 0),), reg=False, mode='r')
    x = Signal('x', True, word, reg=False, schedule=s_in, mode='r')
    rst1 = Signal('rst1', True, ((0, 1, 0),), reg=False, mode='r')
    r0 = Signal('r0', False, word, reg=True, rst_if=rst0, rst_to=(0,), mode='rw')
    y0 = Signal('y0', True, word, reg=True, rst_if=rst0, rst_to=(0,), schedule=s_out, mode='w')
    y1 = Signal('y1', True, word, reg=True, rst_if=rst1, rst_to=(0,), schedule=s_out, mode='w')
    fsm = FSM({}, (Conn(r0, y0), Conn(x, r0), Conn(r0, y1)))
    assert [s.name for s in fsm.inp_signals] == ['rst0', 'rst1', 'x']
    assert [s.name for s in fsm.fed_signals] == ['x'] and [s.name for s in fsm.reset_signals] == ['rst0', 'rst1']

    stim = np.array([[10.0], [-20.0], [30.0], [40.0]])
    emu = FSMEmu(fsm)
    rtl = RTLModel(fsm, Path(temp_directory) / rtl_flavor / 'sched_rst_resumed', prj_name='sched_rst_top', flavor=rtl_flavor)
    rtl.compile(openmp=True, nproc=1)
    np.testing.assert_array_equal(rtl.run(stim, steps=8, extra_steps=2, n_threads=2)['y0'], stim)

    for runner in (emu, rtl):
        pred = runner.predict(stim) if runner is emu else runner.predict(stim, n_threads=1, always_return_dict=True)  # type: ignore
        assert isinstance(pred, dict)
        np.testing.assert_array_equal(pred['y0'], stim)
        np.testing.assert_array_equal(pred['y1'], stim)

        runner.soft_reset()
        c1, c2 = runner.run(stim[:1])['y0'], runner.run(stim[1:])['y0']
        c3 = runner.run(np.empty((0, 1)), steps=0, extra_steps=3)['y0']
        assert len(c1) == 0 and len(c2) == 2 and len(c3) == 2
        np.testing.assert_array_equal(np.concatenate([c1, c2, c3]), stim)

        # Partial & full reset inputs; omitted rst1 holds 1 until soft_reset() clears it to 0.
        runner.soft_reset()
        part = runner.run({'x': stim[:2], 'rst1': np.ones((2, 1))}, scheduled=False)
        held = runner.run({'x': stim[2:3]}, scheduled=False)
        np.testing.assert_array_equal(part['y0'], [[0.0], [0.0]])
        np.testing.assert_array_equal(held['y0'], [[10.0]])
        np.testing.assert_array_equal(held['y1'], [[0.0]])
        runner.soft_reset()
        np.testing.assert_array_equal(runner.run([stim[:2], np.ones((2, 1))], scheduled=False)['y0'], [[0.0], [0.0]])
        runner.soft_reset()
        both = runner.run([np.zeros((3, 1)), np.ones((3, 1)), stim[:3]], scheduled=False)
        np.testing.assert_array_equal(both['y0'], [[0.0], [0.0], [10.0]])
        np.testing.assert_array_equal(both['y1'], [[0.0], [0.0], [0.0]])

    # Dual-use reset port (also read by a Conn) stays mandatory in fed_signals.
    dual_fsm = FSM({}, (Conn(x, r0), Conn(r0, y0), Conn(rst0, Signal('e', True, ((0, 1, 0),), reg=False, mode='w'))))
    assert dual_fsm.reset_signals == () and [s.name for s in dual_fsm.fed_signals] == ['rst0', 'x']
    with pytest.raises(AssertionError, match='Missing input port rst0'):
        FSMEmu(dual_fsm).run({'x': stim})


def test_child_to_child_cosim(tmp_path, rtl_flavor):
    def port(name, mode):
        return Signal(name, True, ((0, 8, 0),), reg=False, mode=mode)

    child = FSM({}, (Conn(port('d', 'r'), port('q', 'w')),))
    x, y = port('x', 'r'), port('y', 'w')
    insts = (('s', {'d': 'x', 'q': 'link'}), ('s', {'d': 'link', 'q': 'y'}))

    def chain(*extra):
        return FSM({}, (), extra_signals=(x, y, *extra), submodules={'s': child}, sub_insts=insts)

    top = chain()
    (link,) = top.internal_signals
    assert link.width == 8 and top._inp_signal_names == ['x'] and top._out_signal_names == ['y']
    assert list(top._signals) == sorted(top._signals)
    assert chain(Signal('link', False, x.precisions, reg=False)) == top
    assert 'unused' not in chain(Signal('unused', False, x.precisions)).signals
    p_a, p_b, p_c = port('a', 'r'), port('b', 'r'), port('c', 'r')
    f_ab = FSM({}, (), (p_c, p_b, p_a, y), _io_order=('b',), submodules={'s': child}, sub_insts=(('s', {'d': 'a', 'q': 'y'}),))
    f_ba = FSM({}, (), (p_a, p_c, p_b, y), _io_order=('b',), submodules={'s': child}, sub_insts=(('s', {'d': 'a', 'q': 'y'}),))
    assert f_ab._inp_signal_names == ['b', 'a', 'c'] and f_ab == f_ba
    model = RTLModel(top, tmp_path, prj_name='chain', flavor=rtl_flavor)
    model.compile(nproc=1)
    data = np.array([[2.0], [173.0]])
    np.testing.assert_array_equal(model.run({'x': data})['y'], data)


def test_port_drivers():
    word = ((0, 8, 0),)
    a = Signal('a', True, word, reg=False, mode='r')
    b = Signal('b', True, word, reg=False, mode='w')
    child = FSM({}, (Conn(a, b),))
    with pytest.raises(AssertionError, match='Unassigned bits on a'):
        FSM({}, (), extra_signals=(b,), submodules={'s': child})
    with pytest.raises(AssertionError, match='Unassigned bits on b'):
        FSM({}, (), extra_signals=(b,))
    with pytest.raises(AssertionError, match='Unassigned bits on r'):
        FSM({}, (Conn(Signal('r', False, word, reg=True), b),))
    w2 = Signal('w2', False, word * 2, reg=False)
    with pytest.raises(AssertionError, match='Unassigned bits on w2'):
        FSM({}, (Conn(a, w2[0:1]), Conn(w2[0:1], b)))
    with pytest.raises(AssertionError, match='Double assignment on b'):
        FSM({}, (Conn(a, b),), submodules={'s': child})
    for ports in ((a,), (a, b)):
        with pytest.raises(AssertionError, match='Double assignment on b'):
            FSM({}, (), extra_signals=ports, submodules={'s': child, 't': child})
    with pytest.raises(AssertionError, match='Double assignment on a'):
        FSM({}, (), extra_signals=(a,), submodules={'s': child}, sub_insts=(('s', {'b': 'a'}),))
    with pytest.raises(AssertionError, match='Double assignment on a'):
        FSM({}, (Conn(Signal('c', True, word, reg=False, mode='r'), a),))


def test_submodules_hierarchy_and_flatten(tmp_path):
    from alkaid import load_design
    from alkaid.stateful import flatten_fsm
    from alkaid.stateful.passes import sanitize_hdl_fsm

    w = ((1, 8, 0),)
    rst = Signal('rst', True, ((0, 1, 0),), reg=False, mode='r')
    inc = _trace_comb([1], [8], [0], lambda v: quantize(v[0] + 1, 1, 8, 0))
    si, so = _comb_io_signals('sub0_inc', inc)
    pi, po = _comb_io_signals('sub0_inc', inc)
    r = Signal('r', False, w, reg=True, rst_if=rst, rst_to=(0,))
    sub = FSM(
        {'sub0_inc': inc},
        (Conn(Signal('a-d', True, w, reg=False, mode='r'), si), Conn(so, r), Conn(r, Signal('a-q', True, w, reg=True, mode='w'))),
        name='0-stage',
    )
    ip = FSM(
        {},
        (Conn(Signal('a-q', True, w, reg=False, mode='r'), Signal('b-q', True, w, reg=False, mode='w')),),
        name='pass_ip',
        larp=True,
    )
    x = Signal('x', True, w, reg=False, schedule=ModuloSchedule((0,), 1), mode='r')
    y = Signal('y', True, w, reg=True, rst_if=rst, rst_to=(0,), schedule=ModuloSchedule((3,), 1), mode='w')
    parent = FSM(
        {'sub0_inc': inc},
        (
            Conn(x, Signal('a-d', False, w, reg=False)),
            Conn(Signal('b-q', False, w, reg=False), pi),
            Conn(po, Signal('sub0_r', False, w, reg=False)),
            Conn(Signal('sub0_r', False, w, reg=False), y),
        ),
        name='hier_core',
        submodules={'0-stage': sub, 'pass_ip': ip},
    )

    assert not any(s.reg for m in (parent, *parent.submodules.values()) for s in m.out_signals)
    flat = flatten_fsm(parent)
    assert not flat.submodules and parent.reg_bits == flat.reg_bits == 27 and parent.II == 1 and parent.latency == 3
    assert [s.name for s in parent.fed_signals] == ['x'] and [s.name for s in parent.reset_signals] == ['rst']
    assert RTLModel(parent, tmp_path / 'rtl', ternary_fuse=False)._prj_name == 'hier_core'

    stim = np.array([[2.0], [-3.0], [4.0]])
    np.testing.assert_array_equal(parent.predict(stim)['y'].ravel(), [4.0, -1.0, 6.0])

    parent.save(tmp_path / 'hier.json.gz')
    reloaded = load_design(tmp_path / 'hier.json.gz')
    assert isinstance(reloaded, FSM) and reloaded == parent
    assert [(s.name, s.meta, s.larp) for s in reloaded.submodules.values()] == [
        ('fsm_0', '0-stage', False),
        ('pass_ip', None, True),
    ]
    assert sanitize_hdl_fsm(parent, flavor='vhdl', top_name='top_hier') is parent

    sel = Signal('sel', False, ((0, 1, 0),), rst_to=(1,))
    z_rst = Signal('z_rst', False, ((0, 1, 0),) * 2, rst_if=rst, rst_to=(1, 0))
    z_rst_dyn = Signal('z_rst', False, z_rst.precisions, rst_if=rst, rst_to=(1, 0), view=(0, 1), _dynamic_bias=(sel, 1))
    r_dyn = Signal('r', False, w, rst_if=z_rst_dyn, rst_to=(0,))
    r_out = Signal('r_out', False, w, reg=True)
    raw_sub = FSM(
        {'sub0_inc': inc},
        (
            Conn(Signal('a-d', True, w, reg=False, mode='r'), si),
            Conn(so, r_dyn),
            Conn(r_dyn, r_out),
            Conn(z_rst_dyn, z_rst[1:2]),
            Conn(r_out, Signal('a-q', True, w, reg=False, mode='w')),
        ),
        _optimized=True,
        name='0-stage',
    )
    raw_ip = FSM(
        {},
        (Conn(Signal('a-q', True, w, reg=False, mode='r'), Signal('b-q', True, w, reg=False, mode='w')),),
        _optimized=True,
        name='pass_ip',
        larp=True,
    )
    raw_parent = FSM(
        {'sub0_inc': inc},
        (
            Conn(x, Signal('a-d', False, w, reg=False)),
            Conn(Signal('b-q', False, w, reg=False), pi),
            Conn(po, Signal('sub0_r', False, w, reg=False)),
            Conn(Signal('sub0_r', False, w, reg=False), y),
        ),
        _optimized=True,
        name='hier_core',
        submodules={'0-stage': raw_sub, 'pass_ip': raw_ip},
    )
    with pytest.warns(UserWarning):
        san = sanitize_hdl_fsm(raw_parent, flavor='vhdl', top_name='top_hier')
    assert [(s.name, s.larp) for s in san.submodules.values()] == [('p_0_stage', False), ('pass_ip', True)]
    np.testing.assert_array_equal(san.predict(stim)['y'].ravel(), [4.0, -1.0, 6.0])


def _hierarchical_lut_fsm(*, larp=False, attrs: dict[str, str | int | bool] | None = None):
    u4 = ((0, 4, 0),)
    table = np.arange(16, dtype=np.float64) ** 2 % 13
    lut = _trace_comb([0], [4], [0], lambda v: quantize(v[0].lookup(table), 0, 4, 0))
    lut_in, lut_out = _comb_io_signals('lut', lut)
    din = Signal('din', True, u4, reg=False, mode='r')
    dout = Signal('dout', True, u4, reg=True, mode='w', rst_to=(0,))
    stage = FSM({'lut': lut}, (Conn(din, lut_in), Conn(lut_out, dout)), name='lut_stage', larp=larp)

    x = Signal('x', True, u4, reg=False, mode='r')
    y = Signal('y', True, u4, reg=False, mode='w', attrs=attrs)
    return FSM(
        {},
        (
            Conn(x, Signal('din', False, u4, reg=False, attrs=attrs)),
            Conn(Signal('dout', False, u4, reg=False, attrs=attrs), y),
        ),
        name='hier_core',
        submodules={'stage': stage},
    )


def test_submodule_hierarchical_emission(tmp_path, rtl_flavor):
    model = RTLModel(_hierarchical_lut_fsm(), tmp_path, flavor=rtl_flavor)
    model.compile(nproc=1)
    suffix, comment = ('v', '//') if rtl_flavor == 'verilog' else ('vhd', '--')
    src = tmp_path / 'src'
    assert 'fsm_0' in (src / f'hier_core.{suffix}').read_text()
    assert f'{comment} lut_stage' in (src / f'fsm_0.{suffix}').read_text()
    assert (src / f'hier_core_tables.{suffix}').is_file()
    got = model.run({'x': np.array([2.0, 4.0, 5.0, 0.0])}, scheduled=False)
    np.testing.assert_array_equal(got['y'].ravel(), [0, 4, 3, 12])


@pytest.mark.parametrize(('flavor', 'suffix'), [('verilog', 'v'), ('vhdl', 'vhd')])
def test_larp_submodule_emission(tmp_path, flavor, suffix):
    attrs: dict[str, str | int | bool] = {'keep': 'true', 'max_fanout': 32}
    fsm = _hierarchical_lut_fsm(larp=True, attrs=attrs)
    RTLModel(fsm, tmp_path, flavor=flavor).write()
    assert FSM.load(tmp_path / 'model/fsm.json.gz') == fsm
    src = tmp_path / 'src'
    core = (src / f'hier_core.{suffix}').read_text()
    wrapper = (src / f'hier_core_wrapper.{suffix}').read_text()
    assert 'lut_stage' in core
    assert {p.stem for p in src.glob(f'*.{suffix}')} == {'hier_core', 'hier_core_wrapper'}
    assert 'keep' not in wrapper
    if flavor == 'verilog':
        assert '(* keep = "true", max_fanout = 32 *) output wire [3:0] y' in core
        assert core.count('(* keep = "true", max_fanout = 32 *)') == 3
    else:
        assert core.count('attribute keep: string;') == 1
        assert core.count('attribute max_fanout: integer;') == 1
        assert core.count(': signal is 32;') == 3
        entity = core.split('end entity hier_core;')[0]
        assert 'attribute keep of y: signal is "true";' in entity


def test_fold_invariant_lanes_and_cse():
    from alkaid.stateful import canonicalize_fsm, general_optimization
    from alkaid.stateful.passes import common_subexpression_elimination, fold_invariant_lanes

    p6, p13 = ((0, 6, 0),), ((0, 13, 0),)
    madd = _trace_comb([0, 0, 0], [6, 6, 6], [0, 0, 0], lambda v: quantize(v[0] * v[1] + v[2], 0, 13, 0))
    add = _trace_comb([0, 0], [6, 6], [0, 0], lambda v: quantize(v[0] + v[1], 0, 6, 0))
    m1_in, m1_out = _comb_io_signals('m1', madd)
    m2_in, m2_out = _comb_io_signals('m2', madd)
    c1_in, c1_out = _comb_io_signals('c1', add)
    c2_in, c2_out = _comb_io_signals('c2', add)
    sm1_in, sm1_out = _comb_io_signals('sm1', madd)
    sm2_in, sm2_out = _comb_io_signals('sm2', madd)

    x = Signal('x', True, p6, reg=False, mode='r')
    k2, k3 = Signal('k2', False, p6, reg=True, rst_to=(2,)), Signal('k3', False, p6, reg=True, rst_to=(3,))
    k7, sk_const = Signal('k7', False, p6, reg=True, rst_to=(7,)), Signal('sk', False, p6, reg=True, rst_to=(5,))
    sx, sk = Signal('sx', True, p6 * 2, reg=False, mode='r'), Signal('sk', True, p6, reg=False, mode='r')
    w_sx = Signal('sx', False, p6 * 2, reg=False)

    sub_conns = (
        Conn(sx[0:1], sm1_in[0:1]),
        Conn(sk, sm1_in[1:2]),
        Conn(sx[1:2], sm1_in[2:3]),
        Conn(sx[0:1], sm2_in[0:1]),
        Conn(sk, sm2_in[1:2]),
        Conn(sx[1:2], sm2_in[2:3]),
        Conn(sm1_out, Signal('sq1', True, p13, reg=False, mode='w')),
        Conn(sm2_out, Signal('sq2', True, p13, reg=False, mode='w')),
        Conn(sk, Signal('sc', True, p6, reg=False, mode='w')),
    )
    conns = (
        Conn(k2, c1_in[0:1]),
        Conn(k3, c1_in[1:2]),
        Conn(c1_out, c2_in[0:1]),
        Conn(k2, c2_in[1:2]),
        Conn(x, m1_in[0:1]),
        Conn(Signal('sc', False, p6, reg=False), m1_in[1:2]),
        Conn(c2_out, m1_in[2:3]),
        Conn(x, m2_in[0:1]),
        Conn(c1_out, m2_in[1:2]),
        Conn(k7, m2_in[2:3]),
        Conn(m1_out, Signal('y1', True, p13, reg=False, mode='w')),
        Conn(m2_out, Signal('y2', True, p13, reg=False, mode='w')),
        Conn(x, w_sx[0:1]),
        Conn(c2_out, w_sx[1:2]),
        Conn(Signal('sq1', False, p13, reg=False), Signal('sy1', True, p13, reg=False, mode='w')),
        Conn(Signal('sq2', False, p13, reg=False), Signal('sy2', True, p13, reg=False, mode='w')),
    )

    # Default-on in FSM(): c1=2+3=5 and c2=5+2=7 fold away, specializing m1 and m2 to 5*x+7 and merging them into m1.
    raw = FSM(
        {'c1': add, 'c2': add, 'm1': madd, 'm2': madd},
        conns,
        extra_signals=(sk_const,),
        _optimized=True,
        submodules={'sub_madd': FSM({'sm1': madd, 'sm2': madd}, sub_conns, _optimized=True, name='sub_madd')},
    )
    opt = FSM(
        {'c1': add, 'c2': add, 'm1': madd, 'm2': madd},
        conns,
        extra_signals=(sk_const,),
        submodules={'sub_madd': FSM({'sm1': madd, 'sm2': madd}, sub_conns, name='sub_madd')},
    )
    assert set(opt.logic) == {'c0'} and set(opt.submodules['m0'].logic) == {'c0'}
    assert opt.submodules['m0'].name == 'fsm_0' and opt.submodules['m0'].meta == 'sub_madd'
    assert len(opt.submodules['m0'].inp_signals) == 1 and 'sk' not in opt.signals
    assert not any(op.opcode == 7 for comb in (*opt.logic.values(), *opt.submodules['m0'].logic.values()) for op in comb.ops)
    assert general_optimization(opt) is opt
    assert canonicalize_fsm(opt) is opt
    assert fold_invariant_lanes(opt) is opt and common_subexpression_elimination(opt) is opt
    assert len(opt.writes_into('INTERNAL_c0_inp')) == 1
    assert opt.reads_from('INTERNAL_c0_outp') == opt.uses('INTERNAL_c0_outp')
    with pytest.raises(AssertionError, match='must be present in FSM'):
        opt.replace('x', 'nonexistent')

    a, a2, b = (
        Signal('a', True, p6 * 2, reg=False, mode='r'),
        Signal('a2', True, p6 * 2, reg=False, mode='r'),
        Signal('b', True, p6 * 2, reg=False, mode='w'),
    )
    w_shared = Signal('w', False, p6 * 2, reg=False)
    f_shared = FSM(
        {}, (Conn(a, w_shared), Conn(w_shared[0:1], b[0:1]), Conn(a[1:2], b[1:2])), extra_signals=(a2,), _optimized=True
    )
    f_inline = FSM(
        {},
        (
            Conn(a, Signal('w', False, p6 * 2, reg=False)),
            Conn(Signal('w', False, p6 * 2, reg=False)[0:1], b[0:1]),
            Conn(a[1:2], b[1:2]),
        ),
        extra_signals=(a2,),
        _optimized=True,
    )
    assert f_shared == f_inline and hash(f_shared) == hash(f_inline)
    a_pat = Signal('a', True, p6 * 2, reg=False)
    with pytest.raises(AssertionError, match='exact_match=True'):
        f_shared.replace(a_pat[1:2], a2[0:1], exact_match=False)
    for got, exp in (
        (
            f_shared.replace(a_pat[1:2], a2[0:1]),
            {('w0', (0, 2)): ('a', (0, 2)), ('b', (0, 1)): ('w0', (0, 1)), ('b', (1, 2)): ('a2', (0, 1))},
        ),
        (
            f_shared.replace(a_pat, a2, exact_match=True),
            {('w0', (0, 2)): ('a2', (0, 2)), ('b', (0, 1)): ('w0', (0, 1)), ('b', (1, 2)): ('a', (1, 2))},
        ),
        (
            f_shared.replace(a_pat, a2),
            {('w0', (0, 2)): ('a2', (0, 2)), ('b', (0, 1)): ('w0', (0, 1)), ('b', (1, 2)): ('a2', (1, 2))},
        ),
    ):
        assert {(c.dst.name, c.dst.view): (c.src.name, c.src.view) for c in got.conns} == exp
    sub_leaf = FSM(
        {},
        (Conn(Signal('si', True, p6 * 2, reg=False, mode='r'), Signal('so', True, p6 * 2, reg=False, mode='w')),),
        _optimized=True,
    )
    f_sub = FSM(
        {}, (), extra_signals=(a, a2, b), _optimized=True, submodules={'s': sub_leaf}, sub_insts=(('s', {'si': 'a2', 'so': 'b'}),)
    )
    assert set(f_sub.replace('a2', 'a').sub_insts[0][1].values()) == {'a', 'b'}

    stim = {'x': np.array([[0.0], [3.0], [11.0], [42.0]])}
    ref, got = raw.run(stim, scheduled=False), opt.run(stim, scheduled=False)
    for k in ref:
        np.testing.assert_array_equal(got[k], ref[k])


def test_canonicalize_fsm_invariance():
    from alkaid.stateful import canonicalize_fsm

    p8, p9 = ((1, 8, 0),), ((1, 9, 0),)
    add = _trace_comb([1, 1], [8, 8], [0, 0], lambda v: quantize(v[0] + v[1], 1, 9, 0))
    aff = _trace_comb([1], [9], [0], lambda v: quantize(2 * v[0] - 1, 1, 9, 0))

    def _pipe(d: str, q: str, r: str, *, flip: bool = False, **kw) -> FSM:
        reg = Signal(r, False, p9, reg=True, rst_to=(0,))
        cs = (Conn(Signal(d, True, p9, reg=False, mode='r'), reg), Conn(reg, Signal(q, True, p9, reg=False, mode='w')))
        return FSM({}, cs[::-1] if flip else cs, **kw)

    def _build(*, flip: bool = False, raw: bool = False) -> FSM:
        c_add, c_aff, wm, acc, wa, wb, sa, sb, ya, yb = (
            ('z_sum', 'a_lin', 'tmp', 'st', 't_wa', 't_wb', 't_sa', 't_sb', 't_ya', 't_yb')
            if flip
            else ('c_add', 'c_aff', 'w0', 'r0', 'wa', 'wb', 'sa', 'sb', 'ya', 'yb')
        )
        ai, ao = _comb_io_signals(c_add, add)
        fi, fo = _comb_io_signals(c_aff, aff)
        conns = [
            Conn(Signal('x0', True, p8, reg=False, mode='r'), ai[0:1]),
            Conn(Signal('x1', True, p8, reg=False, mode='r'), ai[1:2]),
            Conn(ao, w := Signal(wm, False, p9, reg=False)),
            Conn(w, fi),
            Conn(w, Signal(wa, False, p9, reg=False)),
            Conn(fo, r := Signal(acc, False, p9, reg=True, rst_to=(0,))),
            Conn(r, Signal(wb, False, p9, reg=False)),
            Conn(Signal(ya, False, p9, reg=False), Signal('y0', True, p9, reg=False, mode='w')),
            Conn(Signal(yb, False, p9, reg=False), Signal('y1', True, p9, reg=False, mode='w')),
        ]
        larp_cs = (
            Conn(Signal('b_in', True, p9, reg=False, mode='r'), Signal('qb', True, p9, reg=False, mode='w')),
            Conn(Signal('a_in', True, p9, reg=False, mode='r'), Signal('qa', True, p9, reg=False, mode='w')),
        )
        ip = FSM({}, larp_cs[::-1] if flip else larp_cs, name='ext_ip', larp=True)
        subs = {'k0': _pipe('d', 'q', 'ra', name='stage_a'), 'k1': _pipe('in', 'out', 'rb', flip=True, meta='stage_b'), 'ip': ip}
        insts = (('k0', {'d': wa, 'q': sa}), ('k1', {'in': wb, 'out': sb}), ('ip', {'a_in': sa, 'b_in': sb, 'qa': ya, 'qb': yb}))
        if flip:
            conns, subs, insts = [conns[i] for i in (8, 7, 5, 6, 4, 3, 2, 1, 0)], dict(reversed(subs.items())), insts[::-1]
        logic = {c_aff: aff, c_add: add} if flip else {c_add: add, c_aff: aff}
        return FSM(logic, tuple(conns), _optimized=raw, name='top', submodules=subs, sub_insts=insts)

    fsm_a, fsm_b, raw_a = _build(), _build(flip=True), _build(raw=True)
    assert fsm_a == fsm_b and hash(fsm_a) == hash(fsm_b) and fsm_a.to_dict() == fsm_b.to_dict()
    assert canonicalize_fsm(fsm_a) is fsm_a and fsm_a.submodules['m0'].meta == 'stage_a; stage_b'
    assert [s.name for m in fsm_a.submodules.values() if m.larp for s in (*m.inp_signals, *m.out_signals)] == [
        'a_in',
        'b_in',
        'qa',
        'qb',
    ]
    with pytest.raises(AssertionError, match='LARP placeholder FSM cannot contain submodules'):
        FSM({}, (), name='bad_larp', larp=True, submodules={'k0': _pipe('d', 'q', 'ra')})

    stim = {'x0': np.array([[3.0], [-4.0], [7.0]]), 'x1': np.array([[1.0], [5.0], [-2.0]])}
    ref = raw_a.run(stim, scheduled=False)
    for got in (fsm_a.run(stim, scheduled=False), fsm_b.run(stim, scheduled=False)):
        for k, v in ref.items():
            np.testing.assert_array_equal(got[k], v)


def test_fsm_comb_submodule_cse(tmp_path):
    from copy import copy

    from alkaid import load_design
    from alkaid.stateful.passes import common_subexpression_elimination

    p8, p10 = ((1, 8, 0),), ((1, 10, 0),)
    aff = _trace_comb([1], [8], [0], lambda v: quantize(v[0] * 3 + 1, 1, 10, 0))

    def _pipe(d: str, q: str, r: str, name: str) -> FSM:
        reg = Signal(r, False, p10, reg=True, rst_to=(0,))
        return FSM(
            {},
            (Conn(Signal(d, True, p10, reg=False, mode='r'), reg), Conn(reg, Signal(q, True, p10, reg=False, mode='w'))),
            name=name,
        )

    ni, no = _comb_io_signals('cn', copy(aff))
    nested = FSM(
        {'cn': copy(aff)},
        (
            Conn(Signal('bx', True, p8, reg=False, mode='r'), ni),
            Conn(no, Signal('bw', False, p10, reg=False)),
            Conn(Signal('bq', False, p10, reg=False), Signal('by', True, p10, reg=False, mode='w')),
        ),
        submodules={'p': _pipe('nd', 'nq', 'nr', 'pipe_a')},
        sub_insts=(('p', {'nd': 'bw', 'nq': 'bq'}),),
    )
    ai, ao = _comb_io_signals('ca', aff)
    bi, bo = _comb_io_signals('cb', aff)
    top = FSM(
        {'ca': copy(aff), 'cb': copy(aff)},
        (
            Conn(x0 := Signal('x0', True, p8, reg=False, mode='r'), ai),
            Conn(x0, bi),
            Conn(ao, Signal('w0', False, p10, reg=False)),
            Conn(bo, Signal('yc', True, p10, reg=False, mode='w')),
            Conn(Signal('x1', True, p8, reg=False, mode='r'), Signal('bx', False, p8, reg=False)),
            Conn(Signal('q0', False, p10, reg=False), Signal('y0', True, p10, reg=False, mode='w')),
            Conn(Signal('q1', False, p10, reg=False), Signal('y0_dup', True, p10, reg=False, mode='w')),
            Conn(Signal('by', False, p10, reg=False), Signal('y1', True, p10, reg=False, mode='w')),
        ),
        submodules={'s0': _pipe('d', 'q', 'ra', 'pipe_b'), 's1': _pipe('u', 'v', 'rb', 'pipe_b'), 'n': nested},
        sub_insts=(('s0', {'d': 'w0', 'q': 'q0'}), ('s1', {'u': 'w0', 'v': 'q1'}), ('n', {'bx': 'bx', 'by': 'by'})),
    )
    assert list(top.logic) == ['c0'] and len(top.sub_insts) == 2 and common_subexpression_elimination(top) is top
    assert list(top.to_dict()['fsm']['combs']) == ['c0'] and len(top.to_dict()['fsm']['fsms']) == 3

    top.save(tmp_path / 'shared.json.gz')
    reloaded = load_design(tmp_path / 'shared.json.gz')
    assert isinstance(reloaded, FSM) and reloaded == top
    for root in (top, reloaded):
        sub_n = next(s for s in root.submodules.values() if s.submodules)
        sub_p = next(s for s in root.submodules.values() if not s.submodules)
        assert root.logic['c0'] is sub_n.logic['c0'] and sub_p is sub_n.submodules['m0'] and sub_p.meta == 'pipe_a; pipe_b'

    got = top.run({'x0': np.array([[2.0], [-5.0], [7.0]]), 'x1': np.array([[1.0], [4.0], [-3.0]])}, scheduled=False)
    np.testing.assert_array_equal(got['y0'].ravel(), [0.0, 7.0, -14.0])
    np.testing.assert_array_equal(got['y0_dup'], got['y0'])
    np.testing.assert_array_equal(got['y1'].ravel(), [0.0, 4.0, 13.0])


def test_narrow_internal_signals(tmp_path, rtl_flavor):
    from alkaid.stateful.passes import general_optimization, narrow_internal_signals
    from alkaid.types import Precision

    s0, s1 = ModuloSchedule((0,), 1), ModuloSchedule((1,), 1)
    comb = _trace_comb(
        [1, 0],
        [4, 4],
        [1, 0],
        lambda v: FVArray(np.array([quantize(v[0] + 0.5, 0, 4, 1), quantize(v[1] * 3.0, 0, 8, 0)])),
    )
    sub = FSM(
        {}, (Conn(Signal('d', True, ((0, 8, 0),), reg=False, mode='r'), Signal('q', True, ((0, 8, 0),), reg=False, mode='w')),)
    )
    x_precs = ((0, 6, 2), (0, 6, 2), (1, 5, 3), (1, 1, 0), (0, 2, 0), (1, 3, -2), (1, 7, 0))
    y_precs = ((0, 4, 1), (0, 6, -4), (1, -3, 4), (0, 8, 0), (0, 8, 0), (0, 8, 0), (0, 8, 0))

    def _build(*, alt: bool = False, raw: bool = False) -> FSM:
        wp = (0, 12, 4) if alt else (1, 11, 5)
        rp = (1, 9, 4) if alt else (0, 10, 4)
        ep = ((0, 9, 0), (1, 8, 0)) if alt else ((1, 7, 0), (0, 8, 0))
        sp = (1, 15, 0) if alt else (0, 16, 0)
        ip = (0, 10, 0) if alt else (0, 8, 0)
        cin, cout = _comb_io_signals('c', comb)
        x = Signal('x', True, x_precs, reg=False, schedule=s0, mode='r')
        rst = Signal('rst', True, ((0, -1, 2),), reg=False, schedule=s0, mode='r')
        y = Signal('y', True, y_precs, reg=False, schedule=s0, mode='w')
        yr = Signal('yr', True, ((0, 4, 1), (0, 6, -4)), reg=False, schedule=s1, mode='w')
        rk = Signal('rk', False, (ip,), reg=False)
        ri = Signal('ri', False, (ip,) * 2, reg=False)
        ri_dyn = Signal('ri', False, (ip,) * 2, reg=False, view=(0, 1), _dynamic_bias=(rk, 1))
        rw = Signal('rw', False, ((0, -1, 2),) * 2, reg=False)
        rw_dyn = Signal('rw', False, ((0, -1, 2),) * 2, reg=False, view=(0, 1), _dynamic_bias=(ri_dyn, 1))
        w = Signal('w', False, (wp,) * 6, reg=False)
        r = Signal('r', False, (rp, rp), reg=True, rst_if=rw_dyn, rst_to=(5.75, 0.0))
        wc = Signal('wc', False, ((0, 4, 0), (1, 3, 0)), reg=False)
        we = Signal('we', False, ep, reg=False)
        ws, qs = Signal('ws', False, (sp,), reg=False), Signal('qs', False, ((0, 8, 0),), reg=False)
        conns = (
            Conn(rst, rw[0:1]),
            Conn(x[4:5], rw[1:2]),
            Conn(x[4:5], ri[0:1]),
            Conn(x[1:2], ri[1:2]),
            Conn(x[4:5], rk),
            Conn(x[0:6], w),
            Conn(w[0:1], y[0:1]),
            Conn(w[2:4], r),
            Conn(r[0:1], cin[0:1]),
            Conn(cout[0:1], yr[0:1]),
            Conn(r[1:2], yr[1:2]),
            Conn(w[4:5], y[1:2]),
            Conn(w[5:6], y[2:3]),
            Conn(x[6:7], wc[0:1]),
            Conn(x[6:7], wc[1:2]),
            Conn(wc, we),
            Conn(we[0:1], cin[1:2]),
            Conn(we, y[3:5]),
            Conn(cout[1:2], y[6:7]),
            Conn(x[6:7], ws),
            Conn(qs, y[5:6]),
        )
        return FSM(
            {'c': comb},
            conns,
            _optimized=raw,
            name='narrow_top',
            submodules={'s': sub},
            sub_insts=(('s', {'d': 'ws', 'q': 'qs'}),),
        )

    opt, opt_alt, raw = _build(), _build(alt=True), _build(raw=True)
    assert opt == opt_alt and narrow_internal_signals(opt) is opt and general_optimization(opt) is opt
    assert opt.reg_bits == 7
    assert {s.name: s.precisions for s in opt.internal_signals if not s.name.startswith('INTERNAL_')} == {
        'w0': (Precision(False, -1, 2), Precision(False, -1, 2)),
        'w1': (Precision(False, 1, 0),),
        'w2': (Precision(False, 1, 0),),
        'w3': (Precision(False, 1, 0), Precision(False, 1, 0)),
        'w4': (Precision(False, 4, 0), Precision(True, 3, 0)),
        'w5': (
            Precision(False, 4, 1),
            Precision(False, 0, 0),
            Precision(True, 4, 1),
            Precision(True, 4, -4),
            Precision(False, 0, 0),
            Precision(False, 0, 0),
        ),
        'w6': (Precision(False, 8, 0),),
        'w7': (Precision(False, 8, 0),),
        'w8': (Precision(True, 3, 0), Precision(True, 3, 0)),
        'r0': (Precision(False, 1, 0),),
        'r1': (Precision(True, 4, 1), Precision(True, 4, -4)),
    }

    rng = np.random.default_rng(7)
    x_data = np.column_stack(
        [
            rng.integers(0, 256, size=12) / 4.0,
            rng.integers(0, 2, size=12),
            rng.integers(-256, 256, size=12) / 8.0,
            rng.integers(-2, 2, size=12),
            rng.integers(0, 2, size=12),
            rng.integers(-2, 2, size=12) * 4.0,
            rng.integers(-128, 128, size=12),
        ]
    )
    x_data[2, 4], x_data[2, 1] = 1.0, 0.0
    x_data[3, 4], x_data[3, 1] = 1.0, 0.0
    rst_data = np.array([0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0])[:, None]
    stim = {'x': x_data, 'rst': rst_data}
    raw_out, opt_out = _fsmemu_run(raw, stim, 12), _fsmemu_run(opt, stim, 12)
    ref_rtl, got_rtl = _run_both(opt, stim, 'narrow_top', tmp_path / rtl_flavor, rtl_flavor)
    for k in raw_out:
        np.testing.assert_array_equal(opt_out[k], raw_out[k])
        np.testing.assert_array_equal(got_rtl[k], ref_rtl[k])


def _array_fsm(requested, depth, dynamic=True):
    byte = ((0, 8, 0),)
    addr = Signal('addr', True, ((0, 2, 0),), reg=False, mode='r')
    mem = Signal(
        'mem',
        False,
        byte * depth,
        reg=True,
        rst_to=(0,) * depth,
        attrs={'alkaid::unpacked_array': requested},
        view=(0, 1),
        _dynamic_bias=(addr, 1) if dynamic else None,
    )
    dout = Signal('dout', True, byte, reg=False, mode='w')
    return FSM({}, (Conn(mem, dout),), _optimized=True)


@pytest.mark.parametrize('flavor', ('verilog', 'vhdl'))
@pytest.mark.parametrize('dynamic, error', [(True, 'out of bounds'), (False, 'dynamic access')])
def test_invalid_unpacked_array_request(tmp_path, flavor, dynamic, error):
    fsm = _array_fsm(True, 3, dynamic)
    with pytest.raises(AssertionError, match=f"Unpacked array 'mem'.*{error}"):
        RTLModel(fsm, tmp_path, prj_name='invalid_array', flavor=flavor).write()


@pytest.mark.parametrize('flavor', ('verilog', 'vhdl'))
@pytest.mark.parametrize('requested, depth, unpacked', [(None, 4, True), (None, 3, False), (False, 4, False), (True, 4, True)])
def test_array_inference(tmp_path, flavor, requested, depth, unpacked):
    fsm = _array_fsm(requested, depth)
    RTLModel(fsm, tmp_path, prj_name='inferred', flavor=flavor).write()
    ext = 'v' if flavor == 'verilog' else 'vhd'
    src = (tmp_path / f'src/inferred.{ext}').read_text()
    assert (('mem [0:' if flavor == 'verilog' else 'signal mem: array_') in src) == unpacked


def test_nonuniform_unpacked_array_init(tmp_path, rtl_flavor):
    word = ((1, 5, 2), (0, 5, 0))
    # 65,536-bit literal boundary splits a word
    addresses = np.arange(8192)
    values = np.column_stack(((addresses % 256 - 128) / 4, addresses // 256))
    addr = Signal('addr', True, ((0, 13, 0),), reg=False, mode='r')
    mem = Signal(
        'mem',
        False,
        word * len(addresses),
        reg=True,
        rst_to=tuple(map(float, values.ravel())),
        attrs={'alkaid::unpacked_array': True},
        view=(0, 2),
        _dynamic_bias=(addr, 2),
    )
    dout = Signal('dout', True, word, reg=False, mode='w')
    fsm = FSM({}, (Conn(mem, dout),), _optimized=True)
    ref, got = _run_both(fsm, {'addr': addresses}, 'nonuniform', tmp_path, rtl_flavor)
    np.testing.assert_array_equal(got['dout'], ref['dout'])
    np.testing.assert_array_equal(got['dout'], values)


def test_unpacked_array_views(tmp_path, rtl_flavor):
    word = ((1, 8, 0), (0, 5, 0))
    addr = Signal('addr', True, ((0, 2, 0),), reg=False, mode='r')
    bank = Signal('bank', True, ((0, 1, 0),), reg=False, mode='r')
    din = Signal('din', True, word, reg=False, mode='r')
    ram = Signal(
        'ram',
        False,
        word * 4,
        reg=True,
        rst_to=(-1, 3) * 4,
        view=(0, 2),
        _dynamic_bias=(addr, 2),
        attrs={'ram_style': 'block', 'alkaid::unpacked_array': True},
    )
    # Word 1 + 2 * bank
    odd = Signal(
        'ram',
        False,
        word * 4,
        reg=True,
        rst_to=ram.raw.rst_to,
        attrs=ram.attrs,
        view=(2, 4),
        _dynamic_bias=(bank, 4),
    )

    def output(name, src):
        return Conn(src, Signal(name, True, src.precisions, reg=False, mode='w'))

    conns = (
        Conn(din, ram, enable_if=bank),
        output('dout', ram),
        output('array_ram', ram[1:2]),  # VHDL type name collision
        output('dstat', ram.raw[4:6]),
        output('dodd', odd),
    )
    fsm = FSM({}, conns, _optimized=True)
    data = {
        'addr': [0, 2, 1, 0, 2, 1],
        'bank': [1, 1, 1, 0, 0, 0],
        'din': [[-17, 9], [42, 23], [-5, 11], [0, 0], [0, 0], [0, 0]],
    }
    ref, got = _run_both(fsm, data, 'unpacked_top', tmp_path, rtl_flavor)
    for name in ref:
        np.testing.assert_array_equal(got[name], ref[name])
    ext = 'v' if rtl_flavor == 'verilog' else 'vhd'
    src = (tmp_path / 'src' / f'unpacked_top.{ext}').read_text()
    assert 'alkaid::' not in src and 'ram_style' in src
    if rtl_flavor == 'verilog':
        assert 'for (init_idx = 0; init_idx < 4; init_idx = init_idx + 1) ram[init_idx]' in src
        assert 'ram[0] =' not in src
    else:
        assert ' := (others => "00011111111111")' in src
    assert ('ram [0:3]' if rtl_flavor == 'verilog' else 'signal ram: array_ram') in src


def _partition_fsm():
    bit, word = ((0, 1, 0),), ((1, 7, 0),)
    rst = Signal('rst', True, bit, reg=False, mode='r')
    en = Signal('en', True, bit, reg=False, mode='r')
    addr = Signal('addr', True, ((0, 2, 0),), reg=False, mode='r')
    din = Signal('din', True, word * 3, reg=False, mode='r')
    ctrl = Signal('ctrl', False, (*bit, *bit, (0, 0, 0), *bit), rst_to=(0, 1, 0, 0))
    data = Signal('data', False, word * 4, rst_if=ctrl[1], rst_to=(3, -5, 7, 11), attrs={'mark_debug': 'true'})
    indexed = data[0]
    indexed._dynamic_bias = (addr, 1)
    conns = (
        Conn(en, ctrl[0]),
        Conn(rst, ctrl[1]),
        Conn(en, ctrl[2]),
        Conn(en, ctrl[3]),
        Conn(din[0], data[0], enable_if=ctrl[0]),
        Conn(din[1:3], data[1:3], enable_if=ctrl[3], alt_src=data[0:2]),
        Conn(indexed, Signal('value', True, word, reg=False, mode='w')),
        Conn(data, Signal('all_data', True, word * 4, reg=False, mode='w')),
    )
    return FSM({}, conns, _optimized=True)


def test_signal_partition(tmp_path, rtl_flavor):
    original = _partition_fsm()
    split = original._partition('data', [True, False, False, True], names=('outer', 'inner'))
    split = split._partition('ctrl', [True, True, True, False], names=('controls', 'enable_q'))
    rng = np.random.default_rng(77)
    data = {
        'din': rng.integers(-64, 64, (20, 3)),
        'en': rng.integers(0, 2, 20),
        'rst': np.arange(20) == 7,
        'addr': np.arange(20) % 4,
    }
    expected = _fsmemu_run(original, data, 20)
    ref, got = _run_both(split, data, 'split_top', tmp_path, rtl_flavor)
    for name in expected:
        np.testing.assert_array_equal(ref[name], expected[name])
        np.testing.assert_array_equal(got[name], expected[name])
    assert 'reset_assert_cycles = 2;' in (tmp_path / 'sim/fsm_config.hh').read_text()

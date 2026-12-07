import shutil
import subprocess

import numpy as np
import pytest

from alkaid._binary import alir_interp_run_json_file
from alkaid.codegen import HLSModel, RTLModel
from alkaid.trace import FVArray, to_pipeline, trace
from alkaid.trace.ops import quantize, relu
from alkaid.trace.passes import dead_code_elimin, fuse_ternary_adders, optimize
from alkaid.types import CombLogic


class OperationTest:
    def test_eq(self, op_func, test_data: np.ndarray, comb: CombLogic, n_samples: int):
        traced_out = comb.predict(test_data, n_threads=1)
        comb2 = dead_code_elimin(fuse_ternary_adders(comb))
        traced_out2 = comb2.predict(test_data, n_threads=1)
        np.testing.assert_equal(traced_out, traced_out2)
        expected_out = quantize(op_func(quantize(test_data, *comb.inp_kifs)).reshape(n_samples, -1), 1, 12, 12)
        np.testing.assert_equal(traced_out, expected_out)

        symbolic_out = []
        for x in test_data[:100]:
            x = list(map(float, x))
            r = comb(x, quantize=True)
            symbolic_out.append(r)
        symbolic_out = np.array(symbolic_out, dtype=np.float64)
        np.testing.assert_equal(symbolic_out, traced_out[:100])

    @pytest.fixture()
    def _comb(self, op_func, inp: FVArray):
        out = quantize(op_func(inp), 1, 12, 12)
        comb = trace(inp, out, optimize=False)
        _ = comb.__repr__()
        return comb

    @pytest.fixture()
    def comb(self, _comb):
        try:
            return optimize(_comb)
        except AssertionError as e:
            _comb.save('/tmp/dump.json')
            raise e

    @pytest.fixture()
    def n_samples(self) -> int:
        return 10001

    @pytest.fixture()
    def inp(self) -> FVArray:
        b = np.random.randint(0, 9, size=8)
        i = np.random.randint(-8, 8, size=8)
        k = np.random.randint(0, 2, size=8)
        inp = FVArray.from_kif(k, i, b - i)
        return inp

    @pytest.fixture(autouse=True)
    def test_data(self, inp: FVArray, n_samples: int):
        shape = inp.shape
        data = np.random.randn(n_samples, *shape) * 32
        return data

    def test_retrace(self, comb: CombLogic, _comb: CombLogic):
        inp2 = FVArray.from_kif(*comb.inp_kifs).as_new()
        out2 = comb(inp2, debug=True, quantize=True)
        comb2 = trace(inp2, out2)
        if not comb == comb2:
            comb.save('/tmp/1.json')
            comb2.save('/tmp/2.json')
            _comb.save('/tmp/3.json')
        assert comb == comb2

    def test_serialization(self, comb: CombLogic, temp_directory: str, test_data: np.ndarray):
        comb.save(f'{temp_directory}/comb.json')
        comb.save(f'{temp_directory}/comb.json.gz')
        comb2 = CombLogic.load(f'{temp_directory}/comb.json')
        comb3 = CombLogic.load(f'{temp_directory}/comb.json.gz')
        assert comb == comb2 and comb == comb3

        pred = comb.predict(test_data[:1000])
        pred2 = alir_interp_run_json_file(f'{temp_directory}/comb.json', test_data[:1000])
        pred3 = alir_interp_run_json_file(f'{temp_directory}/comb.json.gz', test_data[:1000])

        np.testing.assert_equal(pred, pred2)
        np.testing.assert_equal(pred, pred3)

    @pytest.mark.parametrize('n_stages', [3])
    @pytest.mark.parametrize('reg_inp', [True, False])
    @pytest.mark.parametrize('reg_out', [True, False])
    def test_fsm_pred(self, comb: CombLogic, test_data: np.ndarray, n_stages: int, reg_inp: bool, reg_out: bool):

        fsm = to_pipeline(comb, n_stages=n_stages, reg_inp=reg_inp, reg_out=reg_out)
        fsm_pred = fsm.predict(test_data[:1000])['model_out']
        comb_pred = comb.predict(test_data[:1000])
        np.testing.assert_equal(fsm_pred, comb_pred)

    def test_comb_only_fsm_pred(self, comb: CombLogic, test_data: np.ndarray):
        fsm = to_pipeline(comb, n_stages=1, reg_inp=False, reg_out=False)

        fsm_pred = fsm.predict(test_data[:1000])['model_out']
        comb_pred = comb.predict(test_data[:1000])
        np.testing.assert_equal(fsm_pred, comb_pred)

    @pytest.mark.parametrize('n_stages', [3])
    def test_fsm_serialization(self, comb: CombLogic, temp_directory: str, n_stages: int):
        fsm = to_pipeline(comb, n_stages=n_stages)
        fsm.save(f'{temp_directory}/fsm.json.gz')
        fsm.save(f'{temp_directory}/fsm.json')
        fsm2 = type(fsm).load(f'{temp_directory}/fsm.json.gz')
        fsm3 = type(fsm).load(f'{temp_directory}/fsm.json')
        assert fsm == fsm2 == fsm3


class OperationTestSynth(OperationTest):
    @pytest.mark.slow
    @pytest.mark.parametrize('flavor', ('verilog', 'vhdl'))
    @pytest.mark.parametrize('latency_cutoff', (-1, 0.5, 1))
    def test_rtl_gen(self, comb: CombLogic, flavor: str, latency_cutoff, temp_directory: str, test_data: np.ndarray):
        rtl_model = RTLModel(comb, temp_directory, flavor=flavor, latency_cutoff=latency_cutoff)
        xls_opt = latency_cutoff == 1 and flavor == 'verilog'
        _env = {'VERILATOR_FLAGS': ''} if xls_opt else None
        if np.sum(comb.inp_kifs) == 0 or np.sum(comb.out_kifs) == 0:
            return  # By chance, the comb logic is trivial/invalid.
        before = rtl_model.__repr__()
        if flavor == 'verilog' and shutil.which('verilator') is None:
            rtl_model.write(xls_opt=xls_opt)
            subprocess.run(['rm', '-rf', temp_directory])
            pytest.skip('verilator not found')
        if flavor == 'vhdl' and shutil.which('ghdl') is None:
            rtl_model.write(xls_opt=xls_opt)
            subprocess.run(['rm', '-rf', temp_directory])
            pytest.skip('ghdl not found')
        rtl_model.compile(nproc=1, xls_opt=xls_opt, _env=_env)
        after = rtl_model.__repr__()
        assert before != after

        rtl_pred = rtl_model.predict(test_data, n_threads=1)
        comb_pred = comb.predict(test_data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        subprocess.run(['rm', '-rf', temp_directory])

    @pytest.mark.slow
    @pytest.mark.parametrize('flavor', ('vitis',))
    def test_hls_gen(self, comb: CombLogic, flavor: str, temp_directory: str, test_data: np.ndarray):
        hls_model = HLSModel(comb, temp_directory, flavor=flavor)
        # if flavor != 'vitis':
        #     hls_model.write()
        #     subprocess.run(['rm', '-rf', temp_directory])
        #     pytest.skip('hlslib and oneapi functional simulation not implemented yet')

        before = hls_model.__repr__()
        hls_model.compile()
        after = hls_model.__repr__()
        assert before != after

        hls_pred = hls_model.predict(test_data, n_threads=1)
        comb_pred = comb.predict(test_data, n_threads=1)
        np.testing.assert_equal(hls_pred, comb_pred)
        subprocess.run(['rm', '-rf', temp_directory])

    def test_xls_gen(self, comb: CombLogic, temp_directory: str, test_data: np.ndarray):
        from alkaid.codegen.xls import XLSModel

        if np.sum(comb.out_kifs) == 0 or np.sum(comb.inp_kifs) == 0:
            return  # By chance, the comb logic is trivial/invalid.
        comb = dead_code_elimin(fuse_ternary_adders(comb))
        xls_model = XLSModel(comb)
        before = xls_model.__repr__()
        xls_model.jit()
        after = xls_model.__repr__()
        assert before != after
        comb_pred = comb.predict(test_data, n_threads=1)
        xls_pred = xls_model.predict(test_data, n_threads=1)
        np.testing.assert_equal(xls_pred, comb_pred)
        verilog = xls_model.compile(f'{temp_directory}/model.v')
        assert verilog is not None
        subprocess.run(['rm', '-rf', temp_directory])

    @pytest.mark.slow
    @pytest.mark.parametrize('latency_cutoff', (-1, 1))
    def test_xls_verilog_gen(self, comb: CombLogic, latency_cutoff, temp_directory: str, test_data: np.ndarray):
        rtl_model = RTLModel(comb, temp_directory, flavor='verilog', latency_cutoff=latency_cutoff)

        if np.sum(comb.inp_kifs) == 0 or np.sum(comb.out_kifs) == 0:
            return  # By chance, the comb logic is trivial/invalid.

        if shutil.which('verilator') is None:
            rtl_model.write(xls_opt=True)
            subprocess.run(['rm', '-rf', temp_directory])
            pytest.skip('verilator not found')

        rtl_model.compile(nproc=1)

        rtl_pred = rtl_model.predict(test_data, n_threads=1)
        comb_pred = comb.predict(test_data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        subprocess.run(['rm', '-rf', temp_directory])


class TestQuantize(OperationTestSynth):
    @pytest.fixture(params=[(1, 3, 3), (0, 4, -2), (1, 0, 0)])
    def op_func(self, overflow_mode: str, round_mode: str, request):
        kif: tuple[int, int, int] = request.param
        return lambda x: quantize(x, *kif, overflow_mode=overflow_mode, round_mode=round_mode)

    @pytest.fixture(params=['WRAP', 'SAT', 'SAT_SYM'])
    def overflow_mode(self, request) -> str:
        return request.param

    @pytest.fixture(params=['TRN', 'RND', 'RND_CONV'])
    def round_mode(self, request) -> str:
        return request.param


class TestShiftAdd(OperationTestSynth):
    @pytest.fixture()
    def op_func(self, s: tuple[float, float]):
        return lambda x: x[..., :4] * s[0] + x[..., 4:] * s[1]

    @pytest.fixture(params=[(0.5, 0.5), (1.0, -2.0), (-3.5, 0.125), (-2.0, -2.0)])
    def s(self, request) -> tuple[float, float]:
        return request.param


class TestLookup(OperationTestSynth):
    @pytest.fixture()
    def op_func(self, fn):
        return lambda x: quantize(fn(x), 1, 3, 3, 'SAT', 'RND_CONV')

    @pytest.fixture(params=['sin', 'tanh', 'sin-and-tanh'])
    def fn(self, request):
        if request.param == 'sin':
            return np.sin
        elif request.param == 'tanh':
            return np.tanh
        elif request.param == 'sin-and-tanh':
            return lambda x: np.tanh(np.sin(x))
        else:
            raise ValueError()


class TestReLU(OperationTestSynth):
    @pytest.fixture()
    def op_func(self):
        return lambda x: relu(x * 2 * (np.arange(8) % 2) - 1 + np.arange(-8, 8, 2))


class TestBranching(OperationTestSynth):
    @pytest.fixture(params=['abs', 'max', 'min', 'mux', 'cmp', 'mux2'])
    def op_func(self, request):
        if request.param == 'abs':
            return np.abs
        if request.param == 'max':
            return lambda x: np.max(x, axis=-1)
        if request.param == 'min':
            return lambda x: np.min(x, axis=-1)
        elif request.param == 'mux':
            return lambda x: np.where(x[..., :1] < x[..., 1:], x[..., :7], x[..., 1:])
        elif request.param == 'cmp':
            return lambda x: x[..., :4] >= x[..., 4:]
        elif request.param == 'mux2':
            return lambda x: np.where(x[..., :4] <= x[..., 4:], x[..., 4:] * -2, x[..., :4] * 7)
        else:
            raise ValueError()


class TestMul(OperationTestSynth):
    @pytest.fixture()
    def op_func(self):
        return lambda x: x[..., 0:4] * x[..., 4:8]


class TestBinaryBitOps(OperationTestSynth):
    @pytest.fixture(params=['and', 'or', 'xor'])
    def op_func(self, request):
        w0 = np.arange(8) - 4
        w1 = ((np.arange(8) % 2) * 2 - 1) * np.arange(1, 9)
        sf = 2**16

        def func(x):
            x0, x1 = x * w0, x[..., ::-1] * w1
            if not isinstance(x, FVArray):
                x0, x1 = (x0 * sf).astype(np.int64), (x1 * sf).astype(np.int64)
            if request.param == 'and':
                x = x0 & x1
            elif request.param == 'or':
                x = x0 | x1
            elif request.param == 'xor':
                x = x0 ^ x1
            else:
                raise ValueError()

            if not isinstance(x, FVArray):
                x = x / sf

            return x + 3.75

        return func


class TestBitReduction(OperationTestSynth):
    @pytest.fixture(params=[0, 1])
    def signed(self, request) -> bool:
        return bool(request.param)

    @pytest.fixture()
    def inp(self, signed) -> FVArray:
        k = np.ones(8, dtype=np.int64) * signed
        i = np.full(8, 4, dtype=np.int64)
        f = np.zeros(8, dtype=np.int64)
        inp = FVArray.from_kif(k, i, f)
        return inp

    @pytest.fixture(params=['all', 'any'])
    def op_func(self, request, signed):
        def func(x):
            if request.param == 'any':
                return x != 0
            else:
                if not isinstance(x, FVArray):
                    return x == -1 if signed else x == 15
                else:
                    return x.to_bool('all')

        return func


class TestBitNot(OperationTestSynth):
    @pytest.fixture(params=[0, 1])
    def signed(self, request) -> bool:
        return bool(request.param)

    @pytest.fixture()
    def inp(self, signed) -> FVArray:
        k = np.ones(8, dtype=np.int64) * signed
        i = np.full(8, 8 - signed, dtype=np.int64)
        f = np.zeros(8, dtype=np.int64)
        inp = FVArray.from_kif(k, i, f)
        return inp

    @pytest.fixture(params=['not', 'not_not_neg', 'not_neg_not'])
    def op_func(self, request, signed):
        def func(x):
            is_fva = isinstance(x, FVArray)
            if not is_fva:
                x = x.astype(np.int8 if signed else np.uint8)
            match request.param:
                case 'not':
                    x = ~x
                case 'not_not_neg':
                    x = ~(~(-(x if is_fva else x.astype(np.int16))))
                case 'not_neg_not':
                    x = ~(-(~x if is_fva else (~x).astype(np.int16)))
                case _:
                    raise ValueError(f'Unknown unary bit op {request.param}')

            return x + 3.75

        return func


class TestIdendity(OperationTestSynth):
    @pytest.fixture()
    def op_func(self):
        return lambda x: x

    @pytest.fixture()
    def inp(self) -> FVArray:
        b = np.zeros(8, dtype=np.int64)
        i = np.array([64, 63, 62, 61, 60, 59, 58, 57], dtype=np.int64)
        k = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
        inp = FVArray.from_kif(k, i, b - i)
        return inp

    @pytest.fixture(autouse=True)
    def test_data(self, inp: FVArray, n_samples: int):
        shape = inp.shape
        data = (np.random.rand(n_samples, *shape) - 0.5) * 2**65
        return data

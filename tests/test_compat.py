from pathlib import Path

import numpy as np
import pytest

from alkaid import load_design
from alkaid.stateful import FSM
from alkaid.trace import FVArray, trace
from alkaid.trace.ops import quantize
from alkaid.types import CombLogic


def v2_v3_operation(x):  # x[16,4]
    x = quantize(x, 1, 8, 4)
    a = np.maximum(x, 0)
    b = x[:, 1::2].T
    c = np.round(np.sin(b) * np.pi)
    d = np.repeat(c, 2, axis=0) * 3 + 4
    e = np.max(np.stack([d, -d * 2], axis=0), axis=0)
    f = c @ e.T
    g = np.einsum('ij,kj->ik', c, d)
    h = np.sum(g, axis=0)
    idx = np.argsort(h)[:2]
    j = h[idx].ravel()
    return j[None] + f[..., None] + a[-2::-4, :2] + ((a[0, -2:] > 0) & (a[-1, :2] > 0))


def test_compat_v2():
    inp = FVArray.new((16, 4))
    out = v2_v3_operation(inp)
    comb = trace(inp, out)
    comb_load = CombLogic.load(Path(__file__).parent / '_legacy_models/v2.json.gz')
    rng = np.random.default_rng(0)
    data = rng.normal(size=(32, 16, 4)).astype(np.float32)
    np.testing.assert_equal(comb.predict(data, n_threads=1), comb_load.predict(data, n_threads=1))


def test_compat_v3():
    inp = FVArray.new((16, 4))
    out = v2_v3_operation(inp)
    comb = trace(inp, out)
    comb_load = CombLogic.load(Path(__file__).parent / '_legacy_models/v3.json.gz')
    rng = np.random.default_rng(0)
    data = rng.normal(size=(32, 16, 4)).astype(np.float32)
    np.testing.assert_equal(comb.predict(data, n_threads=1), comb_load.predict(data, n_threads=1))


def test_compat_fsm_v4():
    fsm = load_design(Path(__file__).parent / '_legacy_models/fsm_v4.json.gz')
    assert isinstance(fsm, FSM)
    out = fsm.predict({'x': np.array([[3.0], [-2.0], [7.0]]), 'idx': np.array([[0.0], [1.0], [0.0]])})
    np.testing.assert_array_equal(out['y'].ravel(), [4.0, 4.0, 8.0])

    with pytest.raises(ValueError, match='Cannot handle FSM spec version 99'):
        FSM.from_dict({'meta': 'ALIRFSM', 'spec_version': 99, 'fsm': {}})
    with pytest.raises(ValueError, match='Unknown FSM type'):
        FSM.upgrade_dict({'meta': 'ALIRModel', 'spec_version': 4, 'fsm': {}})

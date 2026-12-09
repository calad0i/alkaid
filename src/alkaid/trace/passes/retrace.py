import numpy as np

from ...types import CombLogic


def _retrace(comb: CombLogic) -> CombLogic:
    from ..fixed_variable import HWConfig
    from ..fixed_variable_array import FVArray
    from ..tracer import trace

    inp = FVArray.from_lhs(
        *np.array(comb.inp_qint).T, hwconf=HWConfig(comb.adder_size, comb.carry_size, -1), latency=comb.inp_latency
    ).as_new()
    out = comb(inp, quantize=False)
    return trace(inp, out, optimize=False)

from typing import TypeVar, overload

from ...types import QInterval
from ..fixed_variable import FVariable, _binary_bit_op, _unary_bit_op

T = TypeVar('T', FVariable, float)


@overload
def binary_bit_op(a: FVariable, b: FVariable, op: int, *args, **kwargs) -> FVariable: ...


@overload
def binary_bit_op(a: float, b: float, op: int, qint0: QInterval, qint1: QInterval) -> float: ...


def binary_bit_op(a: T, b: T, op: int, qint0: QInterval | None = None, qint1: QInterval | None = None) -> T:
    _fn = {0: lambda x, y: x & y, 1: lambda x, y: x | y, 2: lambda x, y: x ^ y}[op]
    if isinstance(a, FVariable) or isinstance(b, FVariable):
        return _fn(a, b)
    assert isinstance(a, float) and isinstance(b, float), f'{type(a)} {type(b)}'
    assert qint0 is not None and qint1 is not None
    return _binary_bit_op(a, b, op, qint0, qint1)


def unary_bit_op(a: T, op: int, qint_from: QInterval, qint_to: QInterval) -> T:
    if isinstance(a, FVariable):
        k, i, _ = qint_from.kif
        ones = (0.0 if k else 2.0**i) - qint_from.step
        match op:
            case 0:
                return (~a if a.kif == qint_from.kif else ones - a) * (qint_to.step / qint_from.step)
            case 1:
                return a.unary_bit_op('any')
            case 2:
                if a.low <= ones <= a.high and a.step == qint_from.step:
                    return a.unary_bit_op('all')
                return a.from_const(0, hwconf=a.hwconf)
    assert isinstance(a, float)
    assert qint_to is not None and qint_from is not None
    return _unary_bit_op(a, op, qint_from, qint_to)

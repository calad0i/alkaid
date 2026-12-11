from typing import TYPE_CHECKING, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from quantizers import fixed_quantize

from ..fixed_variable_array import FVariable

if TYPE_CHECKING:
    from ..fixed_variable_array import FVArray

T = TypeVar('T', 'FVArray', NDArray[np.floating], list[FVariable])


def relu(x: T, i: ArrayLike | None = None, f: ArrayLike | None = None, round_mode: str = 'TRN') -> T:
    from ..fixed_variable_array import FVArray

    if isinstance(x, FVArray):
        return x.relu(i=i, f=f, round_mode=round_mode)
    elif isinstance(x, list):
        return [xx.relu(i=ii, f=ff, round_mode=round_mode) for xx, ii, ff in zip(x, i, f)]  # type: ignore
    else:
        round_mode = round_mode.upper()
        assert round_mode in ('TRN', 'RND')
        x = np.maximum(x, 0)
        if f is not None:
            f = np.asarray(f)
            if round_mode == 'RND':
                x += 2.0 ** (-f - 1)
            sf = 2.0**f
            x = np.floor(x * sf) / sf
        if i is not None:
            x = x % 2.0 ** np.asarray(i)
        return x


def _quantize(
    x: NDArray[np.floating] | float | int,
    k: NDArray[np.integer] | np.integer | int,
    i: NDArray[np.integer] | np.integer | int,
    f: NDArray[np.integer] | np.integer | int,
    overflow_mode: str = 'WRAP',
    round_mode: str = 'TRN',
) -> NDArray[np.floating]:
    return fixed_quantize(x, k, i, f, round_mode=round_mode, overflow_mode=overflow_mode)


def quantize(
    x: T,
    k: NDArray[np.integer] | np.integer | int,
    i: NDArray[np.integer] | np.integer | int,
    f: NDArray[np.integer] | np.integer | int,
    overflow_mode: str = 'WRAP',
    round_mode: str = 'TRN',
) -> T:
    from ..fixed_variable_array import FVArray

    if isinstance(x, (FVArray, FVariable)):
        return x.quantize(k=k, i=i, f=f, overflow_mode=overflow_mode, round_mode=round_mode)
    elif isinstance(x, list):
        ret: list[FVariable] = []
        for idx in range(len(x)):
            ret.append(
                x[idx].quantize(
                    k=int(k[idx] if isinstance(k, (list, np.ndarray)) else k),
                    i=int(i[idx] if isinstance(i, (list, np.ndarray)) else i),
                    f=int(f[idx] if isinstance(f, (list, np.ndarray)) else f),
                    overflow_mode=overflow_mode,
                    round_mode=round_mode,
                )
            )
        return ret  # type: ignore
    else:
        return _quantize(x, k, i, f, overflow_mode, round_mode)

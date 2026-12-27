"""
Arrays of any shape
=======
"""
# tests/arrays/test_ndarray_any_shape_1.py

from typing import Any

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.numpy import DTypeError, RankError, TypedNDArray, enforce_shapes

S = TypeVar("S", bound=tuple[int, ...])
F64 = np.dtype[np.float64]
A: Any = TypedNDArray


@pytest.mark.parametrize("shape", [Any, tuple, tuple[Any, ...], S], ids=str)
@pytest.mark.parametrize("actual", [(), (2,), (2, 3)], ids=str)
def test_any_shape(shape: Any, actual: tuple[int, ...]) -> None:
    assert A[shape, F64](np.ones(actual)).shape == actual
    with pytest.raises(DTypeError):
        A[shape, F64](np.ones(actual, int))


def test_no_dimensions_is_a_shape() -> None:
    A[tuple[()]](1)
    with pytest.raises(RankError):
        A[tuple[()]]([1])


def test_enforce_shapes_checks_the_dtype() -> None:
    @enforce_shapes
    def f(a: TypedNDArray[Any, F64]) -> None: ...

    f(A(np.ones((2, 3))))
    with pytest.raises(DTypeError):
        f(A(np.ones(2, int)))

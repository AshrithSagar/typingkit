"""
Array dtype tests
=======
"""
# tests/arrays/test_dtypes.py

from typing import Any

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.numpy import DTypeError, TypedNDArray

T = TypeVar("T", bound=np.generic)


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (np.floating, np.float32),
        (np.floating, np.float64),
        (np.integer, np.int64),
        (np.integer, np.uint8),
        (np.signedinteger, np.int8),
        (np.number, np.complex128),
        (np.generic, np.bool),
        (np.float64, np.dtype(">f8")),  # The byte order isn't part of the type
        (np.str_, np.dtype("<U3")),  # Nor is the length of a string
        (np.datetime64, np.dtype("datetime64[ns]")),
        (np.floating | np.integer, np.int32),
        (float, np.float64),
        (int, np.int_),
        # Same dtype, though they can be separate classes
        (np.int64, np.dtype("q")),
        (np.int64, np.dtype("l") if np.dtype("l").itemsize == 8 else np.int64),
    ],
)
def test_accepted(expected: Any, actual: Any) -> None:
    Array = TypedNDArray[tuple[int], np.dtype[expected]]
    assert Array(np.empty(2, actual)).dtype == actual


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (np.floating, np.int64),
        (np.floating, np.complex128),
        (np.integer, np.float64),
        (np.integer, np.bool),
        (np.signedinteger, np.uint8),
        (np.float64, np.float32),
        (np.floating | np.integer, np.bool),
    ],
)
def test_rejected(expected: Any, actual: Any) -> None:
    Array = TypedNDArray[tuple[int], np.dtype[expected]]
    with pytest.raises(DTypeError):
        Array(np.empty(2, actual))


def test_dtype_argument() -> None:
    Array = TypedNDArray[tuple[int], np.dtype[np.int32]]
    assert Array([1.5, 2.5], dtype=np.int32).tolist() == [1, 2]
    with pytest.raises(DTypeError):
        Array([1, 2], dtype=np.float64)


def test_typevar() -> None:
    Array: Any = TypedNDArray[tuple[int], np.dtype[T]]  # type: ignore[valid-type]
    Array([1.5])
    Array[np.int32](np.empty(2, np.int32))
    with pytest.raises(DTypeError):
        Array[np.int32](np.empty(2))

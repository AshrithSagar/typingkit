"""
Arrays of any library
=======
With one that is made up here.
"""
# tests/other_libraries/test_any_library.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, valid-type"

from typing import Any, Literal, NamedTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.arrays import (
    ArrayCheck,
    DimensionError,
    DTypeError,
    DTypeT,
    RankError,
    ShapeT,
    enforce_types,
)

N = TypeVar("N", bound=int)


class Tensor(NamedTuple):
    shape: tuple[int, ...]
    dtype: Any


class Typed(ArrayCheck[ShapeT, DTypeT]):
    array_type = Tensor


class Lazy(ArrayCheck[ShapeT, DTypeT]):
    """Its arrays call these otherwise, and may not know all of them."""

    array_type = dict

    @classmethod
    def shape_of(cls, array: Any) -> tuple[int | None, ...] | None:
        sizes: tuple[int | None, ...] | None = array["sizes"]
        return sizes

    @classmethod
    def numpy_dtype(cls, array: Any) -> Any:
        return np.dtype(np.float32)


A: Any = Typed
L: Any = Lazy


def test_checks() -> None:
    x = Tensor((2, 3), "library.float32")
    assert A[tuple[Literal[2], N], np.dtype[np.float32]](x) is x
    for tp, error in (
        (A[tuple[N, N]], DimensionError),
        (A[tuple[N]], RankError),
        (A[tuple[int, int], np.dtype[np.float64]], DTypeError),
    ):
        with pytest.raises(error):
            tp(x)
    with pytest.raises(TypeError, match="expected a .*Tensor, got 'ndarray'"):
        A(np.ones(3))


@pytest.mark.parametrize(
    "dtype, kind",
    [
        ("float32", np.float32),
        ("lib.bool_", np.bool_),
        ("lib.bfloat16", np.floating),
        ("lib.float8_e4m3fn", np.floating),
        ("int4", np.signedinteger),
        ("uint4", np.unsignedinteger),
        ("complex32", np.complexfloating),
        (np.dtype(np.int8), np.int8),
    ],
)
def test_dtypes(dtype: Any, kind: Any) -> None:
    A[tuple[int], np.dtype[kind]](Tensor((1,), dtype))
    with pytest.raises(DTypeError):
        A[tuple[int], np.dtype[np.str_]](Tensor((1,), dtype))


def test_functions() -> None:
    @enforce_types
    def f(x: A[tuple[N]], y: A[tuple[N]]) -> None: ...

    for _ in range(20):
        f(Tensor((3,), "int8"), Tensor((3,), "int8"))
        with pytest.raises(DimensionError):
            f(Tensor((3,), "int8"), Tensor((4,), "int8"))


def test_dtype_before_any_was_accepted() -> None:
    @enforce_types
    def f(x: A[tuple[N], np.dtype[np.float32]] | None) -> None: ...

    for _ in range(20):
        f(None)
    with pytest.raises(DTypeError):  # Which NumPy says is equal to None
        f(Tensor((3,), np.dtype(np.float64)))


def test_other_names_and_sizes_that_are_not_known() -> None:
    @enforce_types
    def f(
        x: L[tuple[N, Literal[2]], np.dtype[np.float32]],
        y: L[tuple[int, ...]],
        z: L[tuple[*tuple[int, ...], N]],
    ) -> None: ...

    x: Any
    y: Any
    z: Any
    for _ in range(20):
        for x, y, z in (
            ((3, 2), (), (3,)),
            ((None, 2), None, (4, 3)),
            ((3, None), (None,), (None, None, 3)),
            (None, (1,), (None,)),
        ):
            f({"sizes": x}, {"sizes": y}, {"sizes": z})
        for x, z, error in (
            ((3, 2), (4,), DimensionError),
            ((None, 3), (4,), DimensionError),
            ((3, None), (None, 4), DimensionError),
            ((None, 2, 2), (3,), RankError),
        ):
            with pytest.raises(error):
                f({"sizes": x}, {"sizes": None}, {"sizes": z})

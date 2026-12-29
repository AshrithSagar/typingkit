"""
MLX tests
=======
Skipped if MLX isn't installed.
"""
# tests/other_libraries/test_mlx.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, valid-type"

from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import PerLeaf, PyTree, check_type

pytest.importorskip("mlx")
mx: Any = pytest.importorskip("mlx.core")

from typingkit.mlx import (  # noqa: E402
    DimensionError,
    DTypeError,
    RankError,
    TypedArray,
    enforce_types,
)
from typingkit.numpy.dims import Add, Broadcast  # noqa: E402

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
A: Any = TypedArray
F32 = np.dtype[np.float32]
Matrix = A[tuple[Literal[2], Literal[3]], F32]


def test_returns_the_same_array() -> None:
    x = mx.zeros((2, 3))
    assert Matrix(x) is x
    assert A(x) is x


def test_refuses() -> None:
    for wrong, error in (
        (mx.zeros((2, 4)), DimensionError),
        (mx.zeros((2,)), RankError),
        (mx.zeros((2, 3), mx.int32), DTypeError),
        (np.zeros((2, 3), np.float32), TypeError),
    ):
        with pytest.raises(error):
            Matrix(wrong)


def test_dtypes() -> None:
    for name in "int8 int32 int64 uint8 float16 float32 complex64".split():
        x = mx.ones((1,), getattr(mx, name))
        A[tuple[int], np.dtype[getattr(np, name)]](x)
        kind = np.floating if "float" in name else np.number
        A[tuple[int], np.dtype[kind]](x)
        with pytest.raises(DTypeError):
            A[tuple[int], np.dtype[np.uint16]](x)
    A[tuple[int], np.dtype[np.floating]](mx.ones((1,), mx.bfloat16))
    A[tuple[int], np.dtype[np.bool_]](mx.ones((1,), mx.bool_))
    with pytest.raises(DTypeError, match="got bfloat16"):
        A[tuple[int], F32](mx.ones((1,), mx.bfloat16))


def test_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    @enforce_types
    def f(
        x: A[tuple[M, N], F32],
        y: A[tuple[Add[N, Literal[1]]]] | A[tuple[M, N]],
    ) -> A[tuple[M, N], F32]:
        return x

    good = [(mx.zeros((2, 3)), mx.zeros((4,))), (mx.zeros((2, 3)), mx.zeros((2, 3)))]
    for _ in range(20):
        for arguments in good:
            f(*arguments)
        for x, y, error in (
            (mx.zeros((2, 3)), mx.zeros((3,)), DimensionError),
            (mx.zeros((2, 3)), mx.zeros((1, 3)), DimensionError),
            (mx.zeros((2, 3), mx.int32), mx.zeros((4,)), DTypeError),
            (1, mx.zeros((4,)), TypeError),
        ):
            with pytest.raises(error):
                f(x, y)
    # From here on, only code that was written for it runs
    monkeypatch.setattr("typingkit.core._enforce.Call", None)
    for arguments in good:
        f(*arguments)


def test_batch_dimensions() -> None:
    @enforce_types
    def add[*Batch](
        x: A[tuple[*Broadcast[*Batch]]],
        y: A[tuple[*Broadcast[*Batch]]],
    ) -> A[tuple[*Batch]]:
        return x + y

    for _ in range(20):
        add(mx.ones((8, 1, 3)), mx.ones((5, 3)))
        with pytest.raises(DimensionError):
            add(mx.ones((8, 5, 3)), mx.ones((4, 3)))


def test_inside_functions_and_pytrees() -> None:
    tree: Any = PyTree
    check: Any = check_type

    @enforce_types
    def f(params: tree[A[tuple[*PerLeaf[N]]]], x: Any) -> None:
        check(x, A[tuple[M, M]])

    f({"a": mx.zeros((2,)), "b": [mx.zeros((3,))]}, mx.zeros((4, 4)))
    with pytest.raises(DimensionError):
        f({}, mx.zeros((4, 5)))
    with pytest.raises(RankError):
        f({"a": mx.zeros((2, 2))}, mx.zeros((4, 4)))


def test_compile_and_grad() -> None:
    @enforce_types
    def loss(x: A[tuple[N]], y: A[tuple[N]]) -> A[tuple[()]]:
        return ((x - y) ** 2).sum()

    for function in mx.compile(loss), mx.grad(loss):
        function(mx.ones((3,)), mx.ones((3,)))
        with pytest.raises(DimensionError):
            function(mx.ones((3,)), mx.ones((1,)))

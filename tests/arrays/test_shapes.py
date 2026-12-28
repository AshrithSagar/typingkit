"""
Array shape tests
=======
Which shapes a ``TypedNDArray`` accepts when it is made, and the errors for others.
"""
# tests/arrays/test_shapes.py

# Types are used as values here
# mypy: disable-error-code="misc, valid-type"
# pyright: reportPrivateUsage = false

from itertools import product
from typing import Any, Literal, cast

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import AtLeast, AtMost, Between, RuntimeGeneric, get_runtime_args
from typingkit.numpy import (
    DimensionError,
    DTypeError,
    RankError,
    ShapeError,
    TypedNDArray,
)
from typingkit.numpy._typed.ndarray import ShapeSpec, _resolve_shape, _validate_shape
from typingkit.numpy.dims import Add, MinusOne, Sub

K = TypeVar("K", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
Two = TypeVar("Two", bound=int, default=Literal[2])
S = TypeVar("S", bound=tuple[int, ...])

A: Any = TypedNDArray
F64 = np.dtype[np.float64]
POINTS = A[tuple[N, K]]


@pytest.mark.parametrize(
    ("shape", "good", "bad"),
    [
        (tuple[Literal[3]], [(3,)], [(4,), (0,)]),
        (tuple[Literal[3], Literal[4]], [(3, 4)], [(2, 4), (3, 5), (4, 3)]),
        (tuple[Literal[2], Literal[3], Literal[0]], [(2, 3, 0)], [(2, 5, 0)]),
        (tuple[(Literal[2],) * 6], [(2,) * 6], [(2, 2, 2, 2, 2, 3)]),
        (tuple[Literal[3, 5]], [(3,), (5,)], [(4,)]),
        (tuple[Literal[3] | Literal[4]], [(3,), (4,)], [(5,)]),
        # Any size
        (tuple[int], [(0,), (5,)], []),
        (tuple[N], [(0,), (5,)], []),
        (tuple[M, N], [(2, 3), (3, 3)], []),
        (tuple[Literal[3], N], [(3, 2)], [(2, 3)]),
        # The same TypeVar has one size
        (tuple[N, N], [(4, 4), (0, 0)], [(3, 4), (0, 3)]),
        (tuple[Literal[2], N, N], [(2, 3, 3)], [(2, 3, 4)]),
        # Any number of dimensions
        (tuple[int, ...], [(), (3,), (2, 3, 4)], []),
        (tuple[Literal[2], ...], [(), (2,), (2, 2)], [(3,), (3, 2), (2, 3)]),
        (tuple[N, ...], [(3,), (2, 2)], [(2, 3)]),
        # Limits
        (tuple[AtLeast[Literal[2]], int], [(2, 1), (9, 1)], [(1, 1)]),
        (tuple[AtMost[Literal[2]]], [(0,), (2,)], [(3,)]),
        (tuple[Literal[0] | AtLeast[Literal[3]]], [(0,), (3,)], [(1,)]),
        # Computed sizes
        (tuple[Sub[Literal[5], Literal[2]]], [(3,)], [(4,)]),
        (tuple[MinusOne[Literal[4]]], [(3,)], [(4,)]),
        (tuple[Add[Literal[1, 2], Literal[2]]], [(3,), (4,)], [(5,)]),
    ],
    ids=str,
)
def test_sizes(shape: Any, good: list[Any], bad: list[Any]) -> None:
    for actual in good:
        assert A[shape](np.zeros(actual)).shape == actual
    for actual in bad:
        with pytest.raises(DimensionError):
            A[shape](np.zeros(actual))


@pytest.mark.parametrize(
    ("shape", "actual"),
    [
        (tuple[()], (1,)),
        (tuple[int], ()),
        (tuple[Literal[3]], (1, 3)),
        (tuple[Literal[3], Literal[4]], (3,)),
        (tuple[M, N], (2, 3, 4)),
    ],
    ids=str,
)
def test_number_of_dimensions(shape: Any, actual: tuple[int, ...]) -> None:
    with pytest.raises(RankError):
        A[shape](np.zeros(actual))


@pytest.mark.parametrize("shape", [Any, tuple, tuple[Any, ...], S], ids=str)
@pytest.mark.parametrize("actual", [(), (2,), (2, 3)], ids=str)
def test_any_shape(shape: Any, actual: tuple[int, ...]) -> None:
    assert A[shape, F64](np.ones(actual)).shape == actual
    with pytest.raises(DTypeError):  # The dtype is still checked
        A[shape, F64](np.ones(actual, int))


def test_from_other_values() -> None:
    a = A[tuple[Literal[2], Literal[2]]]([[1, 2], [3, 4]])
    assert type(a) is TypedNDArray and a.tolist() == [[1, 2], [3, 4]]
    assert A[tuple[()]](5) == 5
    assert A([[]]).shape == (1, 0)
    assert A(a).tolist() == a.tolist()


@pytest.mark.parametrize(
    ("shape", "actual", "text"),
    [
        (tuple[Literal[2], Literal[3]], (3,), "Expected 2.*got 1"),
        (
            tuple[Literal[3], Literal[4]],
            (3, 5),
            r"Shape mismatch.*expected \(3, 4\).*got \(3, 5\)",
        ),
        (tuple[Literal[3, 4]], (5,), "expected one of {3, 4}, got 5"),
        (tuple[AtLeast[Literal[2]]], (1,), "expected at least 2, got 1"),
        (tuple[Between[Literal[2], Literal[4]]], (5,), "expected 2 to 4, got 5"),
    ],
    ids=str,
)
def test_error_messages(shape: Any, actual: tuple[int, ...], text: str) -> None:
    with pytest.raises(ShapeError, match=text):
        A[shape](np.zeros(actual))


class TestTypeVars:
    @pytest.mark.parametrize(
        "alias",
        [
            A[tuple[M, N, K]][Literal[2], Literal[3], Literal[4]],
            A[tuple[M, N, K]][Literal[2], N, K][Literal[3], K][Literal[4]],
            A[tuple[M, N, Literal[4]]][Literal[2], K][Literal[3]],
        ],
        ids=str,
    )
    def test_given_later(self, alias: Any) -> None:
        assert alias(np.ones((2, 3, 4))).shape == (2, 3, 4)
        for wrong in ((3, 3, 4), (2, 2, 4), (2, 3, 3)):
            with pytest.raises(DimensionError):
                alias(np.ones(wrong))

    def test_default(self) -> None:
        alias = A[tuple[M, Two]][Literal[5]]
        assert alias(np.ones((5, 2))).shape == (5, 2)
        with pytest.raises(DimensionError):
            alias(np.ones((5, 3)))

    def test_too_many_arguments(self) -> None:
        with pytest.raises(TypeError, match="Too many arguments.*actual 3, expected 1"):
            A[tuple[N]][2, 3, 4]
        with pytest.raises(TypeError):
            A[1, 2, 3]  # Not a tuple

    class Direct(RuntimeGeneric[M, N]):
        def __init__(self, points: Any) -> None:
            self.points = TypedNDArray[tuple[M, N]](points)

    class ThroughAlias(RuntimeGeneric[M, N]):
        def __init__(self, points: Any) -> None:
            self.points = POINTS[M, N](points)

    @pytest.mark.parametrize("cls", [Direct, ThroughAlias])
    def test_of_the_class_that_makes_the_array(self, cls: Any) -> None:
        class TwoDimensional(cls[M, Literal[2]]): ...

        curve: Any = TwoDimensional
        assert curve[int](np.zeros((5, 2))).points.shape == (5, 2)
        with pytest.raises(DimensionError):
            curve[int](np.zeros((5, 3)))
        with pytest.raises(DimensionError):
            curve[Literal[3]](np.zeros((5, 2)))


# ── The quick check of ShapeSpec, against the one that raises the errors ──────

DIMS: list[Any] = [
    2,
    Literal[2],
    Literal[0, 2],
    int,
    Any,
    M,
    N,
    AtLeast[Literal[2]],
    Between[Literal[1], Literal[2]],
    Literal[1] | Literal[2],
    Add[Literal[1], Literal[1]],
    Add[N, Literal[1]],
]
SPECS = [(), *product(DIMS, repeat=1), *product(DIMS, repeat=2)]
SPECS += [(dim, ...) for dim in DIMS] + [(N, M, N), (N, N, N), (N, 2, N)]
SHAPES = [shape for rank in range(4) for shape in product(range(4), repeat=rank)]


def test_quick_check_agrees() -> None:
    for spec in SPECS:
        dims = _resolve_shape(spec)
        quick = ShapeSpec(dims)
        for shape in SHAPES:
            try:
                _validate_shape(dims, shape)
            except ShapeError as error:
                with pytest.raises(type(error)) as info:
                    quick.validate(shape)
                assert str(info.value) == str(error)
            else:
                quick.validate(shape)


class Points(TypedNDArray[tuple[N], np.dtype[np.float64]]): ...


@pytest.mark.parametrize(
    ("tp", "expected"),
    [
        (A, (tuple[Any, ...], np.dtype)),
        (A[tuple[Literal[3]]], (tuple[Literal[3]], np.dtype)),
        (Points, (tuple[int], F64)),
        (cast(Any, Points)[Literal[3]], (tuple[Literal[3]], F64)),
    ],
)
def test_args_of_ndarray(tp: Any, expected: Any) -> None:
    assert get_runtime_args(tp, upto=np.ndarray) == expected

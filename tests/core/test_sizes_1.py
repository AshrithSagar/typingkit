"""
Tests for size limits
"""
# tests/core/test_sizes_1.py

# Types are used as values here
# mypy: disable-error-code="misc, valid-type"

from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    AtMost,
    Between,
    LengthError,
    SizedDict,
    SizedList,
    SizedTuple,
)
from typingkit.numpy import DimensionError, TypedNDArray, enforce_shapes

N = TypeVar("N", bound=int, default=int)

CASES = [
    (AtLeast[Literal[2]], [2, 3, 9], [0, 1], "at least 2"),
    (AtMost[Literal[2]], [0, 1, 2], [3, 9], "at most 2"),
    (Between[Literal[2], Literal[4]], [2, 3, 4], [1, 5], "2 to 4"),
    (Literal[0] | AtLeast[Literal[3]], [0, 3, 4], [1, 2], "0 or at least 3"),
    (Between[Literal[2], Literal[2]], [2], [1, 3], "2"),
]


@pytest.mark.parametrize(("size", "good", "bad", "text"), CASES, ids=str)
def test_containers(size: Any, good: list[int], bad: list[int], text: str) -> None:
    for n in good:
        assert len(SizedList[size, int](range(n))) == n
        assert len(SizedTuple[size, int](range(n))) == n
        assert len(SizedDict[size].fromkeys(range(n))) == n
    for n in bad:
        for make in (SizedList[size], SizedTuple[size], SizedDict[size].fromkeys):
            with pytest.raises(LengthError, match=f"expected {text}, got {n}"):
                make(range(n))


@pytest.mark.parametrize(("size", "good", "bad", "text"), CASES, ids=str)
def test_arrays(size: Any, good: list[int], bad: list[int], text: str) -> None:
    Array: Any = TypedNDArray[tuple[size, Literal[2]]]
    for n in good:
        assert Array(np.zeros((n, 2))).shape == (n, 2)
    for n in bad:
        with pytest.raises(DimensionError, match=f"expected {text}, got {n}"):
            Array(np.zeros((n, 2)))


def test_union_of_literals_as_a_dimension() -> None:
    Array: Any = TypedNDArray[tuple[Literal[3] | Literal[4]]]
    assert Array(np.zeros(4)).shape == (4,)
    with pytest.raises(DimensionError, match="one of {3, 4}, got 5"):
        Array(np.zeros(5))


def test_enforce_shapes() -> None:
    @enforce_shapes
    def mean(a: TypedNDArray[tuple[AtLeast[Literal[1]]]]) -> float:
        return float(a.mean())

    call: Any = mean
    assert call(np.ones(3)) == 1
    with pytest.raises(DimensionError):
        call(np.ones(0))


def test_unbound_limits_are_unconstrained() -> None:
    unbound: Any = SizedList[AtMost[N], int]
    assert len(unbound([1, 2, 3])) == 3
    assert len(SizedList[AtLeast, int]([1])) == 1
    with pytest.raises(LengthError):
        unbound[Literal[2]]([1, 2, 3])


def test_empty_range_is_rejected() -> None:
    with pytest.raises(TypeError, match="empty"):
        SizedList[Between[Literal[4], Literal[2]]]([1, 2, 3])


def test_limits_are_not_values() -> None:
    limit: Any = AtMost
    with pytest.raises(TypeError):
        limit(3)

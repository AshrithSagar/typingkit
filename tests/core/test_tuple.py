"""
Tests for SizedTuple
"""
# tests/core/test_tuple.py

import copy
import pickle
from typing import Any, Literal

import pytest

from typingkit.core import ItemError, SizedTuple
from typingkit.core.tuple import SizedTupleOptions

Pair: Any = SizedTuple[Literal[2], int]


def test_from_nothing() -> None:
    assert SizedTuple[Literal[0, 2]]() == ()


def test_behaves_like_a_tuple() -> None:
    pair = Pair([1, 2])
    assert hash(pair) == hash((1, 2))
    assert {pair: "x"}[(1, 2)] == "x"  # type: ignore[index]
    assert pickle.loads(pickle.dumps(pair)) == copy.deepcopy(pair) == pair
    with pytest.raises(TypeError):
        pair[0] = 5


def test_options() -> None:
    with SizedTupleOptions.scoped(validate_length=False):
        assert Pair([1]) == (1,)
        with pytest.raises(ItemError):
            Pair(["a"])


def test_subclass() -> None:
    class Point(SizedTuple[Literal[2], float]): ...

    assert Point([1.0, 2.0]) == (1.0, 2.0)

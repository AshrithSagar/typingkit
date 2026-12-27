"""
Tests for SizedTuple
"""
# tests/core/test_tuple.py

import copy
import pickle
from typing import Any, Literal

import pytest

from typingkit.core import ItemError, LengthError, SizedList, SizedTuple
from typingkit.core.tuple import SizedTupleOptions

Pair: Any = SizedTuple[Literal[2], int]


def test_valid() -> None:
    pair = Pair([1, 2])
    assert type(pair) is SizedTuple
    assert pair.length == len(pair) == 2
    assert pair == (1, 2)


def test_wrong_length() -> None:
    with pytest.raises(LengthError):
        Pair([1, 2, 3])


def test_wrong_item_type() -> None:
    with pytest.raises(ItemError, match="Item at index 1"):
        Pair([1, "a"])


def test_any_of_several_lengths() -> None:
    alias: Any = SizedTuple[Literal[0, 2]]
    assert alias() == ()
    assert alias("ab") == ("a", "b")
    with pytest.raises(LengthError):
        alias("a")


def test_unspecialised_is_unconstrained() -> None:
    assert SizedTuple([1, "a", None]) == (1, "a", None)


def test_behaves_like_a_tuple() -> None:
    pair = Pair([1, 2])
    assert hash(pair) == hash((1, 2))
    assert {pair: "x"}[(1, 2)] == "x"  # type: ignore[index]
    assert pickle.loads(pickle.dumps(pair)) == copy.deepcopy(pair) == pair
    with pytest.raises(TypeError):
        pair[0] = 5


def test_full() -> None:
    assert Pair.full(2, 0) == (0, 0)
    assert SizedTuple.full(3, lambda i: i * i) == (0, 1, 4)
    with pytest.raises(LengthError):
        Pair.full(3, 0)


def test_items_are_checked_too() -> None:
    nested: Any = SizedTuple[int, SizedList[Literal[2], int]]
    assert nested([SizedList([1, 2])]) == ([1, 2],)
    with pytest.raises(LengthError):
        nested([SizedList([1])])


def test_scoped_options() -> None:
    with SizedTupleOptions.scoped(validate_length=False):
        assert Pair([1]) == (1,)
        with pytest.raises(ItemError):
            Pair(["a"])


def test_subclass() -> None:
    class Point(SizedTuple[Literal[2], float]): ...

    assert Point([1.0, 2.0]) == (1.0, 2.0)

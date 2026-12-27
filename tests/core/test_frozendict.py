"""
Tests for SizedFrozenDict
"""
# tests/core/test_frozendict.py

import copy
import json
import pickle
from collections.abc import Mapping
from typing import Any, Literal

import pytest

from typingkit.core import (
    ItemError,
    LengthError,
    SizedFrozenDict,
    SizedFrozenDictOptions,
    SizedTuple,
)

Two: Any = SizedFrozenDict[Literal[2], str, int]


def test_takes_what_dict_takes() -> None:
    expected = {"a": 1, "b": 2}
    assert Two(expected) == Two(a=1, b=2) == Two([("a", 1)], b=2) == expected
    assert Two.fromkeys("ab", 0) == {"a": 0, "b": 0}
    assert SizedFrozenDict(self=1) == {"self": 1}


def test_checks() -> None:
    with pytest.raises(LengthError):
        Two(a=1)
    with pytest.raises(LengthError):
        Two.fromkeys("abc", 0)
    with pytest.raises(ItemError, match="Key 1"):
        Two({1: 1, "b": 2})
    with pytest.raises(ItemError, match="Value of key 'b'"):
        Two(a=1, b="x")
    nested: Any = SizedFrozenDict[int, str, SizedTuple[Literal[2], int]]
    with pytest.raises(LengthError):
        nested(a=SizedTuple([1]))


def test_is_an_immutable_mapping() -> None:
    two = Two(a=1, b=2)
    assert issubclass(SizedFrozenDict, Mapping)
    assert (two["a"], two.get("z"), len(two), two.length) == (1, None, 2, 2)
    assert list(two) == list(two.keys()) == ["a", "b"]
    assert list(reversed(two)) == ["b", "a"]
    assert dict(two) == {**two} == {"a": 1, "b": 2}
    with pytest.raises(TypeError):
        two["a"] = 5
    with pytest.raises(TypeError):
        del two["a"]
    with pytest.raises(KeyError):
        two["z"]


def test_does_not_follow_the_original() -> None:
    original = {"a": 1, "b": 2}
    two = Two(original)
    original["c"] = 3
    assert len(two) == 2


def test_hash_ignores_order() -> None:
    assert hash(Two(a=1, b=2)) == hash(Two(b=2, a=1))
    assert {Two(a=1, b=2): "x"}[Two(b=2, a=1)] == "x"
    with pytest.raises(TypeError):
        hash(SizedFrozenDict(a=[]))


def test_merge() -> None:
    merged = Two(a=1, b=2) | {"b": 3, "c": 4}
    assert type(merged) is SizedFrozenDict
    assert merged == {"a": 1, "b": 3, "c": 4}
    with pytest.raises(TypeError):
        Two(a=1, b=2) | [("c", 1)]


def test_copies() -> None:
    two = Two(a=1, b=2)
    assert pickle.loads(pickle.dumps(two)) == copy.copy(two) == copy.deepcopy(two)
    assert repr(two) == "SizedFrozenDict({'a': 1, 'b': 2})"
    assert json.dumps(dict(two)) == '{"a": 1, "b": 2}'


def test_options() -> None:
    with SizedFrozenDictOptions.scoped(validate_length=False):
        assert len(Two(a=1)) == 1

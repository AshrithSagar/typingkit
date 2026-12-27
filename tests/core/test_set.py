"""
Tests for SizedSet and SizedFrozenSet
"""
# tests/core/test_set.py

import copy
import pickle
from collections.abc import Callable
from typing import Any, Literal

import pytest

from typingkit.core import (
    AtMost,
    ItemError,
    LengthError,
    SizedFrozenSet,
    SizedList,
    SizedSet,
    SizedSetOptions,
    SizedTuple,
)

Change = Callable[[Any], Any]

Pair: Any = SizedSet[Literal[2], int]
AnyLength: Any = SizedSet[int, int]


def ior(x: Any, value: Any) -> None:
    x |= value


def iand(x: Any, value: Any) -> None:
    x &= value


def isub(x: Any, value: Any) -> None:
    x -= value


def ixor(x: Any, value: Any) -> None:
    x ^= value


RESIZES: dict[str, Change] = {
    "add": lambda x: x.add(3),
    "discard": lambda x: x.discard(1),
    "remove": lambda x: x.remove(1),
    "clear": lambda x: x.clear(),
    "update": lambda x: x.update([3], iter([4])),
    "intersection_update": lambda x: x.intersection_update([1]),
    "difference_update": lambda x: x.difference_update([1], [2]),
    "symmetric_difference_update": lambda x: x.symmetric_difference_update([1]),
    "ior": lambda x: ior(x, {3}),
    "iand": lambda x: iand(x, {1}),
    "isub": lambda x: isub(x, {1}),
    "ixor": lambda x: ixor(x, {3}),
    "isub itself": lambda x: isub(x, x),
}
KEEPS_LENGTH: dict[str, Change] = {
    "add present": lambda x: x.add(1),
    "discard missing": lambda x: x.discard(9),
    "update": lambda x: x.update([1, 2]),
    "ixor": lambda x: ixor(x, {2, 3}),
    "nothing": lambda x: x.update(),
}
WRONG_ITEMS: dict[str, Change] = {
    "add": lambda x: x.add("a"),
    "update": lambda x: x.update([1, "a"]),
    "ior": lambda x: ior(x, {"a"}),
    "ixor": lambda x: ixor(x, {"a"}),
}


def changed(contents: Any, change: Change) -> Any:
    change(contents)
    return contents


class TestSet:
    def test_length_is_of_distinct_items(self) -> None:
        assert Pair([1, 2, 2]) == {1, 2}
        with pytest.raises(LengthError):
            Pair([1, 1])

    @pytest.mark.parametrize("change", RESIZES.values(), ids=RESIZES)
    def test_fixed_length_rejects_resizing(self, change: Change) -> None:
        pair = Pair([1, 2])
        with pytest.raises(LengthError):
            change(pair)
        assert pair == {1, 2}

    @pytest.mark.parametrize("change", KEEPS_LENGTH.values(), ids=KEEPS_LENGTH)
    def test_fixed_length_allows_the_rest(self, change: Change) -> None:
        assert changed(Pair([1, 2]), change) == changed({1, 2}, change)

    @pytest.mark.parametrize(
        "change", [*RESIZES.values(), *KEEPS_LENGTH.values()], ids=str
    )
    def test_any_length_behaves_like_set(self, change: Change) -> None:
        result = changed(AnyLength([1, 2]), change)
        assert type(result) is SizedSet
        assert result == changed({1, 2}, change)

    @pytest.mark.parametrize("change", WRONG_ITEMS.values(), ids=WRONG_ITEMS)
    def test_wrong_items(self, change: Change) -> None:
        items = AnyLength([1, 2])
        with pytest.raises(ItemError, match="Item 'a'"):
            change(items)
        assert items == {1, 2}

    def test_limit(self) -> None:
        few: Any = SizedSet[AtMost[Literal[2]], str]("a")
        few.add("b")
        with pytest.raises(LengthError):
            few.add("c")

    def test_builtin_errors(self) -> None:
        with pytest.raises(KeyError):
            Pair([1, 2]).remove(9)
        with pytest.raises(KeyError):
            AnyLength().pop()
        with pytest.raises(TypeError):
            ior(AnyLength(), [1])

    @pytest.mark.parametrize(
        "duplicate",
        [
            copy.copy,
            copy.deepcopy,
            lambda x: x.copy(),
            lambda x: pickle.loads(pickle.dumps(x)),
        ],
        ids=["copy", "deepcopy", "method", "pickle"],
    )
    def test_copies_keep_the_type(self, duplicate: Change) -> None:
        new = duplicate(Pair([1, 2]))
        assert type(new) is SizedSet and new == {1, 2}
        with pytest.raises(LengthError):
            new.add(3)

    def test_options(self) -> None:
        with SizedSetOptions.scoped(validate_length=False):
            assert Pair([1]) == {1}


class TestFrozenSet:
    Pair: Any = SizedFrozenSet[Literal[2], int]

    def test_checks(self) -> None:
        pair = self.Pair([1, 2, 2])
        assert type(pair) is SizedFrozenSet
        assert pair == {1, 2} and pair.length == 2
        with pytest.raises(LengthError):
            self.Pair([1])
        with pytest.raises(ItemError):
            self.Pair([1, "a"])

    def test_behaves_like_frozenset(self) -> None:
        pair = self.Pair([1, 2])
        assert hash(pair) == hash(frozenset([1, 2]))
        assert pickle.loads(pickle.dumps(pair)) == copy.deepcopy(pair) == pair
        assert not hasattr(pair, "add")

    def test_items_are_checked_too(self) -> None:
        nested: Any = SizedFrozenSet[int, SizedTuple[Literal[2], int]]
        assert len(nested([SizedTuple([1, 2])])) == 1
        with pytest.raises(LengthError):
            nested([SizedTuple([1])])

    def test_usable_in_other_containers(self) -> None:
        items: Any = SizedList[int, self.Pair]  # type: ignore[name-defined]
        assert items([SizedFrozenSet([1, 2])]) == [{1, 2}]

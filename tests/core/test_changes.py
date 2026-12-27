"""
Tests for changing the Sized containers after they are created
"""
# tests/core/test_changes.py

import copy
import operator
import pickle
import re
from collections.abc import Callable
from typing import Any, Literal

import pytest

from typingkit.core import (
    AtMost,
    Between,
    ItemError,
    LengthError,
    RuntimeOptions,
    SizedDict,
    SizedDictOptions,
    SizedList,
    SizedListOptions,
)

Change = Callable[[Any], Any]

Three: Any = SizedList[Literal[3], int]
AnyLength: Any = SizedList[int, int]
Few: Any = SizedList[AtMost[Literal[4]], int]


LIST_RESIZES: dict[str, Change] = {
    "append": lambda x: x.append(4),
    "extend": lambda x: x.extend(iter([4, 5])),
    "extend itself": lambda x: x.extend(x),
    "insert": lambda x: x.insert(1, 4),
    "pop": lambda x: x.pop(),
    "pop first": lambda x: x.pop(0),
    "remove": lambda x: x.remove(2),
    "clear": lambda x: x.clear(),
    "delete": lambda x: x.__delitem__(0),
    "delete slice": lambda x: x.__delitem__(slice(0, 2)),
    "set slice": lambda x: x.__setitem__(slice(0, 2), [7]),
    "iadd": lambda x: operator.iadd(x, [4]),
    "imul": lambda x: operator.imul(x, 2),
}
LIST_KEEPS_LENGTH: dict[str, Change] = {
    "set": lambda x: x.__setitem__(0, 9),
    "set last": lambda x: x.__setitem__(-1, 9),
    "set slice": lambda x: x.__setitem__(slice(0, 2), iter([8, 9])),
    "set step": lambda x: x.__setitem__(slice(None, None, 2), [8, 9]),
    "sort": lambda x: x.sort(reverse=True),
    "reverse": lambda x: x.reverse(),
    "extend by nothing": lambda x: x.extend([]),
    "delete nothing": lambda x: x.__delitem__(slice(0, 0)),
    "imul by one": lambda x: operator.imul(x, 1),
}
LIST_WRONG_ITEMS: dict[str, Change] = {
    "append": lambda x: x.append("a"),
    "extend": lambda x: x.extend([4, "a"]),
    "insert": lambda x: x.insert(0, "a"),
    "set": lambda x: x.__setitem__(0, "a"),
    "set slice": lambda x: x.__setitem__(slice(0, 1), ["a"]),
    "iadd": lambda x: operator.iadd(x, ["a"]),
}


def changed(contents: Any, change: Change) -> tuple[Any, Any]:
    """What ``change`` returns, and the contents after it."""
    return change(contents), contents


class TestList:
    @pytest.mark.parametrize("change", LIST_RESIZES.values(), ids=LIST_RESIZES)
    def test_fixed_length_rejects_resizing(self, change: Change) -> None:
        three = Three([1, 2, 3])
        with pytest.raises(LengthError):
            change(three)
        assert three == [1, 2, 3]  # Unchanged

    @pytest.mark.parametrize(
        "change",
        [*LIST_RESIZES.values(), *LIST_KEEPS_LENGTH.values()],
        ids=[*LIST_RESIZES, *(f"{name} (same length)" for name in LIST_KEEPS_LENGTH)],
    )
    @pytest.mark.parametrize("make", [AnyLength, SizedList], ids=["int", "bare"])
    def test_any_length_behaves_like_list(self, make: Any, change: Change) -> None:
        assert changed(make([1, 2, 3]), change) == changed([1, 2, 3], change)

    @pytest.mark.parametrize(
        "change", LIST_KEEPS_LENGTH.values(), ids=LIST_KEEPS_LENGTH
    )
    def test_fixed_length_allows_the_rest(self, change: Change) -> None:
        assert changed(Three([1, 2, 3]), change) == changed([1, 2, 3], change)

    @pytest.mark.parametrize("change", LIST_WRONG_ITEMS.values(), ids=LIST_WRONG_ITEMS)
    def test_wrong_items(self, change: Change) -> None:
        items = AnyLength([1, 2, 3])
        with pytest.raises(ItemError):
            change(items)
        assert items == [1, 2, 3]

    def test_error_has_the_index(self) -> None:
        with pytest.raises(ItemError, match="index 4"):
            AnyLength([1, 2, 3]).extend([4, "a"])
        with pytest.raises(ItemError, match="index 1"):
            AnyLength([1, 2, 3]).insert(1, "a")

    def test_unspecialised_allows_anything(self) -> None:
        items: Any = SizedList([1])
        items.append("a")
        assert items == [1, "a"]

    def test_limits(self) -> None:
        few = Few([1, 2, 3])
        few.append(4)
        with pytest.raises(LengthError, match="at most 4, got 5"):
            few.append(5)
        few.pop()
        few.append(6)
        assert few == [1, 2, 3, 6]

    def test_builtin_errors(self) -> None:
        with pytest.raises(IndexError):
            AnyLength().pop()
        with pytest.raises(ValueError):
            AnyLength([1]).remove(5)
        with pytest.raises(ValueError):
            Three([1, 2, 3])[::2] = [1]

    def test_added_containers_are_checked(self) -> None:
        Rows: Any = SizedList[int, SizedList[Literal[2], int]]
        rows = Rows([])
        row = SizedList([1, 2])
        rows.append(row)
        with pytest.raises(LengthError):
            row.append(3)  # Its type is known now
        with pytest.raises(LengthError):
            rows.append(SizedList([1]))
        assert rows == [[1, 2]]


class TestDict:
    Two: Any = SizedDict[Literal[2], str, int]
    Grow: Any = SizedDict[int, str, int]

    RESIZES: dict[str, Change] = {
        "set": lambda x: x.__setitem__("c", 3),
        "delete": lambda x: x.__delitem__("a"),
        "update": lambda x: x.update({"a": 5, "c": 3}),
        "update keywords": lambda x: x.update(c=3),
        "ior": lambda x: operator.ior(x, {"c": 3}),
        "ior pairs": lambda x: operator.ior(x, [("c", 3)]),
        "setdefault": lambda x: x.setdefault("c", 3),
        "pop": lambda x: x.pop("a"),
        "popitem": lambda x: x.popitem(),
        "clear": lambda x: x.clear(),
    }
    KEEPS_LENGTH: dict[str, Change] = {
        "set": lambda x: x.__setitem__("a", 9),
        "update": lambda x: x.update({"a": 8, "b": 9}),
        "ior": lambda x: operator.ior(x, {"a": 9}),
        "setdefault": lambda x: x.setdefault("a", 9),
        "pop missing": lambda x: x.pop("z", None),
    }
    WRONG_ITEMS: dict[str, Change] = {
        "key": lambda x: x.__setitem__(1, 1),
        "value": lambda x: x.__setitem__("a", "x"),
        "update": lambda x: x.update(a="x"),
        "ior": lambda x: operator.ior(x, {"a": "x"}),
        "setdefault": lambda x: x.setdefault("c"),
    }

    @pytest.mark.parametrize("change", RESIZES.values(), ids=RESIZES)
    def test_fixed_length_rejects_resizing(self, change: Change) -> None:
        two = self.Two(a=1, b=2)
        with pytest.raises(LengthError):
            change(two)
        assert two == {"a": 1, "b": 2}

    @pytest.mark.parametrize("change", KEEPS_LENGTH.values(), ids=KEEPS_LENGTH)
    def test_fixed_length_allows_the_rest(self, change: Change) -> None:
        expected = changed({"a": 1, "b": 2}, change)
        assert changed(self.Two(a=1, b=2), change) == expected

    @pytest.mark.parametrize("change", RESIZES.values(), ids=RESIZES)
    @pytest.mark.parametrize("make", [Grow, SizedDict], ids=["int", "bare"])
    def test_any_length_behaves_like_dict(self, make: Any, change: Change) -> None:
        expected = changed({"a": 1, "b": 2}, change)
        assert changed(make(a=1, b=2), change) == expected

    @pytest.mark.parametrize("change", WRONG_ITEMS.values(), ids=WRONG_ITEMS)
    def test_wrong_items(self, change: Change) -> None:
        scores = self.Grow(a=1)
        with pytest.raises(ItemError):
            change(scores)
        assert scores == {"a": 1}

    def test_limits(self) -> None:
        few: Any = SizedDict[Between[Literal[1], Literal[3]], str, int](a=1)
        few.update(a=2, b=3, c=4)
        with pytest.raises(LengthError, match="1 to 3, got 5"):
            few.update(a=2, d=5, e=6)
        few.popitem()
        few.pop("b")
        with pytest.raises(LengthError, match="1 to 3, got 0"):
            few.popitem()
        assert few == {"a": 2}

    def test_builtin_errors(self) -> None:
        with pytest.raises(KeyError):
            self.Two(a=1, b=2).pop("z")
        with pytest.raises(KeyError):
            del self.Two(a=1, b=2)["z"]
        with pytest.raises(KeyError):
            self.Grow().popitem()


@pytest.mark.parametrize(
    "original",
    [Three([1, 2, 3]), SizedDict[Literal[1], str, int](a=1)],
    ids=["list", "dict"],
)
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
def test_copies_keep_the_type(original: Any, duplicate: Change) -> None:
    new = duplicate(original)
    assert new == original and new is not original
    assert type(new) is type(original)
    with pytest.raises(LengthError):
        new.clear()


def test_deepcopy_is_deep_and_handles_cycles() -> None:
    items: Any = SizedList[int, Any]([[1]])
    items.append(items)
    new = copy.deepcopy(items)
    assert new[0] == [1] and new[0] is not items[0]
    assert new[1] is new


@pytest.mark.parametrize(
    "change",
    [
        lambda xs: xs.pop(9),
        lambda xs: xs.remove(9),
        lambda xs: xs.__delitem__(9),
        lambda xs: xs.__setitem__(9, "a"),
    ],
)
def test_error_of_a_list_comes_first(change: Change) -> None:
    """What a list doesn't allow either raises the same error as for a list."""
    with pytest.raises((IndexError, ValueError)) as expected:
        change([1, 2, 3])
    with pytest.raises(expected.type, match=re.escape(str(expected.value))):
        change(Three([1, 2, 3]))


class TestOptions:
    def test_mutation_checks_can_be_turned_off(self) -> None:
        three = Three([1, 2, 3])
        with SizedListOptions.scoped(validate_mutation=False):
            three.append("a")
            with pytest.raises(LengthError):
                Three([1])
        assert three == [1, 2, 3, "a"]

    def test_propagate_off(self) -> None:
        rows: Any = SizedList[int, SizedList[Literal[2], int]]([])
        with RuntimeOptions.scoped(propagate=False):
            rows.append(SizedList([1]))
        assert rows == [[1]]

    def test_only_length_or_only_items(self) -> None:
        three = Three([1, 2, 3])
        with SizedListOptions.scoped(validate_length=False):
            three.append(4)
            with pytest.raises(ItemError):
                three.append("a")
        with SizedListOptions.scoped(validate_item_type=False):
            three[0] = "a"

    def test_validate_false_turns_everything_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            three = Three([1])
            three.append("a")
        three.append("b")  # It was never checked, so it isn't bound either
        assert three == [1, "a", "b"]

    def test_dicts_have_their_own_options(self) -> None:
        with SizedDictOptions.scoped(validate_mutation=False):
            with pytest.raises(LengthError):
                Three([1, 2, 3]).pop()

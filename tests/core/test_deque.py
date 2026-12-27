"""
Tests for SizedDeque
"""
# tests/core/test_deque.py

import copy
import operator
import pickle
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

import pytest

from typingkit.core import (
    AtLeast,
    AtMost,
    ItemError,
    LengthError,
    SizedDeque,
    SizedDequeOptions,
)

Change = Callable[[Any], Any]

Recent: Any = SizedDeque[AtMost[Literal[3]], int]
Window: Any = SizedDeque[Literal[3], int]
AnyLength: Any = SizedDeque[int, int]


GROWS: dict[str, Change] = {
    "append": lambda x: x.append(4),
    "appendleft": lambda x: x.appendleft(4),
    "extend": lambda x: x.extend(iter([4, 5])),
    "extendleft": lambda x: x.extendleft([4, 5]),
    "extend itself": lambda x: x.extend(x),
    "iadd": lambda x: operator.iadd(x, [4]),
    "imul": lambda x: operator.imul(x, 2),
    "rotate": lambda x: x.rotate(1),
    "set": lambda x: x.__setitem__(-1, 9),
}
SHRINKS: dict[str, Change] = {
    "pop": lambda x: x.pop(),
    "popleft": lambda x: x.popleft(),
    "remove": lambda x: x.remove(2),
    "delete": lambda x: x.__delitem__(0),
    "imul by zero": lambda x: operator.imul(x, 0),
    "clear": lambda x: x.clear(),
}
WRONG_ITEMS: dict[str, Change] = {
    "append": lambda x: x.append("a"),
    "appendleft": lambda x: x.appendleft("a"),
    "extend": lambda x: x.extend([4, "a"]),
    "extendleft": lambda x: x.extendleft(["a"]),
    "insert": lambda x: x.insert(0, "a"),
    "set": lambda x: x.__setitem__(0, "a"),
}


def changed(contents: Any, change: Change) -> tuple[Any, Any]:
    """What ``change`` returns, and the contents after it."""
    return change(contents), contents


def test_maxlen_comes_from_the_type() -> None:
    assert Recent([1]).maxlen == 3
    assert Window([1, 2, 3]).maxlen == 3
    assert AnyLength([1]).maxlen is None
    assert SizedDeque[AtLeast[Literal[1]]]([1]).maxlen is None
    assert SizedDeque([1], 5).maxlen == 5


def test_explicit_maxlen() -> None:
    assert Recent([1], 2).maxlen == 2
    assert Recent([1], maxlen=10).maxlen == 3
    assert AnyLength([1], 10).maxlen == 10


def test_too_many_initial_items() -> None:
    with pytest.raises(LengthError):
        Recent([1, 2, 3, 4])


@pytest.mark.parametrize("change", GROWS.values(), ids=GROWS)
@pytest.mark.parametrize("make", [Recent, Window], ids=["at most", "exactly"])
def test_full_deque_drops_items(make: Any, change: Change) -> None:
    expected = changed(deque([1, 2, 3], 3), change)
    assert changed(make([1, 2, 3]), change) == expected


@pytest.mark.parametrize(
    "change", [*GROWS.values(), *SHRINKS.values()], ids=[*GROWS, *SHRINKS]
)
def test_any_length_behaves_like_deque(change: Change) -> None:
    expected = changed(deque([1, 2, 3]), change)
    assert changed(AnyLength([1, 2, 3]), change) == expected


@pytest.mark.parametrize("change", SHRINKS.values(), ids=SHRINKS)
def test_fixed_length_cannot_shrink(change: Change) -> None:
    window = Window([1, 2, 3])
    with pytest.raises(LengthError):
        change(window)
    assert list(window) == [1, 2, 3]


@pytest.mark.parametrize("change", WRONG_ITEMS.values(), ids=WRONG_ITEMS)
def test_wrong_items(change: Change) -> None:
    recent = Recent([1, 2])
    with pytest.raises(ItemError):
        change(recent)
    assert list(recent) == [1, 2]


def test_builtin_errors() -> None:
    with pytest.raises(IndexError):
        Recent().pop()
    with pytest.raises(IndexError):
        Recent([1, 2, 3]).insert(0, 1)
    with pytest.raises(ValueError):
        Recent([1]).remove(5)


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
def test_copies_keep_the_type(duplicate: Change) -> None:
    new = duplicate(Window([1, 2, 3]))
    assert type(new) is SizedDeque
    assert list(new) == [1, 2, 3] and new.maxlen == 3
    with pytest.raises(LengthError):
        new.pop()


def test_options() -> None:
    with SizedDequeOptions.scoped(validate_length=False):
        assert len(Window([1, 2])) == 2


def test_highest_of_several_lengths() -> None:
    make: Any = SizedDeque[Literal[2, 5], int]
    xs = make([1, 2, 3, 4, 5])
    assert list(xs) == [1, 2, 3, 4, 5]
    assert xs.maxlen == 5
    xs.append(6)
    assert list(xs) == [2, 3, 4, 5, 6]
    with pytest.raises(LengthError):
        make([1, 2]).append(3)

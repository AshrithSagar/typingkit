"""
Stress tests of the item types
=======
Random types, with values that fit them, and the same values with one part replaced by
something that doesn't.
"""
# tests/stress/test_items.py

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, NewType

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from typingkit.checkers import Rules
from typingkit.checkers._backends import Known, make_backend
from typingkit.core import ItemError, SizedDict, SizedFrozenSet, SizedList, SizedTuple

type Number = int
UserId = NewType("UserId", int)


class Wrong:
    """Fits no type but ``Any`` and ``object``."""


# Types, each with a strategy for its values
Case = tuple[Any, st.SearchStrategy[Any]]
LEAVES: list[Case] = [
    (int, st.integers()),
    (str, st.text(max_size=3)),
    (float, st.floats(allow_nan=False) | st.integers()),
    (bool, st.booleans()),
    (None, st.none()),
    (Literal[1, "a"], st.sampled_from([1, "a"])),
    (Number, st.integers()),
    (UserId, st.integers()),
    (Annotated[str, []], st.text(max_size=3)),
]


def _wrap(inner: st.SearchStrategy[Case]) -> st.SearchStrategy[Case]:
    def one(case: Case) -> st.SearchStrategy[Case]:
        tp, values = case
        lists = st.lists(values, min_size=1, max_size=3)
        return st.sampled_from(
            [
                (list[tp], lists),
                (Sequence[tp], lists | lists.map(tuple)),
                (tuple[tp, ...], lists.map(tuple)),
                (
                    dict[str, tp],
                    st.dictionaries(
                        st.text(max_size=2), values, min_size=1, max_size=3
                    ),
                ),
                (
                    Mapping[int, tp],
                    st.dictionaries(st.integers(), values, min_size=1, max_size=3),
                ),
                (tp | None if tp is not None else int | None, values | st.none()),
                (tuple[int, tp], st.tuples(st.integers(), values)),
            ]
        )

    return inner.flatmap(one)


cases = st.recursive(st.sampled_from(LEAVES), _wrap, max_leaves=4)


def spoil(value: Any, draw: Any) -> Any:
    """``value``, with one part of it at any depth replaced by a wrong one."""
    if isinstance(value, dict) and value and draw(st.booleans()):
        key = draw(st.sampled_from(list(value)))
        return {**value, key: spoil(value[key], draw)}
    if isinstance(value, (list, tuple)) and value and draw(st.booleans()):
        index = draw(st.integers(0, len(value) - 1))
        parts = [*value]
        parts[index] = spoil(parts[index], draw)
        return type(value)(parts)
    return Wrong()


@given(st.data(), cases)
def test_items(data: st.DataObject, case: Case) -> None:
    item_type, values = case
    items = data.draw(st.lists(values, min_size=1, max_size=5))
    L: Any = SizedList[int, item_type]
    typed = L(items)
    assert typed == items

    index = data.draw(st.integers(0, len(items) - 1))
    wrong = spoil(items[index], data.draw)
    broken = [*items]
    broken[index] = wrong
    with pytest.raises(ItemError, match=f"Item at index {index}"):
        L(broken)
    with pytest.raises(ItemError):
        SizedTuple[int, item_type](broken)
    with pytest.raises(ItemError):
        SizedDict[int, int, item_type](dict(enumerate(broken)))
    with pytest.raises(ItemError):
        typed[index] = wrong
    assert typed == items


@given(st.data(), cases)
def test_hashable_items(data: st.DataObject, case: Case) -> None:
    item_type, values = case
    items = data.draw(st.lists(values, min_size=1, max_size=4))
    try:
        plain = frozenset(items)
    except TypeError:
        assume(False)
    assert SizedFrozenSet[int, item_type](items) == plain
    with pytest.raises(ItemError):
        SizedFrozenSet[int, item_type]([*items, Wrong()])


@given(st.data(), cases, st.booleans(), st.booleans())
def test_shortcut_agrees_with_the_checker(
    data: st.DataObject, case: Case, int_as_float: bool, bool_as_int: bool
) -> None:
    """What was accepted before is looked up by its type, which must never accept more."""
    tp, values = case
    rules = Rules(int_as_float=int_as_float, bool_as_int=bool_as_int)
    backend = make_backend("builtin", rules)
    assert backend is not None
    known = Known(tp)

    def is_accepted(value: Any) -> bool:
        try:
            backend.check(value, tp)
        except backend.refusals:
            return False
        return True

    others = st.one_of([strategy for _, strategy in LEAVES] + [values])
    seen = data.draw(st.lists(others, max_size=4))
    seen += [
        spoil(value, data.draw) for value in data.draw(st.lists(values, max_size=3))
    ]
    for value in seen:
        assert not (value in known and not is_accepted(value))
        if is_accepted(value):
            known.add(backend.check, value, tp)
    for value in seen:
        assert not (value in known and not is_accepted(value))

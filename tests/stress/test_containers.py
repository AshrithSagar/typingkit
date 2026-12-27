"""
Stress tests of the containers
=======
Random changes to a container, compared to the same ones on the builtin it extends. A
change goes through if the result fits the type. Otherwise it raises, and does nothing.
"""
# tests/stress/test_containers.py

import copy
import pickle
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

from hypothesis import given
from hypothesis import strategies as st

from typingkit.core import (
    AtLeast,
    AtMost,
    Between,
    ItemError,
    LengthError,
    SizedDeque,
    SizedDict,
    SizedList,
    SizedSet,
)

# The lengths that each of these allow, up to more than the tests reach
LENGTHS: list[tuple[Any, range | set[int]]] = [
    (int, range(1000)),
    (Literal[3], {3}),
    (Literal[2, 5], {2, 5}),
    (AtLeast[Literal[2]], range(2, 1000)),
    (AtMost[Literal[4]], range(5)),
    (Between[Literal[1], Literal[3]], range(1, 4)),
]

lengths = st.sampled_from(LENGTHS)
items = st.integers(-3, 3) | st.sampled_from(["a", 1.5, None])
some_items = st.lists(items, max_size=4)
indices = st.integers(-7, 7)
slices = st.builds(
    slice,
    st.none() | indices,
    st.none() | indices,
    st.none() | st.sampled_from([1, 2, -1]),
)

LIST_CHANGES: Any = st.one_of(
    st.tuples(st.just("append"), items),
    st.tuples(st.just("extend"), some_items),
    st.tuples(st.just("insert"), indices, items),
    st.tuples(st.just("pop")),
    st.tuples(st.just("pop"), indices),
    st.tuples(st.just("remove"), items),
    st.tuples(st.just("clear")),
    st.tuples(st.just("reverse")),
    st.tuples(st.just("__setitem__"), indices, items),
    st.tuples(st.just("__setitem__"), slices, some_items),
    st.tuples(st.just("__delitem__"), indices),
    st.tuples(st.just("__delitem__"), slices),
    st.tuples(st.just("__iadd__"), some_items),
    st.tuples(st.just("__imul__"), st.integers(-1, 3)),
)
pairs = st.dictionaries(items, items, max_size=3)
DICT_CHANGES: Any = st.one_of(
    st.tuples(st.just("__setitem__"), items, items),
    st.tuples(st.just("__delitem__"), items),
    st.tuples(st.just("update"), pairs),
    st.tuples(st.just("__ior__"), pairs),
    st.tuples(st.just("setdefault"), items, items),
    st.tuples(st.just("pop"), items),
    st.tuples(st.just("pop"), items, items),
    st.tuples(st.just("popitem")),
    st.tuples(st.just("clear")),
)
SET_CHANGES: Any = st.one_of(
    *(st.tuples(st.just(name), items) for name in ("add", "discard", "remove")),
    st.tuples(st.just("clear")),
    *(
        st.tuples(st.just(name), st.sets(items, max_size=4))
        for name in (
            "update",
            "intersection_update",
            "difference_update",
            "symmetric_difference_update",
            "__ior__",
            "__iand__",
            "__isub__",
            "__ixor__",
        )
    ),
)
DEQUE_CHANGES: Any = st.one_of(
    st.tuples(st.just("append"), items),
    st.tuples(st.just("appendleft"), items),
    st.tuples(st.just("extend"), some_items),
    st.tuples(st.just("extendleft"), some_items),
    st.tuples(st.just("insert"), indices, items),
    st.tuples(st.just("pop")),
    st.tuples(st.just("popleft")),
    st.tuples(st.just("remove"), items),
    st.tuples(st.just("clear")),
    st.tuples(st.just("rotate"), indices),
    st.tuples(st.just("reverse")),
    st.tuples(st.just("__setitem__"), indices, items),
    st.tuples(st.just("__delitem__"), indices),
    st.tuples(st.just("__iadd__"), some_items),
    st.tuples(st.just("__imul__"), st.integers(-1, 3)),
)


def attempt(target: Any, change: tuple[Any, ...]) -> Any:
    name, *args = change
    try:
        return getattr(target, name)(*args)
    except Exception as error:
        return error


def run(
    make: Any,
    plain: Any,
    changes: list[tuple[Any, ...]],
    fits: Callable[[Any], bool],
) -> None:
    """Make the changes to a container and to a builtin, which has to stay the same."""
    typed = make(plain)
    for change in changes:
        after = copy.copy(plain)
        expected = attempt(after, change)
        actual = attempt(typed, change)
        if isinstance(actual, (LengthError, ItemError)):
            # A full deque may drop a wrong item right away, which is refused too
            has_wrong_item = isinstance(actual, ItemError) and isinstance(plain, deque)
            assert has_wrong_item or not fits(after), f"{change} on {plain} was refused"
        else:
            assert type(actual) is type(expected) or actual is typed, change
            assert fits(after), f"{change} on {plain} was accepted"
            plain = after
        assert typed == plain and type(typed) is not type(plain)
    for again in (
        copy.copy(typed),
        copy.deepcopy(typed),
        pickle.loads(pickle.dumps(typed)),
    ):
        assert again == plain and type(again) is type(typed)


@given(lengths, st.data(), st.lists(LIST_CHANGES, max_size=12))
def test_list(length: Any, data: st.DataObject, changes: Any) -> None:
    annotation, allowed = length
    size = data.draw(st.sampled_from([n for n in range(7) if n in allowed]))
    start = data.draw(st.lists(st.integers(-3, 3), min_size=size, max_size=size))
    run(
        SizedList[annotation, int],
        start,
        changes,
        lambda xs: len(xs) in allowed and all(isinstance(x, int) for x in xs),
    )


@given(lengths, st.data(), st.lists(DICT_CHANGES, max_size=12))
def test_dict(length: Any, data: st.DataObject, changes: Any) -> None:
    annotation, allowed = length
    size = data.draw(st.sampled_from([n for n in range(6) if n in allowed]))
    start = data.draw(
        st.dictionaries(st.integers(-3, 3), st.integers(), min_size=size, max_size=size)
    )
    run(
        SizedDict[annotation, int, int],
        start,
        changes,
        lambda d: (
            len(d) in allowed
            and all(isinstance(x, int) for pair in d.items() for x in pair)
        ),
    )


@given(lengths, st.data(), st.lists(SET_CHANGES, max_size=12))
def test_set(length: Any, data: st.DataObject, changes: Any) -> None:
    annotation, allowed = length
    size = data.draw(st.sampled_from([n for n in range(6) if n in allowed]))
    start = data.draw(st.sets(st.integers(-3, 3), min_size=size, max_size=size))
    run(
        SizedSet[annotation, int],
        start,
        changes,
        lambda s: len(s) in allowed and all(isinstance(x, int) for x in s),
    )


@given(lengths, st.data(), st.lists(DEQUE_CHANGES, max_size=12))
def test_deque(length: Any, data: st.DataObject, changes: Any) -> None:
    annotation, allowed = length
    size = data.draw(st.sampled_from([n for n in range(7) if n in allowed]))
    start = data.draw(st.lists(st.integers(-3, 3), min_size=size, max_size=size))
    # One with a highest length drops items when full, like deque(maxlen=...)
    highest = max(allowed)
    run(
        SizedDeque[annotation, int],
        deque(start, highest if highest < 100 else None),
        changes,
        lambda xs: len(xs) in allowed and all(isinstance(x, int) for x in xs),
    )

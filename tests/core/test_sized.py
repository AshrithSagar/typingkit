"""
Tests of what the ``Sized`` containers have in common
=======
Which lengths and items they accept when made. What only one of them does is in the file of
that one, and changes to a list or dict are in ``test_changes.py``.
"""
# tests/core/test_sized.py

# Types are used as values here
# mypy: disable-error-code="misc, valid-type"

from typing import Any, Literal, Union

import pytest
from typing_extensions import TypeVar, get_protocol_members

from typingkit.core import (
    AtLeast,
    AtMost,
    Between,
    ItemError,
    LengthError,
    RuntimeOptions,
    SizedDeque,
    SizedDict,
    SizedFrozenDict,
    SizedFrozenSet,
    SizedList,
    SizedMapping,
    SizedSequence,
    SizedSet,
    SizedTuple,
)

T = TypeVar("T")
N = TypeVar("N", bound=int)
Two = TypeVar("Two", bound=int, default=Literal[2])
IntByDefault = TypeVar("IntByDefault", default=int)

SEQUENCES: list[Any] = [SizedList, SizedTuple, SizedDeque]
SETS: list[Any] = [SizedSet, SizedFrozenSet]
MAPPINGS: list[Any] = [SizedDict, SizedFrozenDict]
CONTAINERS = [*SEQUENCES, *SETS, *MAPPINGS]


def of(container: Any, length: Any, item: Any = None) -> Any:
    """The type with ``length``, and ``item`` for its items or values if given."""
    if item is None:
        return container[length]
    return container[length, *([Any] if container in MAPPINGS else []), item]


def filled(tp: Any, count: int) -> Any:
    """One of type ``tp``, made from as many different items."""
    make = getattr(tp, "fromkeys", tp)
    return make(range(count))


@pytest.mark.parametrize("container", CONTAINERS)
class TestLengths:
    @pytest.mark.parametrize(
        ("length", "good", "bad", "text"),
        [
            (Literal[0], [0], [1], "0"),
            (Literal[2], [2], [0, 1, 3], "2"),
            (Literal[2, 4], [2, 4], [3, 5], "one of {2, 4}"),
            (Literal[1] | Literal[3], [1, 3], [2], "one of {1, 3}"),
            (AtLeast[Literal[2]], [2, 3, 9], [0, 1], "at least 2"),
            (AtMost[Literal[2]], [0, 1, 2], [3, 9], "at most 2"),
            (Between[Literal[2], Literal[4]], [2, 3, 4], [1, 5], "2 to 4"),
            (Between[Literal[2], Literal[2]], [2], [1, 3], "2"),
            (Literal[0] | AtLeast[Literal[3]], [0, 3, 4], [1, 2], "0 or at least 3"),
            (Two, [2], [3], "2"),
            # These allow any
            (int, [0, 3], [], ""),
            (Any, [0, 3], [], ""),
            (Literal[2] | int, [0, 3], [], ""),
            (N, [0, 3], [], ""),
            (AtLeast, [0, 3], [], ""),
            (AtMost[N], [0, 3], [], ""),
        ],
        ids=str,
    )
    def test_allowed(
        self, container: Any, length: Any, good: list[int], bad: list[int], text: str
    ) -> None:
        for count in good:
            made = filled(of(container, length), count)
            assert type(made) is container
            assert made.length == len(made) == count
        for count in bad:
            with pytest.raises(LengthError, match=f"expected {text}, got {count}"):
                filled(of(container, length), count)

    def test_given_later(self, container: Any) -> None:
        for alias in (of(container, N), of(container, AtLeast[N])):
            assert len(filled(alias[Literal[2]], 2)) == 2
            with pytest.raises(LengthError):
                filled(alias[Literal[2]], 1)

    def test_empty_range(self, container: Any) -> None:
        with pytest.raises(TypeError, match="empty"):
            filled(of(container, Between[Literal[4], Literal[2]]), 3)

    @pytest.mark.parametrize("limit", [Literal[2, 4], AtLeast[Literal[2]]], ids=str)
    def test_limit_that_is_not_one_size(self, container: Any, limit: Any) -> None:
        with pytest.raises(TypeError, match="Expected a single size as a limit"):
            filled(of(container, AtMost[limit]), 3)

    def test_without_type_arguments(self, container: Any) -> None:
        made = filled(container, 3)
        assert type(made) is container and len(made) == 3

    def test_turned_off(self, container: Any) -> None:
        with RuntimeOptions.scoped(validate=False):
            assert len(filled(of(container, Literal[2]), 1)) == 1


@pytest.mark.parametrize("container", [*SEQUENCES, *MAPPINGS])
def test_protocols(container: Any) -> None:
    protocol = SizedMapping if container in MAPPINGS else SizedSequence
    # A tuple has no ``__reversed__``, though ``reversed`` takes it
    for member in get_protocol_members(protocol) - {"__reversed__"}:
        assert hasattr(container, member)


def test_limits_are_not_values() -> None:
    limit: Any = AtMost
    with pytest.raises(TypeError):
        limit(3)


class TestItems:
    @pytest.mark.parametrize(
        ("item_type", "good", "bad"),
        [
            (int, [1, True], ["a", 1.5]),
            (float, [1, 2.5], [1j]),
            (complex, [1, 2.5, 3 + 4j], ["a"]),
            (int | str, [1, "a"], [1.5]),
            (Union[int, str], [1, "a"], [1.5]),  # noqa: UP007
            (int | None, [1, None], ["a"]),
            (float | str, [1, 1.5, "a"], [None]),
            (list[int] | int, [[1], 1], ["a"]),
            (int | Any, [1, "a"], []),
            (None, [None], [1]),
            (Literal[1, 2], [1, 2], [3]),
            (Literal[1], [1], [True]),
            (Literal["a"] | int, ["a", 1], ["b"]),
            (T, [1, "a"], []),
            (int | T, [1, "a"], []),
            (IntByDefault, [1], ["a"]),
        ],
        ids=str,
    )
    def test_item_types(self, item_type: Any, good: list[Any], bad: list[Any]) -> None:
        List: Any = SizedList[int, item_type]
        assert List(good) == good
        for item in bad:
            with pytest.raises(ItemError, match="Item at index 0"):
                List([item])

    @pytest.mark.parametrize("container", CONTAINERS)
    def test_of_every_container(self, container: Any) -> None:
        tp = of(container, int, int)
        if container in MAPPINGS:
            assert tp(a=1) == {"a": 1}
            with pytest.raises(ItemError, match="Value of key 'b'.* 'int', got 'str'"):
                tp(a=1, b="x")
            return
        assert list(tp([1, 2])) == [1, 2]
        where = "Item 'x'" if container in SETS else "Item at index 1"
        with pytest.raises(ItemError, match=f"{where}: expected 'int', got 'str'"):
            tp([1, "x"])

    @pytest.mark.parametrize("container", MAPPINGS)
    def test_keys(self, container: Any) -> None:
        with pytest.raises(ItemError, match="Key 1: expected 'str', got 'int'"):
            container[int, str, int]({1: 1})

    def test_error_names_a_type_that_is_no_class(self) -> None:
        with pytest.raises(ItemError, match=r"Literal\[1, 2\]"):
            of(SizedList, int, Literal[1, 2])([3])

    @pytest.mark.parametrize("container", CONTAINERS)
    def test_that_are_containers(self, container: Any) -> None:
        tp = of(container, int, SizedTuple[Literal[2], int])

        def make(*items: Any) -> Any:
            return (
                tp(a=SizedTuple(items))
                if container in MAPPINGS
                else tp([SizedTuple(items)])
            )

        assert len(make(1, 2)) == 1
        with pytest.raises(LengthError):
            make(1)


@pytest.mark.parametrize("container", [SizedList, SizedTuple])
class TestFull:
    def test_valid(self, container: Any) -> None:
        assert list(container[Literal[3], int].full(3, 0)) == [0, 0, 0]
        assert list(container.full(3, lambda i: i * i)) == [0, 1, 4]

    def test_items_are_not_shared(self, container: Any) -> None:
        first, second = container.full(2, [])
        assert first == second and first is not second

    def test_is_checked(self, container: Any) -> None:
        alias = container[Literal[3], int]
        with pytest.raises(LengthError):
            alias.full(5, 0)
        with pytest.raises(ItemError):
            alias.full(3, "x")
        with RuntimeOptions.scoped(validate=False):
            assert len(alias.full(5, "x")) == 5


class TestFullDict:
    Pair: Any = SizedDict[Literal[2], str, int]

    def test_keys(self) -> None:
        assert self.Pair.full("ab", 0) == {"a": 0, "b": 0}
        assert SizedDict.full("ab", ord, length=2) == {"a": 97, "b": 98}
        with pytest.raises(LengthError):
            self.Pair.full("abc", 0)
        with pytest.raises(LengthError, match="Expected 3 keys, got 2"):
            self.Pair.full("ab", 0, length=3)

    def test_values_are_not_shared(self) -> None:
        made: Any = SizedDict.full("ab", [])
        assert made["a"] == made["b"] and made["a"] is not made["b"]

    def test_function_that_makes_the_keys(self) -> None:
        assert self.Pair.full("ab".__getitem__, 0, length=2) == {"a": 0, "b": 0}
        with pytest.raises(TypeError, match="Length must be provided"):
            self.Pair.full(str, 0)

    def test_negative_length(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            self.Pair.full(str, 0, length=-1)

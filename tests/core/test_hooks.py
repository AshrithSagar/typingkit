"""
Hook tests
=======
What ``RuntimeGeneric`` calls when an object is made, with which alias, and how it passes
type arguments on to the objects inside.
"""
# tests/core/test_hooks.py

# mypy: disable-error-code="misc, valid-type"
# pyright: reportPrivateUsage = false

from collections.abc import Iterable
from dataclasses import dataclass, field
from types import GenericAlias
from typing import Any, Literal, get_args

import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
)
from typingkit.core.generics import _substitute, propagate_runtime

T = TypeVar("T", default=Any)
U = TypeVar("U", default=Any)
N = TypeVar("N", bound=int, default=int)


class Traced(RuntimeGeneric[T]):
    """Keeps the type arguments that it was checked against."""

    def __init__(self) -> None:
        self.seen = list[Any]()

    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        self.seen.append(*get_args(alias))


class SubTraced(Traced[T]): ...


class TestChecks:
    def test_once_per_object(self) -> None:
        alias: Any = Traced[int]
        traced = alias()
        assert traced.seen == [int]
        traced.__runtime_generic_post_init__(alias)
        assert traced.seen == [int]

    def test_calls_do_not_affect_each_other(self) -> None:
        alias = Traced[int]
        assert (alias().seen, Traced[str]().seen, alias().seen) == ([int], [str], [int])

    def test_again_when_the_guard_is_reset(self) -> None:
        traced = SubTraced[int]()
        assert traced._runtime_validated is True
        traced._runtime_validated = False
        alias: Any = Traced[str]
        traced.__runtime_generic_post_init__(alias)
        assert traced.seen == [int, str]

    def test_not_without_type_arguments(self) -> None:
        traced: Any = Traced()
        assert traced.seen == []
        assert traced._runtime_validated is False

    def test_not_when_turned_off(self) -> None:
        class Loose(Traced[T], options=RuntimeOptions(validate=False)): ...

        assert Loose[int]().seen == []
        with RuntimeOptions.scoped(validate=False):
            assert Traced[int]().seen == []
        assert Traced[int]().seen == [int]

    def test_nothing_is_called_when_turned_off(self) -> None:
        class Loose(RuntimeGeneric[T], options=RuntimeOptions(validate=False)):
            def __init__(self, value: Any) -> None:
                self.value = value

            def __runtime_generic_post_init__(self, alias: GenericAlias) -> None:
                raise AssertionError

        loose = Loose[int](42)
        assert type(loose) is Loose and loose.value == 42

    def test_again_after_one_that_failed(self) -> None:
        inner = SizedList([1])
        item: Any = SizedList[Literal[2], int]
        for _ in range(2):
            with pytest.raises(LengthError):
                SizedList[int, item]([inner])

    def test_objects_made_in_the_constructor(self) -> None:
        class Outer(Traced[T]):
            def __init__(self) -> None:
                super().__init__()
                self.inner = Traced[str]()

        outer = Outer[int]()
        assert (outer.seen, outer.inner.seen) == ([int], [str])


class Node(Traced[T]):
    """Has children, of the same type argument."""

    def __init__(self, *children: Any) -> None:
        super().__init__()
        self.children = children

    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        for child in self.children:
            yield child, _substitute(Node[T], mapping)


class TestChildren:
    def test_are_checked_too(self) -> None:
        leaf: Any = Node()
        node: Any = Node(leaf)
        Node[int](node)
        assert node.seen == leaf.seen == [int]

    def test_only_the_first_time(self) -> None:
        leaf: Any = Node()
        Node[int](leaf, leaf)
        Node[str](leaf)
        assert leaf.seen == [int]

    def test_that_are_not_generic(self) -> None:
        Node[int](42, None, "a")

    def test_many(self) -> None:
        leaves: Any = [Node() for _ in range(500)]
        Node[int](*leaves)
        assert all(leaf.seen == [int] for leaf in leaves)

    def test_not_when_turned_off(self) -> None:
        class Alone(Node[T], options=RuntimeOptions(propagate=False)): ...

        leaf: Any = Node()
        assert Alone[int](leaf).seen == [int]
        assert leaf.seen == []

    def test_propagate_runtime(self) -> None:
        leaf: Any = Node()
        propagate_runtime(leaf, Node[int])
        assert leaf.seen == [int]
        for value in (42, "a", None):
            propagate_runtime(value, type(value))  # Does nothing


class TestDataclasses:
    """Fields with a ``RuntimeGeneric`` are its children."""

    def test_fields(self) -> None:
        @dataclass
        class Inner(RuntimeGeneric[T]):
            traced: Traced[T]

        @dataclass
        class Outer(RuntimeGeneric[T, U]):
            inner: Inner[U]
            maybe: T | None = None
            items: list[T] = field(default_factory=list)

        inner: Any = Inner(Traced())
        outer = Outer[int, str](inner)
        assert (outer.maybe, outer.items) == (None, [])
        assert inner.traced.seen == [str]

    def test_frozen(self) -> None:
        @dataclass(frozen=True)
        class Frozen(RuntimeGeneric[N]):
            items: SizedList[N, int]

        frozen: Any = Frozen
        assert frozen[Literal[1]](SizedList([1])).items == [1]
        with pytest.raises(LengthError):
            frozen[Literal[2]](SizedList([1]))


class PlainInner(RuntimeGeneric[T]):
    items: SizedList[int, T]

    def __init__(self, items: Any) -> None:
        self.items = items


@dataclass
class DataclassInner(RuntimeGeneric[T]):
    items: "SizedList[int, T]"  # As a string, so that no Python version reads it early


@pytest.mark.parametrize("cls", [PlainInner, DataclassInner])
def test_annotations_first_read_inside_another_object(cls: Any) -> None:
    """The type arguments of the outer one must not end up in them."""

    @dataclass
    class Outer(RuntimeGeneric[T, U]):
        inner: cls[U]

    Outer[int, str](cls(SizedList(["a"])))
    with pytest.raises(ItemError):
        Outer[int, str](cls(SizedList([1])))


class TestClassmethods:
    """Those that make an object check it as well, when called on an alias."""

    class Made(Traced[T]):
        @classmethod
        def make(cls) -> Any:
            """Make one."""
            assert isinstance(cls, type)  # The class itself, not the alias
            return cls()

        @classmethod
        def name(cls) -> str:
            return cls.__name__

        @staticmethod
        def static() -> int:
            return 1

    def test_result_is_checked(self) -> None:
        assert self.Made[int].make().seen == [int]
        assert self.Made.make().seen == []

    def test_not_when_turned_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            assert self.Made[int].make().seen == []

    def test_other_results(self) -> None:
        assert self.Made[int].name() == "Made"
        assert self.Made[int].static() == 1

    def test_documentation(self) -> None:
        assert self.Made[int].make.__doc__ == "Make one."

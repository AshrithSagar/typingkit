"""
Bare call tests
=======
A class that gives type arguments to the one it extends is checked against them, also when
it is called without type arguments of its own.
"""
# tests/core/test_bare_calls.py

import copy
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedDataclass,
    SizedDict,
    SizedFrozenDict,
    SizedFrozenSet,
    SizedList,
    SizedTuple,
    get_runtime_args,
)
from typingkit.numpy import DimensionError, DTypeError, RankError, TypedNDArray

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
T = TypeVar("T")
F64 = np.dtype[np.float64]


class Point(TypedNDArray[tuple[Literal[3]], F64]): ...


class Vector(TypedNDArray[tuple[N], F64]): ...


class Pair(SizedList[Literal[2], int]): ...


class Names(SizedList[N, str]): ...


class Doubles(SizedTuple[Literal[2], int]): ...


class Settings(SizedDict[Literal[1], str, int]): ...


class Frozen(SizedFrozenDict[Literal[1], str, int]): ...


class Tags(SizedFrozenSet[Literal[1], str]): ...


class TestArrays:
    def test_checked(self) -> None:
        assert type(Point(np.ones(3))) is Point
        with pytest.raises(DimensionError):
            Point(np.ones(4))
        with pytest.raises(DTypeError):
            Point(np.ones(3, int))

    def test_own_typevars_are_unbound(self) -> None:
        Vector(np.ones(3))
        Vector(np.ones(4))
        with pytest.raises(RankError):
            Vector(np.ones((2, 2)))
        with pytest.raises(DimensionError):
            Vector[Literal[3]](np.ones(4))

    def test_only_when_made(self) -> None:
        point = Point(np.ones(3))
        assert point[:2].shape == (2,)
        assert (point + np.ones((2, 1))).shape == (2, 3)
        assert np.ones(4).view(Point).shape == (4,)
        assert type(pickle.loads(pickle.dumps(point))) is Point
        assert type(copy.deepcopy(point)) is Point

    def test_constructor_arguments(self) -> None:
        assert Point([1, 2, 3], dtype=np.float64, copy=True).shape == (3,)
        with pytest.raises(TypeError):
            Point()  # type: ignore[call-overload]


class TestContainers:
    @pytest.mark.parametrize(
        ("make", "good", "bad"),
        [
            (Pair, [1, 2], [1]),
            (Doubles, (1, 2), (1,)),
            (Settings, {"a": 1}, {}),
            (Frozen, {"a": 1}, {}),
            (Tags, {"a"}, {"a", "b"}),
        ],
    )
    def test_checked(self, make: Callable[[Any], Any], good: Any, bad: Any) -> None:
        assert type(make(good)) is make
        with pytest.raises(LengthError):
            make(bad)

    def test_items(self) -> None:
        Names(["a", "b"])
        with pytest.raises(ItemError):
            Names([1])  # type: ignore[list-item]

    def test_changes(self) -> None:
        pair: Any = Pair([1, 2])
        pair[0] = 3
        with pytest.raises(LengthError):
            pair.append(3)
        with pytest.raises(ItemError):
            pair[0] = "a"

    def test_classmethods(self) -> None:
        make: Any = Pair
        assert make.full(2, 0) == [0, 0]
        with pytest.raises(LengthError):
            make.full(3, 0)

    def test_without_type_arguments_nothing_is_checked(self) -> None:
        class Anything(SizedList):  # type: ignore[type-arg]
            ...

        anything: Any = Anything([1, "a"])
        anything.append(None)
        SizedList([1, "a"]).append(None)


class Curve(RuntimeGeneric[N, M]):
    def __init__(self, points: Any, *, closed: bool = False) -> None:
        self.points = TypedNDArray[tuple[N, M]](points)
        self.closed = closed


class Curve2D(Curve[N, Literal[2]]): ...


class NamedCurve(Curve2D[N]):
    def __init__(self, name: str, points: Any) -> None:
        super().__init__(points)
        self.name = name
        self.init_ran_once = not hasattr(self, "init_ran_once")


class TestClasses:
    def test_typevars_in_the_constructor(self) -> None:
        assert Curve2D(np.ones((5, 2)), closed=True).closed
        with pytest.raises(DimensionError):
            Curve2D(np.ones((5, 3)))
        Curve(np.ones((5, 3)))  # Nothing is fixed here

    def test_further_subclass(self) -> None:
        curve = NamedCurve("a", np.ones((5, 2)))
        assert (curve.name, curve.init_ran_once) == ("a", True)
        with pytest.raises(DimensionError):
            NamedCurve("a", np.ones((5, 3)))
        with pytest.raises(DimensionError):
            NamedCurve[Literal[4]]("a", np.ones((5, 2)))

    def test_checked_once_after_the_constructor(self) -> None:
        seen: list[Any] = []

        class Box(RuntimeGeneric[T]):
            def __init__(self, value: Any) -> None:
                self.value = value

            def __runtime_generic_validate__(self, alias: Any) -> None:
                seen.append((get_runtime_args(alias), self.value))

        class IntBox(Box[int]): ...

        class LoudBox(IntBox):
            def __init__(self, value: Any) -> None:
                super().__init__(value)
                self.value *= 2

        LoudBox(1)
        assert seen == [((int,), 2)]

    def test_made_in_its_own_constructor(self) -> None:
        class Tree(RuntimeGeneric[T, N]):
            def __init__(self, items: Any, child: Any = None) -> None:
                self.items = SizedList[N, int](items)
                self.child = child and type(self)(child)

        class Binary(Tree[T, Literal[2]]): ...

        Binary([1, 2], [3, 4])
        for make in (Binary, Binary[int]):
            with pytest.raises(LengthError):
                make([1, 2], [3])

    def test_wrong_arguments(self) -> None:
        class Empty(RuntimeGeneric[T]): ...

        class IntEmpty(Empty[int]): ...

        IntEmpty()
        with pytest.raises(TypeError):
            IntEmpty(1)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            Curve2D()  # type: ignore[call-arg]

    def test_error_in_the_constructor(self) -> None:
        class Fails(RuntimeGeneric[T]):
            def __init__(self) -> None:
                raise KeyError

        class IntFails(Fails[int]): ...

        for _ in range(2):
            with pytest.raises(KeyError):
                IntFails()
        Curve2D(np.ones((5, 2)))


@dataclass
class Labelled(RuntimeGeneric[N]):
    labels: SizedList[N, str]
    note: list[str] = field(default_factory=list)


class TestDataclasses:
    def test_not_decorated_again(self) -> None:
        class Two(Labelled[Literal[2]]): ...

        Two(SizedList(["a", "b"]))
        with pytest.raises(LengthError):
            Two(SizedList(["a"]))

    @pytest.mark.parametrize(
        "options", [{}, {"frozen": True}, {"slots": True}], ids=str
    )
    def test_decorated(self, options: dict[str, bool]) -> None:
        @dataclass(**options)  # type: ignore[call-overload, untyped-decorator]
        class Base(RuntimeGeneric[N]):
            labels: SizedList[N, str]

        @dataclass(**options)  # type: ignore[call-overload, untyped-decorator]
        class Two(Base[Literal[2]]):
            extra: int = 0

            def __post_init__(self) -> None:
                calls.append(self.extra)

        calls: list[int] = []
        make: Any = Two
        make(SizedList(["a", "b"]), 5)
        assert calls == [5]
        with pytest.raises(LengthError):
            make(SizedList(["a"]))

    def test_sized_dataclass(self) -> None:
        @dataclass
        class Batch(SizedDataclass[N]):
            a: TypedNDArray[tuple[N]]
            b: TypedNDArray[tuple[N]]

        class Four(Batch[Literal[4]]): ...

        make: Any = Four
        make(np.ones(4), np.ones(4))
        with pytest.raises(DimensionError):
            make(np.ones(3), np.ones(3))
        with pytest.raises(DimensionError):
            make(np.ones(4), np.ones(3))


class TestOptions:
    def test_scoped(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            Point(np.ones(4))
            Pair([1]).append(1)  # type: ignore[misc]
            Curve2D(np.ones((5, 3)))

    def test_class_options(self) -> None:
        class Loose(
            SizedList[Literal[2], int], options=RuntimeOptions(validate=False)
        ): ...

        Loose([1])


def test_classes_with_other_metaclasses() -> None:
    from abc import ABC, abstractmethod

    class Base(ABC, RuntimeGeneric[T]):
        @abstractmethod
        def f(self) -> None: ...

    class Child(Base[int]):
        def f(self) -> None: ...

    Child().f()
    with pytest.raises(TypeError, match="abstract"):
        type("Abstract", (Base,), {})()


def test_name_and_documentation_of_the_constructor() -> None:
    assert NamedCurve.__init__.__qualname__ == "NamedCurve.__init__"

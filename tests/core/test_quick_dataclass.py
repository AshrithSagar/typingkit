"""
Quick ``__init__`` tests
=======
After a few instances, a TypedDataclass gets an ``__init__`` that is written for it. Nobody
should notice, apart from the time that it takes.
"""
# tests/core/test_quick_dataclass.py

# pyright: reportPrivateUsage = false

import copy
import inspect
import pickle
import threading
from collections.abc import Callable
from dataclasses import InitVar, dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AnnotationError,
    ItemError,
    LengthError,
    RuntimeOptions,
    SizedList,
    SizeError,
    TypedDataclass,
    _quick,
)
from typingkit.numpy import RankError, TypedNDArray

N = TypeVar("N", bound=int, default=int)
T = TypeVar("T", default=Any)

ENOUGH = _quick.CALLS_BEFORE + 1


def make_often(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Make so many that code is written. Returns the last one."""
    return [cls(*args, **kwargs) for _ in range(ENOUGH)][-1]


def is_quick(cls: Any) -> bool:
    return cls.__init__.__code__.co_filename == "<typingkit>"


@dataclass
class Point(TypedDataclass):
    """A point."""

    x: int
    y: str = "a"
    z: list[int] = field(default_factory=list[int], kw_only=True)


@dataclass(frozen=True)
class Pair(TypedDataclass[T]):
    left: T
    right: T


def test_what_others_see() -> None:
    before = (
        inspect.signature(Point),
        Point.__init__.__qualname__,
        Point.__init__.__doc__,
    )
    point = make_often(Point, 1)
    assert is_quick(Point)
    after = (
        inspect.signature(Point),
        Point.__init__.__qualname__,
        Point.__init__.__doc__,
    )
    assert before == after
    assert vars(point) == {"x": 1, "y": "a", "z": []}
    assert point == Point(1) and repr(point) == "Point(x=1, y='a', z=[])"
    assert Point(1).z is not Point(1).z
    for made in (copy.copy(point), copy.deepcopy(point), replace(point)):
        assert made == point
    assert pickle.loads(pickle.dumps(point)) == point
    assert replace(point, x=2).x == 2


def test_errors_are_the_same() -> None:
    @dataclass
    class New(TypedDataclass):
        x: int
        y: str = "a"

    def errors() -> list[str]:
        cls: Any = New
        found: list[str] = []
        for args, kwargs in (
            ((), {}),
            ((1, "a", 2), {}),
            ((1,), {"z": 1}),
            ((1,), {"x": 1}),
            (("a",), {}),
            ((1,), {"y": 1}),
        ):
            with pytest.raises(TypeError) as error:
                cls(*args, **kwargs)
            found.append(str(error.value))
        return found

    before = errors()
    make_often(New, 1)
    assert is_quick(New)
    assert errors() == before


def test_default_factory_runs_once() -> None:
    made: list[Any] = []

    def factory() -> Any:
        made.append("a" if len(made) == ENOUGH else 1)
        return made[-1]

    @dataclass
    class New(TypedDataclass):
        x: int = field(default_factory=factory)

    make_often(New)
    with pytest.raises(AnnotationError):  # Which has to be of the same value
        New()
    assert len(made) == ENOUGH + 1


def test_subclasses() -> None:
    make_often(Point, 1)

    @dataclass
    class Child(Point):
        w: int = 0

    class ByHand(Point):
        def __init__(self) -> None:
            super().__init__(1)

    class Plain(Point): ...

    child: Any = Child
    for cls, args in ((Child, (1, "a", 3)), (ByHand, ()), (Plain, (1,))):
        assert type(make_often(cls, *args)) is cls
    with pytest.raises(AnnotationError):
        child(1, "a", "b")
    with pytest.raises(AnnotationError):
        Plain("a")  # type: ignore[arg-type]  # pyright: ignore
    assert not is_quick(ByHand)


def test_subclass_with_post_init() -> None:
    calls: list[Any] = []

    @dataclass
    class New(TypedDataclass):
        x: int

    class Child(New):
        def __post_init__(self) -> None:
            calls.append(self)

    make_often(New, 1)
    assert is_quick(New)
    child = Child(1)
    assert len(calls) == 1 and calls[0] is child


def test_own_init_stays() -> None:
    @dataclass(init=False)
    class New(TypedDataclass):
        x: int

        def __init__(self, value: int) -> None:
            self.x = value + 1
            self.__post_init__()

    assert make_often(New, 1).x == 2
    assert not is_quick(New)


def test_changed_init_stays() -> None:
    calls: list[int] = []

    @dataclass
    class New(TypedDataclass):
        x: int

    original: Any = New.__init__

    def init(self: Any, x: int) -> None:
        calls.append(x)
        original(self, x)

    setattr(New, "__init__", init)
    make_often(New, 1)
    assert len(calls) == ENOUGH


def test_own_post_init() -> None:
    @dataclass
    class New(TypedDataclass):
        x: int
        scale: InitVar[int]
        y: int = field(init=False)
        more: InitVar[int] = field(default=5, kw_only=True)

        def __post_init__(self, scale: int, more: int) -> None:
            self.y = self.x * scale + more
            super().__post_init__()

    make_often(New, 1, 2)
    assert is_quick(New)
    assert New(3, 4).y == 17
    assert New(3, 4, more=0).y == 12
    with pytest.raises(AnnotationError):
        New(1.5, 2)  # type: ignore[arg-type]  # pyright: ignore


def test_post_init_changed_later() -> None:
    @dataclass
    class New(TypedDataclass):
        x: int

    make_often(New, 1)
    calls: list[Any] = []
    setattr(New, "__post_init__", lambda self: calls.append(self))
    made = New(1)
    assert len(calls) == 1 and calls[0] is made


def test_field_without_value() -> None:
    @dataclass
    class New(TypedDataclass):
        x: int
        y: int = field(init=False)

    made = make_often(New, 1)
    assert not hasattr(made, "y")
    made.y = 1
    with pytest.raises(AnnotationError):
        made.y = "a"


def test_property() -> None:
    class Celsius:
        def __get__(self, instance: Any, owner: Any) -> Any:
            return 0 if instance is None else vars(instance)["_x"]

        def __set__(self, instance: Any, value: Any) -> None:
            vars(instance)["_x"] = int(value)

    @dataclass
    class New(TypedDataclass):
        x: int = Celsius()  # type: ignore[assignment]  # pyright: ignore

    made = make_often(New, 3)
    assert made.x == 3 and "x" not in vars(made)


def test_own_setattr() -> None:
    seen: list[str] = []

    @dataclass
    class New(TypedDataclass):
        x: int

        if True:  # Else type checkers would let any attribute be set

            def __setattr__(self, name: str, value: Any) -> None:
                seen.append(name)
                super().__setattr__(name, value)

    make_often(New, 1)
    assert seen == ["x"] * ENOUGH


def test_turned_off() -> None:
    @dataclass
    class New(TypedDataclass):
        x: Any = 0
        y: int = 0

    make_often(New)
    made: Any = New()
    for _ in range(ENOUGH):
        made.y = 1
    with RuntimeOptions.scoped(validate=False):
        wrong: Any = New(1, "a")  # type: ignore[arg-type]  # pyright: ignore
        assert (wrong.x, wrong.y) == (1, "a")
        made.y = "a"
        with RuntimeOptions.scoped(validate=True), pytest.raises(AnnotationError):
            New(1, "a")  # type: ignore[arg-type]  # pyright: ignore
    with pytest.raises(AnnotationError):
        made.y = "b"


def test_type_arguments() -> None:
    pair: Any = Pair
    made = make_often(pair[int], 1, 2)
    assert made.__orig_class__ == pair[int] and made == pair(1, 2)
    with pytest.raises(AnnotationError):
        pair[int](1, "a")
    pair[str]("a", "b")
    with pytest.raises(AnnotationError):
        pair[str](1, 2)
    with RuntimeOptions.scoped(validate=False):
        pair[int](1, "a")


def test_type_arguments_of_a_base() -> None:
    """An instance of a subclass doesn't change what an alias of the base makes."""

    @dataclass
    class Base(TypedDataclass[T]):
        x: T

    @dataclass
    class Child(Base[T]): ...

    @dataclass
    class Outer(TypedDataclass):
        inside: Base[int]

    child: Any = Child
    make_often(child, 1)
    make_often(Outer, child(1))
    base: Any = Base
    assert type(make_often(base[int], 1)) is Base


def test_what_is_inside_gets_type_arguments() -> None:
    @dataclass
    class New(TypedDataclass[N]):
        x: SizedList[N, int]

    new: Any = New
    for _ in range(3 * ENOUGH):
        made = new[Literal[2]](SizedList([1, 2]))
        with pytest.raises(LengthError):
            made.x.append(3)


def test_factory_with_type_arguments() -> None:
    """It may make something of the type arguments, which are only known in there."""

    @dataclass
    class New(TypedDataclass[T]):
        x: list[T] = field(default_factory=lambda: SizedList[Literal[1], T]([1]))  # type: ignore

    new: Any = New
    found: set[str] = set()
    for _ in range(3 * ENOUGH):
        found.add(repr(new[int]().x.__orig_class__))
    assert len(found) == 1 and "int" in found.pop()


def test_sizes() -> None:
    @dataclass
    class Rows(TypedDataclass[N]):
        x: TypedNDArray[tuple[N]]
        y: SizedList[N, int]

    rows: Any = Rows
    x, y = np.zeros(2), SizedList([1, 2])
    for cls in (rows, rows[Literal[2]]):
        made = make_often(cls, x, y)
        assert made.x is x and made.y is y
        with pytest.raises(SizeError):
            cls(x, SizedList([1]))
        with pytest.raises(ItemError):
            cls(x, ["a", "b"])
        for _ in range(ENOUGH):
            made.x = x
        with pytest.raises(RankError):
            made.x = np.zeros((2, 2))


def test_containers_are_accepted_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the types of the items have been seen."""

    class Own: ...  # As what is known of others may be from other tests

    @dataclass
    class New(TypedDataclass[N]):
        x: SizedList[N, Own]
        y: SizedList[N, Own]

    items: Any = SizedList([Own(), Own()])
    make_often(New, items, items)
    New(items, items)
    slowly: Callable[..., Any] = lambda *_: pytest.fail("was checked slowly")
    monkeypatch.setattr(TypedDataclass, "_check_slowly", slowly)
    New(items, items)
    New([Own()], [Own()])  # type: ignore[arg-type]  # pyright: ignore


def test_threads() -> None:
    @dataclass
    class New(TypedDataclass):
        x: int
        y: int

    wrong: list[Any] = []

    def run() -> None:
        for i in range(200):
            made = New(i, -i)
            if (made.x, made.y) != (i, -i):
                wrong.append(made)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong and is_quick(New)

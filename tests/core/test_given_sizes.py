"""
Given size tests
=======
Sizes that an object is made with, as in ``Model[Literal[2]]()``, hold in its methods.
"""
# tests/core/test_given_sizes.py

import asyncio
import copy
import gc
import pickle
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Generic, Literal, Self

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    AtMost,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
    SizeError,
    enforce_types,
)
from typingkit.numpy import DimensionError, TypedNDArray
from typingkit.numpy.dims import Add

N = TypeVar("N", bound=int, default=int)
K = TypeVar("K", bound=int, default=int)
D = TypeVar("D", bound=int, default=Literal[2])
T = TypeVar("T", default=str)

type Two = Literal[2]
at_least: Any = AtLeast
at_most: Any = AtMost
type ListOf[S: int] = SizedList[S, int]


class Methods(Generic[N]):
    @enforce_types
    def fit(self, x: SizedList[N, int]) -> Self:
        return self

    @enforce_types
    def array(self, x: TypedNDArray[tuple[N]]) -> None: ...

    @enforce_types
    def number(self, n: N) -> None: ...

    @enforce_types
    def result(self, n: int) -> SizedList[N, int]:
        return SizedList([0] * n)

    @enforce_types
    def padded(self, x: SizedList[Add[N, Literal[1]], int]) -> None: ...

    @enforce_types
    def inside(self, n: int) -> None:
        TypedNDArray[tuple[N]](np.zeros(n))

    @enforce_types
    async def wait(self, x: SizedList[N, int]) -> None: ...


class Plain(Methods[N], Generic[N]): ...


class Runtime(RuntimeGeneric[N], Methods[N]): ...


class Renamed(Plain[K], Generic[K]): ...


class New[S: int](Methods[S]): ...


@dataclass
class Data(Methods[N], Generic[N]):
    value: int = 0


CLASSES: list[Any] = [Plain, Runtime, Renamed, New, Data]

# Each uses an object with something of a size
USES: dict[str, Callable[[Any, int], Any]] = {
    "container": lambda model, size: model.fit([0] * size),
    "array": lambda model, size: model.array(np.zeros(size)),
    "number": lambda model, size: model.number(size),
    "result": lambda model, size: model.result(size),
    "async": lambda model, size: asyncio.run(model.wait([0] * size)),
    "computed": lambda model, size: model.padded([0] * (size + 1)),
    "array made inside": lambda model, size: model.inside(size),
}
ERRORS = (SizeError, DimensionError)


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("size", [Literal[2], 2, Two], ids=["Literal", "int", "alias"])
def test_single_size(cls: Any, use: str, size: Any) -> None:
    model = cls[size]()
    USES[use](model, 2)
    for wrong in (3, 1):
        for instance in (model, cls[size]()):  # Also before anything has set the size
            with pytest.raises(ERRORS, match="expected"):
                USES[use](instance, wrong)


@pytest.mark.parametrize("use", ["container", "array", "number", "result", "async"])
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize(
    ("sizes", "right", "wrong"),
    [
        (Literal[2, 3], [2, 3], [1, 4]),
        (Literal[2, 4], [2, 4], [3]),
        (at_least[Literal[2]], [2, 9], [1]),
        (at_most[Literal[2]], [0, 2], [3]),
    ],
)
def test_several_sizes(
    cls: Any, use: str, sizes: Any, right: list[int], wrong: list[int]
) -> None:
    for size in right:
        USES[use](cls[sizes](), size)
    for size in wrong:
        with pytest.raises(ERRORS, match="expected"):
            USES[use](cls[sizes](), size)


def test_several_sizes_become_one() -> None:
    cls: Any = Plain
    model = cls[Literal[2, 3]]()
    with pytest.raises(SizeError, match=r"expected one of \{2, 3\}, got 4"):
        model.fit([0] * 4)
    model.fit([0] * 3)
    with pytest.raises(SizeError, match="expected 3"):
        model.fit([0] * 2)


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("size", [int, Any, None], ids=["int", "Any", "not given"])
def test_any_size(cls: Any, size: Any) -> None:
    for length in (1, 5):
        model = cls() if size is None else cls[size]()
        model.number(7)
        model.fit([0] * length)
        with pytest.raises(SizeError, match=f"expected {length}"):
            model.fit([0] * 3)


def test_given_to_a_base() -> None:
    class Some(Methods[Literal[2, 3]]): ...

    class More(Some): ...

    class Large(Renamed[AtLeast[Literal[3]]]): ...

    cases: list[tuple[Any, int]] = [(Some, 3), (More, 2), (Large, 4)]
    for cls, size in cases:
        cls().fit([0] * size)
        cls().number(size)
        with pytest.raises(SizeError):
            cls().fit([0])
        with pytest.raises(SizeError):
            cls().number(1)


def test_each_type_argument() -> None:
    class Pair(RuntimeGeneric[N, K]):
        @enforce_types
        def fit(self, x: SizedList[N, int], y: SizedList[K, int]) -> None: ...

    class Same(Pair[N, N], Generic[N]): ...

    pair: Any = Pair
    same: Any = Same
    pair[Literal[2], int]().fit([1, 2], [1] * 7)
    pair[int, Literal[2]]().fit([1] * 7, [1, 2])
    with pytest.raises(SizeError, match="`y`"):
        pair[int, Literal[2]]().fit([1, 2], [1] * 7)
    same[Literal[2]]().fit([1, 2], [1, 2])
    with pytest.raises(SizeError):
        same[Literal[2]]().fit([1], [1])


class TestDefault:
    """A default is for objects made without type arguments, and not for functions."""

    class Plain(Generic[D]):
        @enforce_types
        def fit(self, x: SizedList[D, int]) -> None: ...

    class Runtime(RuntimeGeneric[D]):
        def __init__(self, x: Any = None) -> None:
            if x is not None:
                self.fit(x)

        @enforce_types
        def fit(self, x: SizedList[D, int]) -> None: ...

    @pytest.mark.parametrize("cls", [Plain, Runtime])
    def test_methods(self, cls: Any) -> None:
        cls[Literal[3]]().fit([0] * 3)
        cls[int]().fit([0] * 3)
        with pytest.raises(SizeError):
            cls[Literal[3]]().fit([0] * 2)

    def test_not_given(self) -> None:
        cls: Any = self.Runtime
        cls().fit([0] * 2)
        with pytest.raises(SizeError):
            cls().fit([0] * 3)

    def test_in_a_constructor(self) -> None:
        cls: Any = self.Runtime
        cls[Literal[3]]([0] * 3)
        with pytest.raises(SizeError):
            cls[Literal[3]]([0] * 2)

    def test_function(self) -> None:
        @enforce_types
        def func(x: SizedList[D, T], y: SizedList[D, T]) -> None: ...

        call: Any = func
        call([1, 2, 3], [1, 2, 3])
        call(["a"], ["b"])
        with pytest.raises(SizeError):
            call([1, 2, 3], [1])

    def test_alias(self) -> None:
        @enforce_types
        def func(x: ListOf[D]) -> None: ...

        call: Any = func
        call([1, 2, 3])


class TestConstructor:
    class Runtime(RuntimeGeneric[N]):
        def __init__(self, x: Any) -> None:
            self.fit(x)

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    class Checked(RuntimeGeneric[N]):
        @enforce_types
        def __init__(self, x: SizedList[N, int]) -> None: ...

    class Plain(Generic[N]):
        @enforce_types
        def __init__(self, x: SizedList[N, int]) -> None: ...

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    @pytest.mark.parametrize("cls", [Runtime, Checked])
    def test_checked(self, cls: Any) -> None:
        cls([1])
        cls[Literal[2]]([1, 2])
        cls[Literal[2, 3]]([1, 2])
        for size in (Literal[2], Literal[2, 3]):
            with pytest.raises(SizeError, match="expected.*got 1"):
                cls[size]([1])

    def test_plain_class_is_checked_later(self) -> None:
        """Python says what it was made with only after ``__init__``."""
        cls: Any = self.Plain
        model = cls[Literal[2]]([1])
        with pytest.raises(SizeError, match="expected 2"):
            model.fit([1])
        cls[Literal[2]]([1, 2]).fit([1, 2])

    def test_same_class_made_inside(self) -> None:
        class Tree(RuntimeGeneric[D]):
            def __init__(self, *sizes: int) -> None:
                self.fit([0] * sizes[0])
                if len(sizes) > 1:
                    cls: Any = Tree
                    self.child = cls(*sizes[1:])

            @enforce_types
            def fit(self, x: Any) -> None:
                self.check(x)

            @enforce_types
            def check(self, x: SizedList[D, int]) -> None: ...

        tree: Any = Tree
        tree[Literal[3]](3, 2)
        tree[Literal[3]](3, 3)


def test_frozen_dataclass() -> None:
    @dataclass(frozen=True)
    class Frozen(RuntimeGeneric[N]):
        value: int = 0

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    cls: Any = Frozen
    cls[Literal[2]]().fit([1, 2])
    with pytest.raises(SizeError):
        cls[Literal[2]]().fit([1])
    # Equal ones have their own sizes
    cls().fit([1])
    cls().fit([1, 2])


def test_module_of_pytorch() -> None:
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module, Generic[N]):  # type: ignore[misc, name-defined]
        @enforce_types
        def forward(self, x: SizedList[N, int]) -> Any:
            return x

    net: Any = Net[Literal[2]]()
    net([1, 2])
    with pytest.raises(SizeError):
        copy.deepcopy(net)([1])


def test_made_by_a_class_method() -> None:
    class Model(RuntimeGeneric[N]):
        @classmethod
        def make(cls) -> Self:
            return cls()

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    model: Any = Model[Literal[2]].make()
    model.fit([1, 2])
    with pytest.raises(SizeError):
        model.fit([1])


def test_made_with_the_type_of_another() -> None:
    class Outer(RuntimeGeneric[N]):
        inner: Runtime[N]

        def __init__(self, inner: Any = None) -> None:
            self.inner = Runtime[N]() if inner is None else inner

    outer: Any = Outer
    for made in (outer[Literal[2]](), outer[Literal[2]](Runtime())):
        made.inner.fit([1, 2])
        with pytest.raises(SizeError):
            made.inner.fit([1])


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copies(cls: Any, duplicate: Callable[[Any], Any]) -> None:
    model = duplicate(cls[Literal[2]]())
    model.fit([1, 2])
    with pytest.raises(SizeError):
        model.fit([1])

    # A size that wasn't given is of the original only
    model = cls()
    model.fit([1])
    duplicate(model).fit([1, 2])


@pytest.mark.parametrize("slots", [(), ("other",)])
def test_without_a_dict(slots: tuple[str, ...]) -> None:
    class Slotted(Generic[N]):
        __slots__ = slots

        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"looked up {name}")

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    cls: Any = Slotted
    cls[Literal[2]]().fit([1])  # Python doesn't keep what it was made with


def test_no_other_attributes_are_looked_up() -> None:
    class Dynamic(Generic[N]):
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"looked up {name}")

        @enforce_types
        def fit(self, x: SizedList[N, int]) -> None: ...

    model: Any = Dynamic()
    model.fit([1])


def test_type_arguments_that_are_not_sizes() -> None:
    class Box(RuntimeGeneric[T, N]):
        @enforce_types
        def put(self, value: Any, x: SizedList[N, int]) -> None: ...

    box: Any = Box
    for tp in (str, None, Literal["a"], list[int], "text"):
        box[tp, Literal[1]]().put("a", [1])
        with pytest.raises(SizeError):
            box[tp, Literal[1]]().put("a", [1, 2])


def test_turned_off() -> None:
    cls: Any = Runtime
    model = cls[Literal[2]]()
    with RuntimeOptions.scoped(validate=False):
        model.fit([1])
        cls[Literal[2]]().fit([1])


@pytest.mark.parametrize("size", [Literal[2], Literal[2, 3]])
def test_refused_call_changes_nothing(size: Any) -> None:
    cls: Any = Plain
    model = cls[size]()
    with pytest.raises(SizeError):
        model.fit([1])
    model.fit([1, 2])


def test_threads() -> None:
    cls: Any = Plain

    def count_accepted(_: int) -> int:
        model = cls[Literal[2, 3]]()

        def is_accepted(size: int) -> bool:
            try:
                model.fit([0] * size)
            except SizeError:
                return False
            return True

        with ThreadPoolExecutor(4) as pool:
            return sum(pool.map(is_accepted, (1, 2, 3, 4)))

    # The first of the two sizes that fit wins
    assert set(map(count_accepted, range(50))) == {1}


def test_objects_are_not_kept_alive() -> None:
    cls: Any = Runtime
    model = cls[Literal[2]]()
    model.fit([1, 2])
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None

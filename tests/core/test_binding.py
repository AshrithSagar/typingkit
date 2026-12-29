"""
Binding tests
=======
How annotations are read for sizes, without needing NumPy.
"""
# tests/core/test_binding.py

import importlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Generic, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    SizedDataclass,
    SizedDict,
    SizedList,
    SizeError,
    _binding,
)
from typingkit.core._binding import Checked, Function, with_checks
from typingkit.numpy import DimensionError, TypedNDArray, enforce_types
from typingkit.numpy._typed import context
from typingkit.numpy.dims import Add

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
T = TypeVar("T", default=Any)
A: Any = TypedNDArray


type Columns[X] = TypedNDArray[tuple[X]] | None  # type: ignore[type-var]


@dataclass
class Table(SizedDataclass[M, N, T]):
    rows: SizedDict[M, str, T]
    columns: Columns[N]
    child: "Table[M, N, T] | None" = None


@dataclass
class Swap(SizedDataclass[M, N]):
    a: SizedList[M, int]
    child: "Swap[N, M] | None" = None


@dataclass
class Ping(SizedDataclass[M, N]):
    pong: "Pong[N, M] | None" = None


@dataclass
class Pong(SizedDataclass[M, N]):
    a: SizedList[M, int]
    ping: "Ping[M, N] | None" = None


class Triple(SizedList[Literal[3], T]): ...


@pytest.mark.parametrize(
    ("annotation", "dims"),
    [
        (SizedList[N, int], (N,)),  # type: ignore[valid-type]
        (Triple[int], (Literal[3],)),
        (Table[Literal[2], N, T], (Literal[2], N)),  # type: ignore[valid-type]
        (Swap[M, N], (M, N)),  # type: ignore[valid-type]
        (Ping[M, N], (M, N)),  # type: ignore[valid-type]
        (A[tuple[M, Add[Literal[1], Literal[2]]]], (M, 3)),  # type: ignore[valid-type]
        (np.ndarray[tuple[N, ...]], (N, ...)),  # type: ignore[valid-type]
    ],
    ids=str,
)
def test_sizes_in_annotations(annotation: Any, dims: tuple[Any, ...]) -> None:
    parsed = Checked(annotation).parsed
    assert parsed is not None
    assert parsed.dims == dims


def run_python(code: str) -> str:
    """What a new Python prints, as this one has imported everything."""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_works_without_numpy() -> None:
    printed = run_python("""
import sys
sys.modules["numpy"] = None
from typing_extensions import TypeVar
from typingkit.core import SizedList, SizeError
from typingkit.core._binding import with_checks

N = TypeVar("N", bound=int)

@with_checks
def f(a: SizedList[N, int], b: SizedList[N, int]) -> None: ...

f([1], [2])
try:
    f([1], [2, 3])
except SizeError as error:
    print(error)
""")
    assert printed == (
        "In f(...), parameter `b` [~N] expected 1 (method-level binding), got 2\n"
    )


def test_plain_arrays_need_no_import_of_typingkit_numpy() -> None:
    printed = run_python("""
import sys
import numpy as np
from typing_extensions import TypeVar
from typingkit.core import SizedList
from typingkit.core._binding import with_checks

N = TypeVar("N", bound=int)

@with_checks
def plain(a: int, b: list[int], c: np.ndarray, d: SizedList[N, int]) -> None: ...

@with_checks
def f(a: np.ndarray[tuple[N]], b: np.ndarray[tuple[N]] | None) -> None: ...

plain(1, [2], np.ones(3), [4])
print("typingkit.numpy" in sys.modules)
f(np.ones(2), np.ones(2))
try:
    f(np.ones(2), np.ones(3))
except Exception as error:
    print(type(error).__name__)
""")
    assert printed == "False\nDimensionError\n"


def test_reader_is_registered_once() -> None:
    before = len(_binding._readers)
    importlib.reload(context)
    assert len(_binding._readers) == before

    @enforce_types
    def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

    f(A(np.ones(2)), A(np.ones(2)))
    with pytest.raises(DimensionError):
        f(A(np.ones(2)), A(np.ones(3)))


class NoNegatives(Function):
    """Refuses negative numbers, after the sizes are checked."""

    def check_arguments(
        self, call: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        super().check_arguments(call, args, kwargs)
        self.refuse(*args)

    def check_result(self, call: Any, result: Any, checked: Any) -> None:
        super().check_result(call, result, checked)
        self.refuse(result)

    def refuse(self, *values: Any) -> None:
        if any(isinstance(value, int) and value < 0 for value in values):
            raise ValueError("negative")


def with_no_negatives(func: Any) -> Any:
    return with_checks(func, lambda func, _: NoNegatives(func))


class Model(RuntimeGeneric[N]):
    @with_no_negatives
    def fit(self, a: SizedList[N, int], number: int) -> int:
        return number - 1


def test_more_checks_after_the_sizes() -> None:
    model: Any = Model()
    with pytest.raises(ValueError, match="negative"):
        model.fit([1], -1)
    with pytest.raises(ValueError, match="negative"):
        Model().fit([1], 0)
    assert model.fit([1, 2], 1) == 0  # The call that failed didn't bind N
    with pytest.raises(SizeError):
        model.fit([1], -1)


# ── Sizes of inherited methods ────────────────────────────────────────────────

K = TypeVar("K", bound=int, default=int)


class Parent(Generic[N]):
    @with_checks
    def fit(self, x: SizedList[N, int]) -> None: ...


class SameName(Parent[N], Generic[N]):
    @with_checks
    def own(self, x: SizedList[N, int]) -> None: ...


class Renamed(Parent[K], Generic[K]):
    @with_checks
    def own(self, x: SizedList[K, int]) -> None: ...

    @with_checks
    def free(self, x: SizedList[N, int]) -> None: ...  # N isn't of this class


class Bare(Parent): ...


class AnySize(Parent[int]): ...


class Two(Parent[Literal[2]]): ...


class DeepTwo(Renamed[Literal[2]]): ...


class Deep(Renamed[N], Generic[N]):
    @with_checks
    def deep(self, x: SizedList[N, int]) -> None: ...


class BareMiddle(Renamed): ...


class New[S: int](Parent[S]):
    @with_checks
    def own(self, x: SizedList[S, int]) -> None: ...


class Runtime(RuntimeGeneric[N]):
    @with_checks
    def fit(self, x: SizedList[N, int]) -> None: ...


class RuntimeChild(Runtime[K]):
    @with_checks
    def own(self, x: SizedList[K, int]) -> None: ...


class Pair(Generic[N, K]):
    @with_checks
    def first(self, x: SizedList[N, int]) -> None: ...

    @with_checks
    def second(self, x: SizedList[K, int]) -> None: ...


class Swapped(Pair[K, N], Generic[N, K]):
    @with_checks
    def own_first(self, x: SizedList[N, int]) -> None: ...


class Left(Parent[N], Generic[N]): ...


class Right(Parent[N], Generic[N]):
    @with_checks
    def right(self, x: SizedList[N, int]) -> None: ...


class Diamond(Left[N], Right[N], Generic[N]): ...


class Overrides(Renamed[N], Generic[N]):
    @with_checks
    def fit(self, x: SizedList[N, int]) -> None:
        super().fit(x)


@pytest.mark.parametrize(
    ("cls", "first", "second"),
    [
        (Parent, "fit", "fit"),
        (SameName, "fit", "own"),
        (Renamed, "fit", "fit"),
        (Renamed, "fit", "own"),
        (Renamed, "own", "fit"),
        (Bare, "fit", "fit"),
        (AnySize, "fit", "fit"),
        (Deep, "deep", "fit"),
        (Deep, "own", "deep"),
        (BareMiddle, "own", "fit"),
        (New, "fit", "own"),
        (Runtime, "fit", "fit"),
        (RuntimeChild, "fit", "own"),
        (Swapped, "own_first", "second"),
        (Diamond, "fit", "right"),
        (Overrides, "fit", "own"),
    ],
)
def test_inherited_sizes_are_kept(cls: Any, first: str, second: str) -> None:
    instance = cls()
    getattr(instance, first)([1])
    with pytest.raises(SizeError, match=r"expected 1 \(class-level"):
        getattr(instance, second)([1, 2])
    getattr(instance, second)([1])
    getattr(cls(), second)([1, 2])  # Another instance has its own


@pytest.mark.parametrize(
    ("cls", "first", "second"),
    [
        (Swapped, "first", "own_first"),
        (Swapped, "first", "second"),
        (Renamed, "fit", "free"),
        (Renamed, "free", "fit"),
        (Renamed, "free", "free"),
    ],
)
def test_other_sizes_are_apart(cls: Any, first: str, second: str) -> None:
    instance = cls()
    getattr(instance, first)([1])
    getattr(instance, second)([1, 2])


@pytest.mark.parametrize("cls", [Two, DeepTwo])
def test_size_given_to_a_base(cls: Any) -> None:
    for _ in range(2):
        with pytest.raises(SizeError, match="expected 2"):
            cls().fit([1])
        cls().fit([1, 2])


def test_inherited_sizes_without_a_module() -> None:
    names: dict[str, Any] = {"with_checks": with_checks, "SizedList": SizedList}
    source = """
class Parent[T: int]:
    @with_checks
    def fit(self, x: SizedList[T, int]): ...
class Child[S: int](Parent[S]): ...
"""
    exec(source, names)
    child = names["Child"]()
    child.fit([1])
    with pytest.raises(SizeError):
        child.fit([1, 2])


def test_refused_call_binds_nothing_in_a_child() -> None:
    class Both(Generic[N]):
        @with_checks
        def fit(self, x: SizedList[N, int], y: SizedList[N, int]) -> None: ...

    class Child(Both[K], Generic[K]): ...

    child: Any = Child()
    with pytest.raises(SizeError):
        child.fit([1], [1, 2])
    child.fit([1, 2], [1, 2])


def test_inherited_sizes_while_the_method_runs() -> None:
    class Maker(Generic[N]):
        @enforce_types
        def fit(self, x: TypedNDArray[tuple[N]]) -> None: ...

        @enforce_types
        def make(self, size: int) -> None:
            TypedNDArray[tuple[N]](np.zeros(size))

        @enforce_types
        def pad(self, size: int) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
            return TypedNDArray(np.zeros(size))

        @enforce_types
        def number(self, size: N) -> None: ...

    class Child(Maker[K], Generic[K]): ...

    child: Any = Child()
    child.fit(np.ones(3))
    child.make(3)
    child.pad(4)
    child.number(3)
    for method in child.make, child.pad:
        with pytest.raises(DimensionError):
            method(5)
    with pytest.raises(SizeError):
        child.number(5)

"""
Enforce types tests
=======
What ``enforce_types`` checks, and what it gives to the checker.
"""
# tests/core/test_enforce_types.py

import asyncio
import contextlib
import gc
import inspect
import sys
import weakref
from collections import deque
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial, wraps
from threading import Barrier
from types import ModuleType
from typing import (
    Annotated,
    Any,
    Generic,
    Literal,
    LiteralString,
    NamedTuple,
    NewType,
    Optional,
    ParamSpec,
    Self,
    TypedDict,
    TypeGuard,
    Union,
    Unpack,
    cast,
)

import numpy as np
import numpy.typing as npt
import pytest
from beartype.roar import BeartypeDecorHintNonpepException
from beartype.vale import Is
from typing_extensions import TypeIs, TypeVar

from typingkit import core
from typingkit.checkers import ConfigError, Rules
from typingkit.core import (
    AnnotationError,
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
    SizeError,
    TypedDataclass,
    _binding,
    _enforce,
    enforce_types,
)
from typingkit.core._plain import PlainTypes, Scope
from typingkit.numpy import DimensionError, RankError, TypedNDArray
from typingkit.numpy._typed._arrays import ArrayCheck, _DTypeT_co, _ShapeT_co
from typingkit.numpy.dims import Add

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
T = TypeVar("T")
Text = TypeVar("Text", bound=str)
Choice = TypeVar("Choice", int, str)
Later = TypeVar("Later", bound="list[Later] | Defined")  # type: ignore[valid-type]
P = ParamSpec("P")

C: Any = core  # Type checkers don't allow TypeVars in some of the values below
ARRAY: Any = np.ndarray | np.generic

Vector = TypedNDArray[tuple[N]]
V: Any = Vector
L: Any = SizedList
A: Any = TypedNDArray

type Numbers = SizedList[N, int]  # type: ignore[valid-type]
type Pair[X] = tuple[X, X]
type JSON = dict[str, JSON] | str
type Tree = list[Tree] | Vector[Literal[2]]  # type: ignore[valid-type]
type Nested = tuple[Nested, Nested] | Vector[N]  # type: ignore[valid-type]
type Growing[X] = dict[str, Growing[list[X]]] | X  # type: ignore[misc]
GROWING: Any = Growing
type Checked = Annotated[Vector[N], "note"]  # type: ignore[valid-type]

UserId = NewType("UserId", int)


class Defined: ...


class Tensor(ArrayCheck[_ShapeT_co, _DTypeT_co]):
    array_type = deque


class Box(RuntimeGeneric[T]): ...


class Movie(TypedDict):
    name: str


SAME: list[Any] = [
    int,
    None,
    Any,
    list[str],
    Literal[3],
    np.ndarray,
    Annotated[int, "note"],
    Annotated[list[int], ["not hashable"]],
    JSON,
    Growing[int],
    UserId,
    Movie,
    LiteralString,
    Callable[..., int],
    Callable[P, int],
    tuple[()],
    tuple[int, *tuple[str, ...]],
    Optional[int],
    Box,
]


def plain_annotation(annotation: Any) -> Any:
    """
    What a checker gets for ``annotation``: the same, but with the plain class of the
    values for each of typingkit's own types, and the bound for each TypeVar.
    """
    return PlainTypes(Scope()).replace(annotation)


@pytest.mark.parametrize("annotation", SAME, ids=str)
def test_plain_annotation_keeps_the_object(annotation: Any) -> None:
    assert plain_annotation(annotation) is annotation


@pytest.mark.parametrize(
    ("annotation", "plain"),
    [
        (C.SizedList[N, int], list),
        (SizedList, list),
        (C.SizedFrozenDict[N, str, int], Mapping),
        (C.SizedSequence[N, int], Any),
        (C.SizedMapping, Any),
        (Box[int], Box),
        (Tensor[Any, Any], deque),
        (TypedNDArray, ARRAY),
        (np.ndarray[tuple[N], np.dtype[np.float64]], np.ndarray),  # type: ignore[type-var, valid-type]
        (npt.NDArray[np.float64], np.ndarray),
        (tuple[V[N], int], tuple[ARRAY, int]),
        (tuple[int, *tuple[V[N], ...]], tuple[int, Unpack[tuple[ARRAY, ...]]]),
        (V[N] | None, ARRAY | None),
        (Annotated[V[N], "note"], Annotated[ARRAY, "note"]),
        (Checked, Annotated[ARRAY, "note"]),
        (N, int),
        (T, Any),
        (Choice, int | str),
        (Text, str),
        (Later, list[Any] | Defined),
        (list[T], list[Any]),  # type: ignore[valid-type]
        (Callable[[V[N]], T], Callable[[np.ndarray], Any]),
        (Callable[P, V[N]], Callable[P, np.ndarray]),
        (type[SizedList], type[list]),
        (Self, Any),
        (cast(Any, P).args, Any),
        (cast(Any, P).kwargs, Any),
        (TypeGuard[int], bool),
        (TypeIs[int], bool),
        (Numbers, list),
        (Pair[Pair[V[N]]], tuple[tuple[ARRAY, ARRAY], tuple[ARRAY, ARRAY]]),
        (Tree, list[Any] | ARRAY),
        (GROWING[V[N]], None),
        (C.AtMost[Literal[3]], int),
        (cast(Any, Add)[N, Literal[1]], int),
    ],
    ids=str,
)
def test_plain_annotation(annotation: Any, plain: Any) -> None:
    result = plain_annotation(annotation)
    if plain is None:  # Too long to write
        assert "Vector" not in str(result) and "TypedNDArray" not in str(result)
    else:
        assert result == plain


def connected(number: int, last: str) -> str:
    """Aliases that all contain each other."""
    names = [f"R{i}" for i in range(number)]
    value = " | ".join(f"list[{name}]" for name in names)
    return "\n".join(f"type {name} = {value} | {last}" for name in names)


@pytest.mark.parametrize(
    ("declared", "annotation"),
    [
        (
            "type R = list[R] | V\ntype A0 = V\n"
            + "\n".join(f"type A{i} = list[A{i - 1}]" for i in range(1, 15)),
            "tuple[R, A14]",
        ),
        (
            "type A0 = V\n"
            + "\n".join(f"type A{i} = tuple[A{i - 1}, A{i - 1}]" for i in range(1, 15)),
            "A14",
        ),
        (connected(6, "V"), "R0"),
        (connected(9, "int"), "R0"),
    ],
    ids=["plain after recursive", "twice each", "connected", "nothing to replace"],
)
def test_many_aliases_take_little_work(
    declared: str, annotation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    names: dict[str, Any] = {"V": V[N]}
    exec(declared, names)
    calls = 0
    replace = PlainTypes.replace

    def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls > 10_000:
            pytest.fail("too much work")
        return replace(self, *args, **kwargs)

    monkeypatch.setattr(PlainTypes, "replace", counted)
    tp = eval(annotation, names)
    assert (plain_annotation(tp) is tp) is ("V" not in declared)


def test_recursion_through_another_alias() -> None:
    """One that only leads back to what is replaced has to be replaced too."""
    names: dict[str, Any] = {"V": V[N], "SizedList": SizedList}
    exec("type A = list[B] | V\ntype B = dict[str, A]\ntype C = tuple[int, C]", names)
    assert plain_annotation(names["A"]) == list[dict[str, Any]] | ARRAY
    assert plain_annotation(names["B"]) == dict[str, list[Any] | ARRAY]
    both = cast(Any, tuple)[names["C"], names["A"]]
    assert plain_annotation(both).__args__[0] is names["C"]


class Greeting: ...


def zeros_of(*shape: int) -> Any:
    return TypedNDArray(np.zeros(shape))


@enforce_types
def greet(name: str, times: int = None) -> str:  # type: ignore[assignment]
    return name if times is None else name * times


wrong: Any = 1


class TestTypes:
    def test_parameters(self) -> None:
        assert greet("a") == "a"  # The default isn't checked
        assert greet("a", times=2) == "aa"
        with pytest.raises(
            AnnotationError,
            match=r"^In greet\(\.\.\.\), parameter `name`: expected 'str', got 'int'$",
        ) as info:
            greet(wrong)
        assert type(info.value.__cause__) is not AnnotationError
        assert isinstance(info.value.__cause__, TypeError)
        with pytest.raises(AnnotationError, match="parameter `times`"):
            greet("a", times=None)  # type: ignore[arg-type]

    def test_wrong_calls_are_those_of_python(self) -> None:
        call: Any = greet
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            call()
        for name in ("a", 1):  # Also if the arguments are wrong too
            with pytest.raises(TypeError, match="takes from 1 to 2 positional") as info:
                call(name, 1, 2)
            assert type(info.value) is TypeError
        with pytest.raises(TypeError, match="multiple values for argument 'name'"):
            call(1, name="a")

        @enforce_types
        def add(a: Vector[N], b: Vector[N]) -> None: ...

        with pytest.raises(TypeError, match="takes 2 positional arguments"):
            add(zeros_of(1), zeros_of(2), zeros_of(3))  # type: ignore[call-arg]

    @pytest.mark.parametrize("extra", [(), (1,)], ids=["refused", "wrong call"])
    def test_errors_do_not_keep_the_arguments(self, extra: tuple[Any, ...]) -> None:
        @enforce_types
        def f(a: Defined, b: int) -> None: ...

        call: Any = f
        value = Defined()
        alive = weakref.ref(value)
        call(value, 1)  # Reads the annotations
        gc.disable()
        try:
            with contextlib.suppress(TypeError):
                call(value, "a", *extra)
            del value
            assert alive() is None
        finally:
            gc.enable()

    def test_result(self) -> None:
        @enforce_types
        def f(value: Any) -> int:
            return value  # type: ignore[no-any-return]

        assert f(1) == 1
        with pytest.raises(AnnotationError, match=r"In f\(\.\.\.\), return value: "):
            f("a")

    def test_unannotated_parameters(self) -> None:
        @enforce_types
        def f(a, b: int):  # type: ignore[no-untyped-def]
            return a, b

        assert f("a", 1) == ("a", 1)
        with pytest.raises(AnnotationError):
            f("a", "b")  # type: ignore[arg-type]

    def test_variadic_parameters(self) -> None:
        @enforce_types
        def f(a: int, /, *args: int, key: int = 0, **kwargs: str) -> None: ...

        f(1, 2, 3, key=4, b="a", a="b")
        with pytest.raises(AnnotationError, match=r"parameter `\*args` item 1"):
            f(1, 2, wrong_text)
        with pytest.raises(AnnotationError, match="parameter `a`"):
            f(1, a=wrong)
        with pytest.raises(AnnotationError, match="parameter `key`"):
            f(1, key=wrong_text)

    def test_unpacked_parameters(self) -> None:
        @enforce_types
        def f(*args: *tuple[Vector[N], N], **kwargs: Unpack[Movie]) -> None: ...

        call: Any = f
        call(zeros_of(2), 2, name="a")
        with pytest.raises(SizeError, match=r"parameter `\*args` item 1"):
            call(zeros_of(2), 3, name="a")
        with pytest.raises(AnnotationError, match=r"parameter `\*args`"):
            call(zeros_of(2), "a", name="a")
        with pytest.raises(AnnotationError, match=r"parameter `\*\*kwargs`"):
            call(zeros_of(2), 2, name=1)

    def test_type_parameters_of_functions(self) -> None:
        @enforce_types
        def f[*Ts, **Q](
            call: Callable[Q, None], *args: *Ts, **kwargs: Any
        ) -> tuple[*Ts]:
            return args

        assert f(print, 1, "a") == (1, "a")

        @enforce_types
        def g(call: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> None: ...

        g(print, 1, sep="")

    def test_async(self) -> None:
        @enforce_types
        async def f(a: Any, b: int = 0) -> int:
            return a  # type: ignore[no-any-return]

        assert inspect.iscoroutinefunction(f)
        assert asyncio.run(f(1)) == 1
        with pytest.raises(AnnotationError, match="return value"):
            asyncio.run(f("a"))
        with pytest.raises(AnnotationError, match="parameter `b`"):
            asyncio.run(f(1, wrong_text))

    def test_method(self) -> None:
        class Greeter:
            @enforce_types
            def greet(self, name: str) -> Self:
                return self

            @classmethod
            @enforce_types
            def make(cls, name: str) -> Self:
                return cls()

        greeter = Greeter.make("a")
        assert greeter.greet("a") is greeter
        with pytest.raises(AnnotationError, match="`name`"):
            greeter.greet(wrong)
        with pytest.raises(AnnotationError, match="`name`"):
            Greeter.make(wrong)

    def test_bound_and_constraints(self) -> None:
        @enforce_types
        def f(a: Text, b: Choice, c: T) -> None: ...

        f("a", 1, object())
        with pytest.raises(AnnotationError, match="`a`"):
            f(wrong, 1, 1)
        with pytest.raises(AnnotationError, match="`b`"):
            f("a", 1.5, 1)  # type: ignore[type-var]

    def test_iterators_are_not_used_up(self) -> None:
        @enforce_types
        def f(a: Iterable[int], b: Iterable[Vector[N]]) -> tuple[Any, Any]:
            return a, b

        a, b = f((n for n in range(3)), (zeros_of(n) for n in range(3)))
        assert list(a) == [0, 1, 2]
        assert len(list(b)) == 3

    def test_wrong_value_for_an_array(self) -> None:
        @enforce_types
        def f(a: Vector[N], b: TypedNDArray | None = None) -> None: ...

        f(zeros_of(2), zeros_of(3))
        with pytest.raises(AnnotationError, match="`a`"):
            f("a")  # type: ignore[arg-type]
        with pytest.raises(AnnotationError, match="`b`"):
            f(zeros_of(2), "a")  # type: ignore[arg-type]

    def test_recursive_alias(self) -> None:
        @enforce_types
        def f(a: JSON) -> None: ...

        f({"a": "b"})
        f({"a": {"b": "c"}})
        with pytest.raises(AnnotationError):
            f({"a": {"b": wrong}})

    @pytest.mark.parametrize(
        ("target", "message"),
        [
            (Greeting, "can't check a class, got 'Greeting'. Decorate its methods"),
            (property(greet), "below @property"),
            (staticmethod(greet), "below @staticmethod"),
            (classmethod(greet), "below @classmethod"),  # type: ignore[arg-type]
            (None, r"got None\. Did you mean enforce_types\(checker=\.\.\.\)\?"),
            ("beartype", "got 'beartype'"),
            (Rules(), "got Rules"),
        ],
    )
    def test_wrong_targets(self, target: Any, message: str) -> None:
        for decorator in (enforce_types, enforce_types(checker="builtin")):
            with pytest.raises(TypeError, match=message):
                decorator(target)

    def test_below_other_decorators(self) -> None:
        class Greeter:
            @property
            @enforce_types
            def name(self) -> str:
                return wrong

            @staticmethod
            @enforce_types
            def static(name: str) -> str:
                return name

            @classmethod
            @enforce_types
            def of_class(cls, name: str) -> str:
                return cls.__name__ + name

        greeter = Greeter()
        assert greeter.static("a") == "a"
        assert greeter.of_class("a") == "Greetera"
        with pytest.raises(AnnotationError):
            _ = greeter.name
        for method in (greeter.static, greeter.of_class):
            with pytest.raises(AnnotationError):
                method(wrong)

    def test_error_shows_a_wrong_literal(self) -> None:
        @enforce_types
        def f(a: Literal["a"], b: int | None = None) -> None: ...

        with pytest.raises(AnnotationError, match=r"Literal\['a'\].*, got 'b'$"):
            f("b")  # type: ignore[arg-type]
        with pytest.raises(AnnotationError, match=r"got \['c'\]$"):
            f("a", ["c"])  # type: ignore[arg-type]


wrong_text: Any = "a"


@enforce_types
def zeros(n: N) -> SizedList[N, int]:
    return SizedList([0] * 3)


@enforce_types
def smaller(a: N, b: N) -> N:  # No container has the size N
    return min(a, b)


class Model(RuntimeGeneric[N]):
    @enforce_types
    def fit(self, a: Vector[N]) -> None: ...

    @enforce_types
    def resize(self, n: N, name: str = "") -> None: ...


class Pool(RuntimeGeneric[N]):
    @enforce_types
    def fit(self, n: N, a: Vector[N] | None = None) -> None: ...

    @enforce_types
    def after(self, a: Vector[N], n: N) -> None: ...

    @enforce_types
    def many(self, n: N, a: list[Vector[N]]) -> None: ...

    @enforce_types
    def shape(self, shape: tuple[N, N], a: Vector[N] | None = None) -> None: ...

    @enforce_types
    def call(
        self, n: N, a: Callable[[Vector[N]], Any], barrier: Barrier | None = None
    ) -> None:
        if barrier is not None:
            barrier.wait(10)  # Until every thread is here
            TypedNDArray[tuple[N]](np.zeros(n))

    @enforce_types
    def make(self, n: N, size: int, inside: int | None = None) -> Vector[N]:
        if inside is not None:
            TypedNDArray[tuple[N]](np.zeros(inside))
        return zeros_of(size)  # type: ignore[no-any-return]

    @enforce_types
    def bind(self, n: N, size: int) -> Vector[N]:
        self.after(zeros_of(size), size)  # type: ignore[arg-type]
        return zeros_of(size)  # type: ignore[no-any-return]


class TestNumbers:
    """An ``int`` annotated with a size has to be that size."""

    def test_int_is_a_size(self) -> None:
        assert zeros(3) == [0, 0, 0]
        with pytest.raises(SizeError, match=r"\[~N\] expected 4 .*, got 3"):
            zeros(4)

    def test_int_is_not_always_a_size(self) -> None:
        assert smaller(1, 2) == 1

    def test_after_the_container(self) -> None:
        @enforce_types
        def f(a: Vector[N], n: N | None, m: Annotated[N, "note"] = 2) -> None: ...  # type: ignore[assignment]

        f(zeros_of(2), 2)
        f(zeros_of(2), np.int64(2))  # type: ignore[arg-type]
        f(zeros_of(2), None)
        for size in (3, np.int64(3)):
            with pytest.raises(SizeError, match="parameter `n`.*expected 2.*got 3$"):
                f(zeros_of(2), size)  # type: ignore[arg-type]
        with pytest.raises(SizeError, match="parameter `m`"):  # The default
            f(zeros_of(3), 3)

    def test_bool_is_no_size(self) -> None:
        @enforce_types
        def f(n: N, a: Vector[N]) -> None: ...

        f(True, zeros_of(3))

    def test_computed_size(self) -> None:
        @enforce_types
        def f(n: N, size: int) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
            return zeros_of(size)  # type: ignore[no-any-return]

        f(2, 3)
        with pytest.raises(DimensionError, match="expected 3, got 2"):
            f(2, 2)

    def test_shape(self) -> None:
        @enforce_types
        def f(shape: tuple[M, N], size: tuple[int, int]) -> TypedNDArray[tuple[M, N]]:
            return zeros_of(*size)  # type: ignore[no-any-return]

        f((2, 3), (2, 3))
        for size in ((2, 2), (3, 3)):
            with pytest.raises(DimensionError):
                f((2, 3), size)

        @enforce_types
        def shape(a: TypedNDArray[tuple[M, N]], result: Any) -> tuple[M, N]:
            return result  # type: ignore[no-any-return]

        shape(zeros_of(2, 3), (2, 3))
        with pytest.raises(SizeError, match="return value item 1"):
            shape(zeros_of(2, 3), (2, 2))

    def test_any_number_of_ints_are_no_sizes(self) -> None:
        @enforce_types
        def f(
            a: Vector[N],
            sizes: list[N],
            pairs: list[tuple[N, N]],
            more: tuple[N, ...],
            *args: N,
            **kwargs: N,
        ) -> None: ...

        f(zeros_of(3), [1, 2], [(1, 2)], (1, 2), 1, 2, b=1, c=2)  # type: ignore[misc]

    def test_what_looks_like_a_shape(self) -> None:
        """A TypeVar in the key of a ``dict`` or in a tuple isn't a size."""

        @enforce_types
        def f(
            x: N,
            y: N,
            a: dict[tuple[N], int],
            b: tuple[N] | Vector[M],
            c: Iterator[tuple[N]],
        ) -> None: ...

        f(1, 2, {}, (3,), iter(()))

    def test_sizes_in_other_types(self) -> None:
        @enforce_types
        def f(n: N, m: N) -> Callable[[Vector[N]], None]:
            return lambda a: None

        f(2, 2)
        with pytest.raises(SizeError):
            f(2, 3)

    def test_size_of_the_instance(self) -> None:
        model: Any = Model()
        model.fit(zeros_of(3))
        model.resize(3)
        with pytest.raises(SizeError, match="class-level"):
            model.resize(4)
        Model[int]().resize(4)

    def test_size_of_the_instance_from_a_container(self) -> None:
        class Named(RuntimeGeneric[N]):
            @enforce_types
            def name(self, names: SizedList[N, str]) -> None: ...

            @enforce_types
            def pick(self, n: N) -> None: ...

        named: Any = Named()
        named.name(["a", "b", "c"])
        named.pick(3)
        with pytest.raises(SizeError, match="class-level"):
            named.pick(4)

    def test_class_without_arrays(self) -> None:
        class Counter(Generic[N]):
            @enforce_types
            def add(self, x: N) -> N:
                return x

        counter: Any = Counter()
        assert counter.add(1) == 1
        assert counter.add(2) == 2

    def test_number_does_not_fix_the_size_of_the_instance(self) -> None:
        model: Any = Model()
        model.resize(3)
        model.fit(zeros_of(4))
        model.resize(4)
        with pytest.raises(SizeError):
            model.resize(3)

    def test_number_next_to_an_array_of_the_class(self) -> None:
        class Pool(RuntimeGeneric[N]):
            @enforce_types
            def fit(self, n: N, a: Vector[N], name: str = "") -> None: ...

        pool: Any = Pool()
        with pytest.raises(AnnotationError):
            pool.fit(3, zeros_of(3), 4)  # Refused, so it binds nothing
        with pytest.raises(DimensionError):
            pool.fit(3, zeros_of(4))
        pool.fit(4, zeros_of(4))
        with pytest.raises(SizeError, match="class-level"):
            pool.fit(3, zeros_of(3))

    @pytest.mark.parametrize(
        ("method", "extra"),
        [("fit", ()), ("many", ([],)), ("call", (print,)), ("shape", ())],
    )
    def test_numbers_last_for_the_call(self, method: str, extra: tuple[Any]) -> None:
        """Only an array or container sets the size of the instance, if there is one."""
        pool: Any = Pool()
        for size in (3, 4):
            number = (size, size) if method == "shape" else size
            getattr(pool, method)(number, *extra)
        pool.fit(5, zeros_of(5))
        with pytest.raises(SizeError):
            getattr(pool, method)((3, 3) if method == "shape" else 3, *extra)

    def test_result_that_does_not_fit_the_number(self) -> None:
        pool: Any = Pool()
        with pytest.raises(DimensionError, match="return value.*expected 4.*got 3"):
            pool.make(4, 3)
        assert pool.make(3, 3).shape == (3,)
        with pytest.raises(SizeError):
            pool.make(4, 4)

    def test_number_after_an_array_of_the_class(self) -> None:
        pool: Any = Pool()
        with pytest.raises(SizeError, match="`n`.*expected 3.*got 4"):
            pool.after(zeros_of(3), 4)
        pool.after(zeros_of(4), 4)

    def test_two_numbers_of_the_class(self) -> None:
        with pytest.raises(SizeError, match=r"item 1 .*expected 3 .*got 4"):
            cast(Any, Pool()).shape((3, 4))

    def test_number_is_in_effect_in_the_method(self) -> None:
        pool: Any = Pool()
        with pytest.raises(DimensionError, match="expected 3, got 4"):
            pool.make(3, 3, inside=4)
        pool.make(3, 3, inside=3)

    def test_instance_bound_while_the_method_runs(self) -> None:
        pool: Any = Pool()
        with pytest.raises(DimensionError):
            pool.bind(3, 4)

    def test_threads_have_their_own_numbers(self) -> None:
        pool: Any = Pool()
        barrier = Barrier(4)
        with ThreadPoolExecutor(4) as threads:
            list(threads.map(lambda n: pool.call(n, lambda a: 0, barrier), range(1, 5)))
        pool.fit(9, zeros_of(9))

    def test_other_typevars_of_the_class(self) -> None:
        class Store(Generic[T]):
            @enforce_types
            def add(self, item: T) -> None: ...

        store = Store[int]()
        store.add(1)
        store.add(2)

    def test_other_members_of_a_union(self) -> None:
        @enforce_types
        def f(a: Vector[N], n: N | Literal[-1] | str) -> None: ...

        f(zeros_of(2), -1)
        f(zeros_of(2), "a")
        f(zeros_of(2), 2)
        with pytest.raises(SizeError):
            f(zeros_of(2), 3)


@dataclass
class Batch(TypedDataclass[N]):
    a: Vector[N]


B: Any = Batch


L2: Any = SizedList[Literal[2], int]
D2: Any = core.SizedDict[Literal[2], str, int]
F2: Any = core.SizedFrozenDict[Literal[2], str, int]
S2: Any = core.SizedSet[Literal[2], int]
T2: Any = core.SizedTuple[Literal[2], int]
type Words = list[str] | str
type Floats = Iterable[float]
type Array = Vector[N]  # type: ignore[valid-type]
Either = TypeVar("Either", bound=SizedList[Literal[2], int] | list[str])

OK = None  # Accepted
BY_CHECKER = AnnotationError  # Refused, but not without a checker
REFUSED: Any = (SizeError, LengthError, ItemError, DimensionError, RankError)

K: Any = N
J: Any = M

# N is 2, from another array
UNIONS: list[tuple[Any, Any, Any]] = [
    # A container of typingkit, or a builtin without sizes in it
    (L2 | list[str], ["a"], OK),
    (L2 | list[str], [1, 2], OK),
    (L2 | list[str], [], OK),
    (L2 | list[str], [1], LengthError),
    (L2 | list[str], [1, "a"], ItemError),
    (L2 | list[str], SizedList([1]), LengthError),
    (L2 | list[str], SizedList(["a"]), OK),  # A list[str] too
    (L2 | list[str], ("a",), BY_CHECKER),
    (L2 | list, ["a"], OK),
    (L2 | Sequence[str], ["a"], OK),
    (L2 | Sequence[str], ("a",), OK),
    (L2 | Sequence[str], [1], LengthError),
    (L2 | Iterable[str], ["a"], OK),
    (L2 | Iterable[str], [1], LengthError),
    (L2 | Any, [1], OK),
    (L2 | None, [1], LengthError),
    (L2 | Words | None, ["a"], OK),
    (L2 | Words | None, "a", OK),
    (L2 | Words | None, None, OK),
    (L2 | Words | None, [1], LengthError),
    (Either, ["a"], OK),
    (Either, [1], LengthError),
    (L[N, int] | list[str], ["a"], OK),
    (L[N, int] | list[str], [1, 2], OK),
    (L[N, int] | list[str], [1], SizeError),
    (L[N, int] | list[int], [1], OK),
    (D2 | dict[str, str], {"a": "b"}, OK),
    (D2 | dict[str, str], {"a": 1}, LengthError),
    (D2 | Mapping[str, str], {"a": "b"}, OK),
    (D2 | Mapping[str, str], {"a": 1}, LengthError),
    (F2 | Mapping[str, str], core.SizedFrozenDict({"a": "b"}), OK),
    (F2 | dict[str, str], core.SizedFrozenDict({"a": 1}), LengthError),
    (F2 | list[str], {"a": 1, "b": 2}, OK),
    (F2 | list[str], {"a": 1}, LengthError),
    (S2 | set[str], {"a"}, OK),
    (S2 | set[str], {1}, LengthError),
    (S2 | Collection[str], {"a"}, OK),
    (T2 | tuple[str], ("a",), OK),
    (T2 | tuple[str], (1,), LengthError),
    (T2 | tuple[str, ...], ("a", "b", "c"), OK),
    # Or one with sizes in it
    (L2 | list[L[N, int]], [L([1, 2])], OK),
    (L2 | list[L[N, int]], [L([1])], SizeError),
    (L2 | list[L[N, int]], [1, 2], OK),
    (L2 | list[L[N, int]], [1], LengthError),
    (L2 | Iterable[V[N]], [zeros_of(2)], OK),
    (L2 | Iterable[V[N]], [zeros_of(3)], DimensionError),
    (L[N, int] | list[L[N, int]], [L([1, 2])], OK),
    (L[N, int] | list[L[N, int]], [L([1])], SizeError),
    (L[N, int] | list[L[N, int]], [1], SizeError),
    (L[N, int] | list[L[N, int]], [], OK),
    (list[V[N]] | list[V[M]], [zeros_of(3)], OK),
    (list[V[N] | None] | list[int], [None, zeros_of(2)], OK),
    (list[V[N] | None] | list[int], [None, zeros_of(3)], DimensionError),
    (list[V[N]] | list[str], ["a"], OK),
    (list[V[N]] | list[str], [zeros_of(3)], DimensionError),
    (list[V[N]] | list[str], [1], BY_CHECKER),
    (D2 | dict[str, L[N, int]], {"a": L([1, 2])}, OK),
    (D2 | dict[str, L[N, int]], {"a": L([1])}, SizeError),
    (D2 | dict[str, L[N, int]], {"a": 1}, LengthError),
    (L2 | L[Literal[3], int], [1, 2, 3], OK),
    (L2 | L[Literal[3], int], [1], LengthError),
    # Tuples
    (tuple[V[N], int] | tuple[str], ("a",), OK),
    (tuple[V[N], int] | tuple[str], (zeros_of(2), 1), OK),
    (tuple[V[N], int] | tuple[str], (zeros_of(3), 1), DimensionError),
    (tuple[V[N], int] | tuple[str], (zeros_of(2),), LengthError),
    (tuple[V[N], int] | tuple[V[M]], (zeros_of(3),), OK),
    (tuple[V[N], int] | tuple[V[M]], (zeros_of(3), 1), DimensionError),
    (tuple[V[N]] | Iterable[V[N]], (zeros_of(2), zeros_of(2)), OK),
    (tuple[V[N]] | Iterable[V[N]], (zeros_of(3), zeros_of(3)), DimensionError),
    (tuple[K, K] | tuple[int, int], (2, 3), OK),
    (tuple[K, K] | tuple[str, str], (2, 3), SizeError),
    # Arrays, whose own type decides if the other is about items
    (V[N] | float, zeros_of(2), OK),
    (V[N] | float, 1.5, OK),
    (V[N] | float, zeros_of(3), DimensionError),
    (V[N] | float, np.float64(1.5), OK),
    (V[N] | list[float], np.float64(1.5), RankError),
    (V[N] | list[float], [1.5], OK),
    (V[N] | list[float], zeros_of(3), DimensionError),
    (V[N] | Iterable[V[N]], zeros_of(2, 2), RankError),
    (V[N] | Iterable[float], zeros_of(3), DimensionError),
    (V[N] | Floats, zeros_of(3), DimensionError),
    (V[N] | Floats, [1.5], OK),
    (V[N] | Iterable[Any], zeros_of(3), OK),
    (V[N] | np.ndarray, zeros_of(3), OK),
    (V[N] | A[tuple[J, K]], zeros_of(2), OK),
    (V[N] | A[tuple[J, K]], zeros_of(3, 2), OK),
    (V[N] | A[tuple[J, K]], zeros_of(3, 3), DimensionError),
    (V[N] | A[tuple[J, K]], zeros_of(1, 1, 2), RankError),
    (V[N] | L2, zeros_of(3), DimensionError),
    (V[N] | L2, [1], LengthError),
    # Dataclasses
    (B[N] | list[str], Batch(zeros_of(2)), OK),
    (B[N] | list[str], Batch(zeros_of(3)), SizeError),
    (B[N] | list[str], ["a"], OK),
    (B[N] | Batch, Batch(zeros_of(3)), OK),
    (B[N] | list[B[N]], [Batch(zeros_of(3))], SizeError),
    # Numbers
    (N | str, 2, OK),
    (N | str, 3, SizeError),
    (N | str, "a", OK),
    (N | Literal[-1], -1, OK),
    (N | Literal[-1], 3, SizeError),
    (N | float, 3, OK),
    (N | M, 3, OK),
    (N | tuple[K, K], 3, SizeError),
    (N | tuple[K, K], (2, 3), SizeError),
    (N | list[K], [3, 4], OK),
    (N | L2, [1], LengthError),
    # If it fits none, one of them says so, whatever the order
    (list[V[N]] | list[L2], [[1]], LengthError),
    (list[L2] | list[V[N]], [[1]], LengthError),
    (dict[str, V[N]] | dict[str, L2], {"a": [1]}, LengthError),
    (dict[str, L2] | dict[str, V[N]], {"a": [1]}, LengthError),
    (tuple[V[N], int] | tuple[L2, int], ([1], 1), LengthError),
    (tuple[L2, int] | tuple[V[N], int], ([1], 1), LengthError),
    (list[V[N]] | list[L[N, int]], [["a"]], ItemError),
    (list[L[N, int]] | list[V[N]], [["a"]], ItemError),
    (list[L2] | list[A[tuple[K, J]]], [zeros_of(2)], RankError),
    (list[A[tuple[K, J]]] | list[L2], [zeros_of(2)], RankError),
    (list[V[N]] | list[L2], ["a"], BY_CHECKER),
    (list[list[V[N]] | list[L2]] | list[V[N]], [[[1]]], LengthError),
    (tuple[V[N], int] | tuple[V[N], str], (zeros_of(2),), LengthError),
    (tuple[V[N], int] | tuple[V[N], str], (zeros_of(2), 1, 1), LengthError),
    # Also if only its own sizes don't fit together
    (list[V[N]] | list[V[M]], [zeros_of(2), zeros_of(3)], DimensionError),
    (tuple[K, K] | tuple[V[N], V[N]], (zeros_of(2), zeros_of(3)), DimensionError),
    (tuple[V[M], V[M]] | tuple[V[M], V[N]], (zeros_of(3), zeros_of(2)), OK),
    (tuple[V[M], V[M]] | tuple[V[M], V[N]], (zeros_of(2), zeros_of(3)), DimensionError),
    (
        tuple[V[M], V[Add[M, Literal[1]]]] | tuple[V[M], V[N]],
        (zeros_of(2), zeros_of(4)),
        DimensionError,
    ),
    # An array isn't an iterable of arrays inside of a container either
    (
        list[V[N] | Iterable[V[N]]] | list[V[N] | Iterable[float]],
        [zeros_of(2, 2)],
        RankError,
    ),
    # The same type twice is only one that can be meant
    (Array | V[N] | float, zeros_of(3), DimensionError),
]


@pytest.mark.parametrize("checker", [None, "builtin"])
@pytest.mark.parametrize(("annotation", "value", "error"), UNIONS, ids=str)
def test_unions(checker: Any, annotation: Any, value: Any, error: Any) -> None:
    """
    A value that fits any type in a union is accepted, and sizes are checked if only one
    can be meant.
    """

    def f(b: Vector[N], a: Any) -> None: ...

    f.__annotations__["a"] = annotation
    f = enforce_types(checker=checker)(f)
    if error is OK or (error is BY_CHECKER and checker is None):
        f(zeros_of(2), value)
    else:
        with pytest.raises(error):
            f(zeros_of(2), value)


@pytest.mark.parametrize("checker", [None, "builtin"])
@pytest.mark.parametrize(("annotation", "value", "error"), UNIONS, ids=str)
def test_order_of_a_union(
    checker: Any, annotation: Any, value: Any, error: Any
) -> None:
    """The order may decide which error it is, but not whether there is one."""
    members = getattr(annotation, "__args__", ())
    test_unions(
        checker,
        Union[tuple(reversed(members))] if members else annotation,
        value,
        error if error in (OK, BY_CHECKER) else REFUSED,
    )


def nested(value: Any, wrap: Callable[[Any], Any], depth: int) -> Any:
    for _ in range(depth):
        value = wrap(value)
    return value


@pytest.mark.parametrize("checker", [None, "builtin"])
@pytest.mark.parametrize(
    ("alias", "wrap", "innermost", "is_valid"),
    [
        ("tuple[T, int] | tuple[T, str] | V", lambda x: (x, "a"), zeros_of(2), True),
        ("tuple[T, int] | tuple[T, str] | V", lambda x: (x, 1.5), zeros_of(2), None),
        ("tuple[T, int] | tuple[T, str] | V", lambda x: (x, "a"), "a", None),
        ("list[T] | Sequence[T] | V", lambda x: [x], zeros_of(2), True),
        ("list[T] | Sequence[T] | V", lambda x: [x], zeros_of(2, 2), False),
        ("dict[str, T] | Mapping[str, T] | V", lambda x: {"a": x}, zeros_of(2), True),
        ("dict[str, T] | Mapping[str, T] | V", lambda x: {"a": x}, zeros_of(2, 2), False),
        ("list[T] | list[T | None] | list[L2]", lambda x: [x], [1], False),
    ],
)  # fmt: skip
def test_work_for_recursive_unions(
    checker: Any, alias: str, wrap: Any, innermost: Any, is_valid: bool | None
) -> None:
    """It grows with the size of the value, also in the first call."""
    names: dict[str, Any] = {"V": V[N], "L2": L2, "Sequence": Sequence}
    names["Mapping"] = Mapping
    exec(f"type T = {alias}\ndef f(a: T): ...", names)

    def calls(f: Any, depth: int) -> int:
        value, count = nested(innermost, wrap, depth), 0

        def counted(*_: Any) -> None:
            nonlocal count
            count += 1
            if count > 200_000:
                pytest.fail("too much work")

        before = sys.getprofile()
        sys.setprofile(counted)
        try:
            f(value)
            is_accepted = True
        except (*REFUSED, AnnotationError):
            is_accepted = False
        finally:
            sys.setprofile(before)
        if is_valid is not None:  # Else it is only an ordinary type that is wrong
            assert is_accepted is is_valid
        return count

    f = enforce_types(checker=checker)(names["f"])
    calls(f, 10)
    assert calls(f, 40) < 2.5 * calls(f, 20)


def test_equal_types_are_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    count = 0
    init = _binding.Checked.__init__

    def counted(self: Any, *args: Any) -> None:
        nonlocal count
        count += 1
        if count > 1000:
            pytest.fail("too much work")
        init(self, *args)

    monkeypatch.setattr(_binding.Checked, "__init__", counted)
    names: dict[str, Any] = {"V": V[N]}
    exec("type T = tuple[T, int] | tuple[T, str] | V\ndef f(a: T): ...", names)
    f = enforce_types(names["f"])
    f(nested(zeros_of(2), lambda x: (x, "a"), 3))
    before = count
    f(nested(zeros_of(2), lambda x: (x, "a"), 30))
    assert count == before


def test_trying_a_member_binds_nothing() -> None:
    @enforce_types
    def f(a: Any, b: Vector[N], c: Vector[M]) -> None: ...

    f.__wrapped__.__annotations__["a"] = (  # type: ignore[attr-defined]
        tuple[V[N], L2] | tuple[V[M], L[Literal[3], int]] | tuple[V[N], str]
    )
    f((zeros_of(4), [1, 2, 3]), zeros_of(5), zeros_of(4))
    with pytest.raises(DimensionError):
        f((zeros_of(4), [1, 2, 3]), zeros_of(4), zeros_of(5))


def test_what_was_found_is_not_kept_for_the_result() -> None:
    """The function may have changed the value meanwhile."""

    def f(a: Any) -> Any:
        a[0] = zeros_of(2, 2)
        return a

    f.__annotations__.update(
        {"a": list[V[N]] | list[L2], "return": list[V[N]] | list[L2]}
    )
    with pytest.raises(RankError):
        enforce_types(f)([zeros_of(2)])


def test_unions_do_not_use_up_iterators() -> None:
    @enforce_types
    def f(a: Iterable[Vector[N]] | Iterator[int] | SizedList[N, int]) -> Any:
        return a

    assert list(f(iter([1, 2]))) == [1, 2]


@enforce_types
def rows(items: list[SizedList[N, int]]) -> None: ...


class TestInside:
    """Arrays and containers inside of builtin containers are all checked."""

    def test_inside_containers(self) -> None:
        rows([SizedList([1]), SizedList([2])])
        with pytest.raises(SizeError, match="item 1"):
            rows([SizedList([1]), SizedList([1, 2])])

    @pytest.mark.parametrize(
        ("annotation", "good", "bad", "where"),
        [
            (dict[str, V[N]], {"a": 1, "b": 1}, {"a": 1, "b": 2}, "value of key 'b'"),
            (Mapping[str, V[N]], {"a": 1}, {"a": 1, "b": 2}, "value of key 'b'"),
            (deque[V[N]], deque([1, 1]), deque([1, 2]), "item 1"),
            (Sequence[V[N]], (1, 1), (1, 2), "item 1"),
            (Sequence[V[N]], [1, 1], [1, 2], "item 1"),
            (list[V[N] | None], [None, 1], [1, None, 2], "item 2"),
            (list[tuple[int, V[N]]], [(5, 1)], [(5, 1), (5, 2)], "item 1 item 1"),
            (list[dict[str, V[N]]], [{"a": 1}], [{"a": 1}, {"a": 2}], "item 1 value"),
            (list[V[N]] | None, [1, 1], [1, 2], "item 1"),
            (list[V[N]] | dict[str, V[N]], {"a": 1}, {"a": 1, "b": 2}, "key 'b'"),
            (tuple[list[V[N]], V[N]], ([1], 1), ([1], 2), "item 1"),
            (Tree, [[2]], [[2, [1]]], ""),
            (Nested, ((1, 1), 1), ((1, (1, 1)), 2), "item 1"),
            (list[B[N]], [Batch(zeros_of(1))], [Batch(zeros_of(1)), Batch(zeros_of(2))], "1"),
        ],
        ids=str,
    )  # fmt: skip
    def test_every_container(
        self, annotation: Any, good: Any, bad: Any, where: str
    ) -> None:
        def f(a: Any) -> None: ...

        def arrays(value: Any) -> Any:
            """``value``, with arrays of that size in place of numbers. 5 stays."""
            if isinstance(value, int):
                return value if value == 5 else zeros_of(value)
            if isinstance(value, dict):
                return {key: arrays(item) for key, item in value.items()}
            if isinstance(value, (list, tuple, deque)):
                return type(value)(arrays(item) for item in value)
            return value

        f.__annotations__["a"] = annotation
        f = enforce_types(f)
        f(arrays(good))
        with pytest.raises((DimensionError, SizeError)) as info:
            f(arrays(bad))
        assert where in "\n".join(
            [str(info.value), *getattr(info.value, "__notes__", ())]
        )

    def test_sets_and_keys(self) -> None:
        pair: Any = core.SizedTuple

        def f(a: Any, b: Any) -> None: ...

        f.__annotations__["a"] = (
            set[C.SizedTuple[N, int]] | frozenset[C.SizedTuple[N, int]]
        )
        f.__annotations__["b"] = dict[C.SizedTuple[N, int], str]
        f = enforce_types(f)
        one, two = pair((1,)), pair((1, 2))
        f({one}, {one: "a"})
        f(frozenset({one}), {one: "a"})
        with pytest.raises(SizeError, match=r"parameter `a` item \("):
            f({one, two}, {})
        with pytest.raises(SizeError, match=r"parameter `b` key \(1, 2\)"):
            f({one}, {two: "a"})

    def test_wrong_items(self) -> None:
        with pytest.raises(AnnotationError, match="`items`"):
            rows(["a"])  # type: ignore[list-item]

    @pytest.mark.parametrize(
        "annotation",
        [
            V[N] | Iterable[V[N]],
            V[N] | Collection[C.SizedList[N, int]],
            Iterable[V[N]] | V[N] | None,
            V[N] | Iterator[V[N]] | Iterable[V[N]],
        ],
        ids=str,
    )
    def test_array_or_iterable_of_arrays(self, annotation: Any) -> None:
        def f(a: Any, b: Vector[N]) -> None: ...

        f.__annotations__["a"] = annotation
        f = enforce_types(f)
        f(zeros_of(2), zeros_of(2))
        with pytest.raises(RankError):
            f(zeros_of(2, 2), zeros_of(2))
        with pytest.raises(DimensionError):
            f(zeros_of(3), zeros_of(2))

    @pytest.mark.parametrize(
        ("annotation", "value"),
        [
            (L[N, int] | list[L[N, int]], [L([1]), L([2])]),
            (L[N, int] | list[V[N]], [np.zeros(1), np.zeros(1)]),
            (L[N, int] | Iterable[L[N, int]], [L([1]), L([2])]),
            (L[N, int] | Sequence[V[N]], [np.zeros(1), np.zeros(1)]),
            (C.SizedDict[N, str, int] | dict[str, L[N, int]], {"a": L([1])}),
            (L[Literal[2], int] | list[L[N, int]], [L([1])]),
        ],
        ids=str,
    )
    def test_builtin_for_another_member(self, annotation: Any, value: Any) -> None:
        """A plain ``list`` may be for ``SizedList`` too, but isn't here."""

        def f(a: Any) -> None: ...

        f.__annotations__["a"] = annotation
        enforce_types(f)(value)

    def test_own_container_in_such_a_union(self) -> None:
        @enforce_types
        def f(
            a: SizedList[N, int] | Iterable[SizedList[N, int]], b: Vector[N]
        ) -> None: ...

        f(SizedList([1, 2]), zeros_of(2))
        with pytest.raises(DimensionError):
            f(SizedList([1, 2]), zeros_of(3))

    def test_plain_array_in_such_a_union(self) -> None:
        @enforce_types
        def f(a: Vector[N] | Iterable[Vector[N]]) -> None: ...

        plain: Any = np.zeros((2, 2))
        with pytest.raises(RankError):
            f(plain)

    def test_list_in_such_a_union(self) -> None:
        @enforce_types
        def f(a: Vector[N] | Iterable[Vector[N]]) -> None: ...

        f([zeros_of(2), zeros_of(2)])
        with pytest.raises(DimensionError, match="item 1"):
            f([zeros_of(2), zeros_of(3)])

    def test_plain_values_of_another_type_in_a_union(self) -> None:
        @enforce_types
        def f(
            a: list[SizedList[Literal[2], int]] | list[list[int]],
            b: tuple[Vector[N], int] | tuple[str] = ("a",),
        ) -> None: ...

        f([[1, 2, 3]])
        f([[1, 2, 3]], ("a",))
        with pytest.raises(LengthError):
            f([[1, 2, 3], ["a"]])  # type: ignore[arg-type]

    def test_types_inside_a_bound(self) -> None:
        Two = TypeVar("Two", bound=SizedList[Literal[2], int])

        @enforce_types
        def f(a: Two) -> None: ...

        good: Any = SizedList([1, 2])
        wrong_length: Any = SizedList([1])
        f(good)
        with pytest.raises(LengthError):
            f(wrong_length)

    def test_ordinary_annotations_are_not_looked_into(self) -> None:
        def f(
            a: list[int], b: dict[str, tuple[int, ...]], c: Iterator[tuple[T]]
        ) -> None: ...

        checks = _enforce.Function(f, None, None)
        assert checks.parameters == {}


class TestCheckers:
    def test_none(self) -> None:
        f = enforce_types(checker=None)(greet.__wrapped__)  # type: ignore[attr-defined]
        assert f(1) == 1
        with pytest.raises(SizeError):
            enforce_types(checker=None)(zeros.__wrapped__)(4)  # type: ignore[attr-defined]

    @pytest.mark.parametrize("checker", ["beartype", "typeguard"])
    def test_libraries(self, checker: str) -> None:
        f = enforce_types(checker=checker)(greet.__wrapped__)  # type: ignore[attr-defined]
        assert f("a", 2) == "aa"
        with pytest.raises(AnnotationError, match="parameter `name`: .*str") as info:
            f(1)
        assert type(info.value.__cause__).__module__.startswith(checker)
        assert "unbearable" not in str(info.value)  # A function that nobody called

        @enforce_types(checker=checker)
        def g(
            a: Vector[N],
            b: list[SizedList[N, int]],
            c: C.SizedSequence[N, int],
            d: np.ndarray[tuple[N], np.dtype[np.float64]] | None = None,
            *args: N,
        ) -> TypedNDArray[tuple[N]]:
            return a

        g(zeros_of(2), [SizedList([1, 2])], SizedList([1, 2]), np.zeros(2), 1)
        with pytest.raises(AnnotationError):
            g("a", [], [])  # type: ignore[arg-type]

    def test_function(self) -> None:
        seen: list[tuple[Any, Any]] = []

        def check(value: Any, expected: Any) -> None:
            seen.append((value, expected))
            if value == "b":
                raise ValueError

        @enforce_types(checker=check)
        def f(
            a: str, b: Any = 1, c: object = 2, d: T | None = None
        ) -> SizedList[int, int]:
            return SizedList([1])

        f("a", 1, 2)
        assert seen == [("a", str), ([1], list)]  # Nothing to check for Any and object
        with pytest.raises(AnnotationError, match=r"parameter `a`: ValueError\(\)"):
            f("b")

    def test_validator_of_beartype(self) -> None:
        @enforce_types(checker="beartype")
        def f(a: Annotated[int, Is[lambda n: n > 0]]) -> None: ...

        f(1)
        with pytest.raises(AnnotationError):
            f(-1)

    def test_unsupported_annotation(self) -> None:
        def f(a: Any) -> None: ...

        f.__annotations__["a"] = 1.5
        f.__annotations__.pop("return")
        with pytest.raises(BeartypeDecorHintNonpepException):
            enforce_types(checker="beartype")(f)(1)

    def test_rules(self) -> None:
        @enforce_types(rules=Rules(bool_as_int=False))
        def f(a: int) -> None: ...

        f(1)
        with pytest.raises(AnnotationError, match="expected 'int', got 'bool'"):
            f(True)

    def test_rules_without_a_checker(self) -> None:
        with pytest.raises(ConfigError):
            enforce_types(checker=None, rules=Rules(items="all"))(
                greet.__wrapped__  # type: ignore[attr-defined]
            )("a")

    def test_settings_are_found_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @enforce_types
        def f(a: int) -> None: ...

        f(1)
        monkeypatch.setattr(_enforce, "backend_for", None)
        f(1)

    def test_validate_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            assert greet(wrong) == 1
            assert zeros(4) == [0, 0, 0]


class TestReading:
    """Of annotations, on the first call."""

    def test_name_only_for_type_checkers(self) -> None:
        namespace: dict[str, Any] = {"enforce_types": enforce_types}
        exec("@enforce_types\ndef f(a: 'Missing'): ...", namespace)
        for _ in range(2):
            with pytest.raises(NameError, match="Missing") as info:
                namespace["f"](1)
            assert info.value.__notes__[0] == "In the annotations of f(...)"
        namespace["Missing"] = int
        namespace["f"](1)
        with pytest.raises(AnnotationError):
            namespace["f"]("a")

    @pytest.mark.parametrize("checker", ["builtin", "beartype", "typeguard"])
    @pytest.mark.parametrize(
        ("declared", "annotation", "good", "bad"),
        [
            ("def f[X: 'Foo'](a: X): ...", None, "Foo()", "1"),
            ("def f[X: ('Foo', str)](a: X): ...", None, "Foo()", "1"),
            ("def f[Y: int, X: 'list[Y]'](a: X): ...", None, "[1]", "['a']"),
            ("T = TypeVar('T', bound=list['Foo'])", "T", "[Foo()]", "[1]"),
            ("T = TypeVar('T', bound='Foo | None')", "T", "None", "1"),
            ("type A = list['Foo']", "A", "[Foo()]", "[1]"),
            ("type A = 'Foo'", "A", "Foo()", "1"),
            ("type A = dict[str, list['Foo']] | None", "A", "{'a': [Foo()]}", "{'a': [1]}"),
            ("type A[X] = 'dict[str, X]'", "A[int]", "{'a': 1}", "{'a': 'b'}"),
            ("type A = 'B'\ntype B = list['Foo']", "A", "[Foo()]", "[1]"),
            ("type A = Annotated['Foo', 'Missing']", "A", "Foo()", "1"),
            ("type A = tuple[Literal['Foo'], 'Foo']", "A", "('Foo', Foo())", "('Foo', 1)"),
        ],
        ids=str,
    )  # fmt: skip
    def test_quoted_names(
        self, checker: str, declared: str, annotation: str | None, good: str, bad: str
    ) -> None:
        # beartype remembers types by name
        name = f"quoted_names_{abs(hash((checker, declared)))}"
        module = ModuleType(name)
        names: dict[str, Any] = vars(module)
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(sys.modules, name, module)
            exec(
                "from typing import *\nfrom typing_extensions import TypeVar\n"
                f"class Foo: ...\n{declared}\n",
                names,
            )
            if annotation is not None:
                exec(f"def f(a: {annotation}): ...", names)
            f = enforce_types(checker=checker)(names["f"])
            f(eval(good, names))
            with pytest.raises(AnnotationError):
                f(eval(bad, names))

    @pytest.mark.parametrize(
        "declared",
        [
            "def f[X: 'Missing'](a: X): ...",
            "type A = list['Missing']\ndef f(a: A): ...",
        ],
    )
    def test_missing_quoted_name(self, declared: str) -> None:
        names: dict[str, Any] = {"__name__": __name__}
        exec(declared, names)
        with pytest.raises(NameError, match="Missing") as info:
            enforce_types(names["f"])([1])
        assert info.value.__notes__[0] == "In the annotations of f(...)"

    @pytest.mark.parametrize("annotation", ["A", "A | None", "list[A]"])
    @pytest.mark.parametrize("declared", ["A[X: 'Foo'] = X", "A[Y: 'Foo', X: 'Y'] = X"])
    @pytest.mark.parametrize("other", ["class Foo: ...", ""], ids=["other", "none"])
    def test_quoted_bound_in_an_alias_of_another_module(
        self,
        other: str,
        declared: str,
        annotation: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        module = ModuleType("quoted_alias")
        monkeypatch.setitem(sys.modules, "quoted_alias", module)
        exec(f"class Foo: ...\ntype {declared}", vars(module))
        names: dict[str, Any] = {"__name__": __name__, "A": vars(module)["A"]}
        exec(f"{other}\ndef f(a: {annotation}): ...", names)
        f = enforce_types(names["f"])
        good = vars(module)["Foo"]()
        is_list = annotation == "list[A]"
        f([good] if is_list else good)
        with pytest.raises(AnnotationError):
            f([1] if is_list else 1)

    def test_arrays_in_quoted_aliases(self) -> None:
        @enforce_types
        def f(a: Quoted, b: Vector[N]) -> None: ...

        f([zeros_of(2)], zeros_of(2))
        with pytest.raises(DimensionError):
            f([zeros_of(2)], zeros_of(3))
        with pytest.raises(AnnotationError):
            f(["a"], zeros_of(2))  # type: ignore[list-item]

    def test_quoted_recursive_alias(self) -> None:
        @enforce_types
        def f(a: QuotedJSON) -> None: ...

        f({"a": {"b": "c"}})
        with pytest.raises(AnnotationError):
            f(wrong)

    def test_alias_first_read_inside_a_constructor(self) -> None:
        """The sizes of the object must not end up in it."""

        class Curve(RuntimeGeneric[N]):
            def __init__(self, a: Any) -> None:
                self.fit(a)

            @enforce_types
            def fit(self, a: "list[Points[N]]") -> None: ...

        curve: Any = Curve
        curve[Literal[3]]([zeros_of(3)])
        curve[Literal[4]]([zeros_of(4)])
        curve([zeros_of(5)])

    def test_partial(self) -> None:
        def f(a: int, b: str, c: str = "") -> str:
            return b

        g: Any = enforce_types(partial(f, 1, c="c"))
        assert g("b") == "b"
        with pytest.raises(AnnotationError, match=r"In f\(\.\.\.\), parameter `b`"):
            g(1)

    def test_function_without_a_signature_of_its_own(self) -> None:
        @enforce_types
        @cache
        def f(a: int) -> int:
            return a

        assert f(1) == 1
        with pytest.raises(AnnotationError):
            f("a")

    def test_result_of_a_wrapper(self) -> None:
        """An annotation of a generator or coroutine isn't for what a wrapper returns."""

        @enforce_types
        @contextmanager
        def opened(name: str) -> Generator[int]:
            yield 1

        with opened("a") as value:
            assert value == 1
        with pytest.raises(AnnotationError):
            opened(wrong)

        async def f() -> int:
            return 1

        @enforce_types
        @wraps(f)
        def start() -> Any:
            return f()

        assert asyncio.run(start()) == 1


type Quoted = "list[Vector[N]]"  # type: ignore[valid-type]
type QuotedJSON = "dict[str, QuotedJSON] | str"
type Points[X] = TypedNDArray[tuple[X]]  # type: ignore[type-var]


def test_methods_of_a_named_tuple() -> None:
    class Row(NamedTuple):
        x: int

        @enforce_types
        def plus(self, other: int) -> int:
            return self.x + other

    row: Any = Row(1)
    assert row.plus(2) == 3
    with pytest.raises(AnnotationError):
        row.plus("a")

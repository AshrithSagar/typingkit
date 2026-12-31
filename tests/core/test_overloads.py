"""
Overload tests
=======
Functions with ``@overload`` and ``enforce_types``.
"""
# tests/core/test_overloads.py

# mypy: disable-error-code="misc, no-overload-impl, overload-overlap, overload-cannot-match"

import asyncio
import gc
import sys
import weakref
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, Self, overload

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.checkers import install_import_hook
from typingkit.core import (
    AnnotationError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
    SizeError,
    enforce_types,
)
from typingkit.numpy import DimensionError, TypedNDArray

N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)
Vector = TypedNDArray[tuple[N]]
Matrix = TypedNDArray[tuple[M, N]]

RIGHT: Any = object()


def ones(*shape: int) -> Any:
    return np.ones(shape)


class Closes(Protocol):
    def close(self) -> None: ...


# Each returns what it is told to


@overload
def double(x: int, result: Any) -> int: ...
@overload
def double(x: str, result: Any) -> str: ...
@enforce_types
def double(x: int | str, result: Any) -> Any:
    return result


@overload
def read(result: Any, binary: Literal[False] = ...) -> str: ...
@overload
def read(result: Any, binary: Literal[True]) -> bytes: ...
@overload
def read(result: Any, binary: bool) -> str | bytes: ...
@enforce_types
def read(result: Any, binary: bool = False) -> str | bytes:
    return result  # type: ignore[no-any-return]


@overload
def total(x: list[int], result: Any) -> int: ...
@overload
def total(x: list[str], result: Any) -> str: ...
@enforce_types
def total(x: Any, result: Any) -> Any:
    return result


@overload
def apply(func: Callable[[int], int], result: Any) -> int: ...
@overload
def apply(func: Callable[[str], str], result: Any) -> str: ...
@enforce_types
def apply(func: Any, result: Any) -> Any:
    return result


@overload
def norm(x: Vector[N], result: Any) -> float: ...
@overload
def norm(x: Matrix[M, N], result: Any) -> Vector[M]: ...
@enforce_types
def norm(x: Any, result: Any) -> Any:
    return result


def from_str(x: str) -> str:
    return x


@pytest.mark.parametrize(
    ("call", "right", "wrong"),
    [
        (lambda r: double(1, r), 2, "a"),
        (lambda r: double("a", r), "b", 2),
        (lambda r: double(result=r, x="a"), "b", 2),
        (lambda r: read(r), "a", b"a"),
        (lambda r: read(r, False), "a", b"a"),
        (lambda r: read(r, True), b"a", "a"),
        (lambda r: total([1], r), 1, "a"),
        (lambda r: total(["a"], r), "a", 1),
        # It may be for either, but not for something else
        (lambda r: total([], r), 1, 1.5),
        (lambda r: total([], r), "a", 1.5),
        (lambda r: apply(lambda x: x, r), 1, 1.5),
        (lambda r: apply(lambda x: x, r), "a", 1.5),
        (lambda r: apply(from_str, r), "a", 1),
        (lambda r: norm(ones(2), r), 1.0, "a"),
        (lambda r: norm(ones(2, 3), r), ones(2), 1.0),
        (lambda r: norm(ones(2, 3), r), ones(2), ones(3)),
    ],
)
def test_result(call: Any, right: Any, wrong: Any) -> None:
    for _ in range(20):
        assert call(right) is right
        with pytest.raises(
            (AnnotationError, DimensionError), match="return value"
        ) as e:
            call(wrong)
        assert e.value.__notes__[0].startswith("This call is for the overload (")


def test_arguments_that_fit_none() -> None:
    def value() -> Any:
        return 1.5

    for _ in range(20):
        with pytest.raises(AnnotationError, match="fit none of the 2 overloads") as e:
            total(value(), 1)
        first, second = e.value.__notes__
        assert first.startswith("(x: list[int], result: ")
        assert first.endswith(
            ") -> int: parameter `x`: expected 'list[int]', got 'float'"
        )
        assert second.endswith(
            "-> str: parameter `x`: expected 'list[str]', got 'float'"
        )
        # That of the implementation says more
        with pytest.raises(AnnotationError, match="parameter `x`"):
            double(value(), 1)
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            double(1)  # type: ignore[call-overload]


def test_no_overload_has_such_parameters() -> None:
    def with_first(func: Any) -> Any:
        return lambda *args: func("first", *args)

    @overload
    def func(x: int) -> int: ...
    @overload
    def func(x: str) -> str: ...
    @with_first
    @enforce_types
    def func(first: Any, x: Any) -> Any:
        return x

    assert func(1) == 1


class Model(RuntimeGeneric[N]):
    @overload
    def fit(self, x: Vector[N], result: Any) -> Self: ...
    @overload
    def fit(self, x: None, result: Any) -> None: ...
    @enforce_types
    def fit(self, x: Any, result: Any) -> Any:
        return self if result is RIGHT else result

    @overload
    @classmethod
    def make(cls, kind: Literal["model"]) -> Self: ...
    @overload
    @classmethod
    def make(cls, kind: str) -> str: ...
    @classmethod
    @enforce_types
    def make(cls, kind: str) -> Any:
        return Model() if kind == "model" else kind


class Child(Model[N]): ...


def test_methods() -> None:
    for _ in range(20):
        model, child = Model[int](), Child[int]()
        assert model.fit(ones(2), RIGHT) is model
        assert child.fit(ones(3), RIGHT) is child
        with pytest.raises(AnnotationError, match="expected 'Child', got 'Model'"):
            child.fit(ones(3), model)
        with pytest.raises(AnnotationError):
            child.fit(None, child)
        # The overload has set N for the instance, as the implementation doesn't say it
        with pytest.raises(AnnotationError, match="none of the 2 overloads"):
            model.fit(ones(3), RIGHT)
        assert type(Model.make("model")) is Model
        assert Child.make("a") == "a"
        with pytest.raises(AnnotationError):
            Child.make("model")


def test_sizes_agree() -> None:
    @overload
    def func(x: Vector[N], names: SizedList[N, str]) -> None: ...
    @overload
    def func(x: Vector[N], names: None = None) -> None: ...
    @enforce_types
    def func(x: Vector[N], names: SizedList[N, str] | None = None) -> None: ...

    x: Any = ones(2)
    for _ in range(20):
        func(x)
        func(x, SizedList(["a", "b"]))
        with pytest.raises(SizeError):
            func(x, SizedList(["a"]))


def test_async_and_generators() -> None:
    @overload
    async def wait(x: int, result: Any) -> int: ...
    @overload
    async def wait(x: str, result: Any) -> str: ...
    @enforce_types
    async def wait(x: Any, result: Any) -> Any:
        return result

    @overload
    def each(x: int) -> Iterator[int]: ...
    @overload
    def each(x: str) -> Sequence[str]: ...
    @enforce_types
    def each(x: Any) -> Any:
        yield x

    wrong: Any = 1.5
    for _ in range(20):
        assert asyncio.run(wait(1, 2)) == 2
        assert list(each(1)) == [1]
        assert list(each("a")) == ["a"]
        with pytest.raises(AnnotationError, match="return value"):
            asyncio.run(wait("a", 2))
        with pytest.raises(AnnotationError, match="overloads"):
            asyncio.run(wait(wrong, 2))
        with pytest.raises(AnnotationError, match="overloads"):
            each(wrong)


def test_what_turns_it_off() -> None:
    @overload
    def func(x: int) -> int: ...
    @overload
    def func(x: str) -> str: ...
    @enforce_types(checker=None)
    def func(x: Any) -> Any:
        return None

    assert func(1) is None
    for _ in range(20):
        with RuntimeOptions.scoped(validate=False):
            assert double(1, "a") == "a"


@pytest.mark.parametrize("checker", ["beartype", "typeguard"])
def test_other_checkers(checker: str) -> None:
    pytest.importorskip(checker)

    @overload
    def func(x: int, result: Any) -> int: ...
    @overload
    def func(x: str, result: Any) -> str: ...
    @enforce_types(checker=checker)
    def func(x: Any, result: Any) -> Any:
        return result

    assert func(1, 2) == 2
    with pytest.raises(AnnotationError):
        func("a", 2)


def test_name_that_is_used_again() -> None:
    names: dict[str, Any] = {"__name__": "cells"}
    first = """
from typing import overload
from typingkit.core import enforce_types
@overload
def f(x: int) -> str: ...
@overload
def f(x: str) -> str: ...
@enforce_types
def f(x): return x
"""
    exec(compile(first, "<cell 1>", "exec"), names)
    with pytest.raises(AnnotationError):
        names["f"](1)
    exec(compile("\n\n" + first.replace("-> str", "-> int"), "<cell 2>", "exec"), names)
    assert names["f"](1) == 1


def test_import_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = """
from typing import TYPE_CHECKING, overload
if TYPE_CHECKING:
    from decimal import Decimal

@overload
def f(x: int) -> int: ...
@overload
def f(x: str) -> str: ...
def f(x: int | str) -> int | str:
    return "a"

@overload
def unread(x: int) -> int: ...
@overload
def unread(x: "Decimal") -> str: ...
def unread(x: object) -> object:
    return "a"
"""
    (tmp_path / "hooked_overloads.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    with install_import_hook("hooked_overloads"):
        import hooked_overloads as module  # type: ignore[import-not-found]
    try:
        for _ in range(20):
            assert module.f("b") == "a"
            with pytest.raises(AnnotationError):
                module.f(1)
        with pytest.warns(RuntimeWarning, match="'Decimal' doesn't exist"):
            assert module.unread(1) == "a"
    finally:
        del sys.modules["hooked_overloads"]


def test_arguments_are_not_kept_alive() -> None:
    class Thing: ...

    thing: Any = Thing()
    ref = weakref.ref(thing)
    for call in (lambda: double(thing, 1), lambda: double(1, thing)):
        for _ in range(20):
            with pytest.raises(AnnotationError):
                call()
    del thing, call
    gc.disable()
    try:
        assert ref() is None
    finally:
        gc.enable()

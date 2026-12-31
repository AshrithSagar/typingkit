"""
Callable tests
=======
Functions that are given for ``Callable[...]``.
"""
# tests/core/test_callables.py

# mypy: disable-error-code="empty-body, valid-type"

import operator
from collections.abc import Awaitable, Callable, Iterable
from functools import cache, partial, wraps
from typing import Any, Concatenate, Literal, ParamSpec, TypeAlias
from unittest.mock import Mock

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import AnnotationError, SizedList, enforce_types
from typingkit.core._matching import DEFAULT_MATCHER
from typingkit.numpy import TypedNDArray

T = TypeVar("T")
R = TypeVar("R")
P = ParamSpec("P")
N = TypeVar("N", bound=int, default=int)
D = TypeVar("D", bound=np.generic)

IntToStr: TypeAlias = Callable[[int], str]
Vector = TypedNDArray[tuple[N]]


def right(x: int) -> str: ...
def wide(x: float | None) -> str: ...
def wrong_argument(x: str) -> str: ...
def wrong_result(x: int) -> bytes: ...
def none() -> str: ...
def two(x: int, y: int) -> str: ...
def optional(x: int, y: str = "") -> str: ...
def rest(*args: int) -> str: ...
def wrong_rest(*args: str) -> str: ...
def by_name(x: int, *, y: int) -> str: ...
def unknown(x: "Missing") -> str: ...  # type: ignore[name-defined]  # noqa: F821
def generic[X](x: X) -> X: ...
def array(x: np.ndarray) -> np.ndarray: ...
def typed(x: Vector[N]) -> Vector[N]: ...
def single(x: np.float32) -> np.float32: ...
async def waits(x: int) -> str: ...


class Made:
    def __init__(self, x: int) -> None: ...

    def method(self, x: int) -> str: ...

    def two(self, x: int, y: int) -> str: ...

    @classmethod
    def of_class(cls, x: str) -> str: ...

    @staticmethod
    def static(x: int) -> str: ...


class Called:
    def __call__(self, x: int, y: int) -> str: ...


class Signed:
    """Says something else than what it takes."""

    __signature__: Any = None

    def __call__(self, *args: Any) -> str: ...


def wrapped(func: Any) -> Any:
    @wraps(func)
    def wrapper(*args: Any) -> Any: ...

    return wrapper


made = Made(1)


@pytest.mark.parametrize(
    ("value", "expected", "wrong"),
    [
        # How many arguments
        (right, IntToStr, None),
        (none, IntToStr, "takes only no arguments, not 1"),
        (two, IntToStr, "needs 2 arguments, not 1"),
        (optional, IntToStr, None),
        (optional, Callable[[int, str], str], None),
        (optional, Callable[[int, str, int], str], "takes only 2 arguments, not 3"),
        (rest, Callable[[int, int, int], str], None),
        (by_name, IntToStr, "needs the keyword argument `y`"),
        (lambda: "", IntToStr, "takes only no arguments"),
        (lambda x: "", IntToStr, None),
        (partial(two, 1), IntToStr, None),
        (partial(two, y=1), IntToStr, None),
        (partial(two, 1, 2), IntToStr, "takes only no arguments"),
        (partial(by_name, y=2), IntToStr, None),
        (made.method, IntToStr, None),
        (made.two, IntToStr, "needs 2 arguments"),
        (Made.static, IntToStr, None),
        (Made, Callable[[int], Made], None),
        (Made, Callable[[], Made], "needs 1 argument, not 0"),
        (Called(), IntToStr, "needs 2 arguments"),
        (Signed(), IntToStr, None),
        (Mock(), IntToStr, None),
        (len, Callable[[list[int]], int], None),
        (len, Callable[[], int], "needs 1 argument, not 0"),
        (max, Callable[[int, int], int], None),  # Has no signature
        (operator.add, Callable[[int, int], int], None),
        (str, IntToStr, None),
        (np.sin, Callable[[float], float], None),
        (cache(two), IntToStr, "needs 2 arguments"),
        (enforce_types(two), IntToStr, "needs 2 arguments"),
        (wrapped(two), IntToStr, None),  # It takes any arguments itself
        # What they are
        (wide, IntToStr, None),
        (wrong_argument, IntToStr, "takes str for `x`, not int"),
        (enforce_types(wrong_argument), IntToStr, "takes str for `x`"),
        (wrapped(wrong_argument), IntToStr, None),
        (Made.of_class, IntToStr, "takes str for `x`"),
        (rest, IntToStr, None),
        (wrong_rest, IntToStr, "takes str, not int"),
        (wrong_argument, Callable[[int | str], str], "takes str"),
        (right, Callable[[Literal[1, 2]], str], None),
        (right, Callable[[bool], str], None),
        (unknown, IntToStr, None),
        # The result
        (wrong_result, IntToStr, "returns bytes, not str"),
        (right, Callable[[int], object], None),
        (right, Callable[[int], str | None], None),
        (right, Callable[[int], None], None),  # Which nobody looks at
        (waits, Callable[[int], Awaitable[str]], None),
        (waits, IntToStr, "returns .*Coroutine"),
        (waits, Callable[[int], None], "returns .*Coroutine"),
        (wrong_argument, Callable[..., str], None),
        (wrong_result, Callable[..., str], "returns bytes"),
        # What can be anything
        (generic, IntToStr, None),
        (right, Callable[[T], R], None),
        (right, Callable[P, str], None),
        (right, Callable[Concatenate[int, P], str], None),
        (single, Callable[[D], D], None),
        (right, Callable, None),
        # Arrays may be plain ones
        (array, Callable[[Vector[N]], Vector[N]], None),
        (typed, Callable[[Vector[N]], Vector[N]], None),
        (typed, Callable[[np.ndarray], np.ndarray], None),
        (typed, Callable[[str], np.ndarray], "takes ndarray"),
        (right, Callable[[Vector[N]], str], "takes int"),
    ],
)
def test_functions(value: Any, expected: Any, wrong: str | None) -> None:
    @enforce_types
    def func(callback: expected) -> None: ...

    for _ in range(20):
        if wrong is None:
            func(value)
            assert DEFAULT_MATCHER.fits(value, expected)
        else:
            with pytest.raises(AnnotationError, match=wrong):
                func(value)


def test_inside_others() -> None:
    @enforce_types
    def func(
        callback: IntToStr | None = None,
        several: Iterable[IntToStr] = (),
        items: SizedList[int, Callable[[T], T]] | None = None,
    ) -> None: ...

    func()
    func(None, [right, lambda x: ""], SizedList([right]))  # type: ignore[arg-type]
    with pytest.raises(AnnotationError):
        func(two)  # type: ignore[arg-type]
    with pytest.raises(AnnotationError):
        func(None, [right, two])  # type: ignore[list-item]


def test_is_not_called() -> None:
    calls: list[int] = []

    def callback(x: int) -> str:
        calls.append(x)
        return ""

    @enforce_types
    def func(callback: IntToStr) -> None: ...

    func(callback)
    assert not calls


def test_result() -> None:
    @enforce_types
    def make(value: Any) -> IntToStr:
        return value  # type: ignore[no-any-return]

    make(right)
    with pytest.raises(AnnotationError, match="return value: .* which needs 2"):
        make(two)

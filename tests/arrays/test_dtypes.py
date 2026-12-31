"""
Array dtype tests
=======
"""
# tests/arrays/test_dtypes.py

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
import pytest
from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric, check_type, current_sizes, enforce_types
from typingkit.numpy import DTypeError, TypedNDArray
from typingkit.numpy._typed.helpers import Array1D

T = TypeVar("T", bound=np.generic)


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (np.floating, np.float32),
        (np.floating, np.float64),
        (np.integer, np.int64),
        (np.integer, np.uint8),
        (np.signedinteger, np.int8),
        (np.number, np.complex128),
        (np.generic, np.bool),
        (np.float64, np.dtype(">f8")),  # The byte order isn't part of the type
        (np.str_, np.dtype("<U3")),  # Nor is the length of a string
        (np.datetime64, np.dtype("datetime64[ns]")),
        (np.floating | np.integer, np.int32),
        (float, np.float64),
        (int, np.int_),
        # Same dtype, though they can be separate classes
        (np.int64, np.dtype("q")),
        (np.int64, np.dtype("l") if np.dtype("l").itemsize == 8 else np.int64),
    ],
)
def test_accepted(expected: Any, actual: Any) -> None:
    Array = TypedNDArray[tuple[int], np.dtype[expected]]
    assert Array(np.empty(2, actual)).dtype == actual


@pytest.mark.parametrize(
    ("expected", "actual"),
    [
        (np.floating, np.int64),
        (np.floating, np.complex128),
        (np.integer, np.float64),
        (np.integer, np.bool),
        (np.signedinteger, np.uint8),
        (np.float64, np.float32),
        (np.floating | np.integer, np.bool),
    ],
)
def test_rejected(expected: Any, actual: Any) -> None:
    Array = TypedNDArray[tuple[int], np.dtype[expected]]
    with pytest.raises(DTypeError):
        Array(np.empty(2, actual))


def test_dtype_argument() -> None:
    Array = TypedNDArray[tuple[int], np.dtype[np.int32]]
    assert Array([1.5, 2.5], dtype=np.int32).tolist() == [1, 2]
    with pytest.raises(DTypeError):
        Array([1, 2], dtype=np.float64)


def test_typevar() -> None:
    Array: Any = TypedNDArray[tuple[int], np.dtype[T]]  # type: ignore[valid-type]
    Array([1.5])
    Array[np.int32](np.empty(2, np.int32))
    with pytest.raises(DTypeError):
        Array[np.int32](np.empty(2))


# ── The same dtype in a call ──────────────────────────────────────────────────

N = TypeVar("N", bound=int, default=int)
S = TypeVar("S", bound=int)
F = TypeVar("F", bound=np.floating)
DT = TypeVar("DT", bound=np.dtype)

Of: TypeAlias = TypedNDArray[tuple[S], np.dtype[T]]


def ones(count: int, dtype: Any = float) -> Any:
    return np.ones(count, dtype)


@pytest.fixture(params=[0, 20], ids=["first", "quick"])
def before(request: pytest.FixtureRequest) -> Any:
    """Calls a function until it is checked by the code that was written for it."""

    def call(func: Any, *args: Any) -> Any:
        for _ in range(request.param):
            func(*args)
        return func

    return call


@enforce_types
def add(
    a: TypedNDArray[tuple[N], np.dtype[T]], b: TypedNDArray[tuple[N], np.dtype[T]]
) -> TypedNDArray[tuple[N], np.dtype[T]]:
    return TypedNDArray(a + b)


@enforce_types
def whole(a: TypedNDArray[tuple[N], DT], b: TypedNDArray[tuple[N], DT]) -> None: ...


@enforce_types
def plain(a: npt.NDArray[F], b: npt.NDArray[F] | None = None) -> None: ...


@enforce_types
def in_list(arrays: list[Of[N, T]], first: Of[N, T]) -> None: ...


@pytest.mark.parametrize("func", [add, whole, plain])
def test_shared_dtype(func: Any, before: Any) -> None:
    one, single = ones(2), ones(2, np.float32)
    before(func, one, one)
    func(single, single)
    func(one, ones(2, ">f8"))  # Neither is the byte order part of it here
    message = r"\[dtype ~\w+\] expected float64 \(method-level binding\), got float32"
    with pytest.raises(DTypeError, match=message):
        func(one, single)


def test_same_dtype_of_other_class(before: Any) -> None:
    a, b = ones(2, "q"), ones(2, "l" if np.dtype("l").itemsize == 8 else "q")
    before(add, a, b)(b, a)


def test_dtype_of_strings_without_length() -> None:
    @enforce_types
    def pair(a: Of[N, T], b: Of[N, T]) -> None: ...

    short: Any = np.array(["a", "b"])
    long: Any = np.array(["abc", "d"])
    other: Any = np.array([b"a", b"b"])
    for _ in range(20):
        pair(short, long)
        with pytest.raises(DTypeError):
            pair(short, other)


def test_shared_dtype_in_containers(before: Any) -> None:
    one = ones(2)
    before(in_list, [one, one], one)
    with pytest.raises(DTypeError):
        in_list([one, ones(2, np.int8)], one)
    with pytest.raises(DTypeError):
        in_list([one], ones(2, np.int8))


def test_dtype_of_result(before: Any) -> None:
    @enforce_types
    def half(x: Of[N, T]) -> Of[N, T]:
        result: Any = x / 2
        return result  # type: ignore[no-any-return]

    before(half, ones(2))(ones(2, np.float32))
    with pytest.raises(DTypeError, match="return value"):
        half(ones(2, np.int64))


def test_dtype_inside_function(before: Any) -> None:
    size: Any = N

    @enforce_types
    def make(x: Of[N, T], dtype: Any) -> None:
        array_type: Any = Of[N, T]
        array_type(ones(2, dtype))
        check_type(ones(2, dtype), Of[N, T])
        assert current_sizes() == {size: 2}

    before(make, ones(2), float)
    with pytest.raises(DTypeError):
        make(ones(2), np.float32)


def test_dtypes_that_are_not_compared() -> None:
    @enforce_types
    def bare(a: npt.NDArray, b: npt.NDArray | None, c: Array1D, d: Array1D) -> None: ...  # type: ignore[type-arg]

    @enforce_types
    def union(a: npt.NDArray[F | np.int64], b: npt.NDArray[F]) -> None: ...  # type: ignore[type-var]

    for _ in range(20):
        bare(ones(2), ones(2, int), ones(2), ones(2, int))
        union(ones(2), ones(2, np.float32))


def test_dtype_in_method() -> None:
    class Model(RuntimeGeneric[T]):
        @enforce_types
        def both(self, a: Of[N, T], b: Of[N, T]) -> None: ...

    model = Model[np.generic]()
    for _ in range(20):
        model.both(ones(2), ones(2))
        model.both(ones(2, int), ones(2, int))  # Not kept for the instance
        with pytest.raises(DTypeError):
            model.both(ones(2, int), ones(2))

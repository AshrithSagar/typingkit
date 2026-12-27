"""
TypeVar bound tests
=======
Type arguments have to be within the bound or constraints of their TypeVar.  # type: ignore[valid-type]
"""
# tests/core/test_bounds.py

from collections.abc import Sequence
from numbers import Number
from typing import Annotated, Any, Literal, TypeVar, Union

import numpy as np
import pytest

from typingkit.core import (
    AtLeast,
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedDict,
    SizedList,
)
from typingkit.core.generics import satisfies_bound
from typingkit.numpy import DimensionError, DTypeError, TypedNDArray, enforce_shapes
from typingkit.numpy.dims import Add

# Type checkers report these too, which is not what is tested
S: Any = SizedList
D: Any = SizedDict
A: Any = TypedNDArray

N = TypeVar("N", bound=int)
type Three = Literal[3]


@pytest.mark.parametrize(
    ("arg", "bound"),
    [
        (int, int),
        (bool, int),
        (3, int),  # A size may be a plain number at runtime
        (Literal[1, 2], int),
        (Literal[1] | Literal[2], int),
        (Three, int),
        (Annotated[int, "note"], int),
        (AtLeast[Literal[1]], int),  # type: ignore[misc]
        (Add[Literal[1], Literal[2]], int),
        (N, int),
        (Any, int),
        ("Later", int),  # A forward reference, so not known
        (int, float),  # As for type checkers
        (float, complex),
        (int, int | str),
        (int | str, int | str),
        (None, int | None),
        (list[int], Sequence[int]),
        (list[str], Sequence[int]),  # Too deep to look at
        (tuple[Literal[1], N], tuple[int, ...]),  # type: ignore[valid-type]
        (tuple[()], tuple[int, ...]),
        (tuple[Any, ...], tuple[int, ...]),
        (tuple[int, *tuple[int, ...]], tuple[int, ...]),
        (np.dtype[np.float64], np.dtype),
        (np.float64, np.floating),
        (np.float32 | np.float64, np.floating),
        (int, Any),
        (int, object),
    ],
    ids=str,
)
def test_within(arg: Any, bound: Any) -> None:
    assert satisfies_bound(arg, bound)


@pytest.mark.parametrize(
    ("arg", "bound"),
    [
        (str, int),
        (float, int),
        (Literal["a"], int),
        (Literal[1, "a"], int),
        (int | str, int),
        (None, int),
        (list[int], int),
        (str, int | float),
        (int, tuple[int, ...]),
        (tuple[str], tuple[int, ...]),
        (np.float64, np.dtype),
        (np.int64, np.floating),
        (np.int64 | np.float64, np.floating),
    ],
    ids=str,
)
def test_outside(arg: Any, bound: Any) -> None:
    assert not satisfies_bound(arg, bound)


class TestTypeArguments:
    @pytest.mark.parametrize(
        "call",
        [
            lambda: S[str, int]([1]),
            lambda: S[Literal["a"], int]([1]),
            lambda: D[float, str, int]({}),
            lambda: A[int](np.ones(3)),
            lambda: A[tuple[str]](np.ones(3)),
            lambda: A[tuple[int], np.float64](np.ones(3)),
        ],
    )
    def test_checked(self, call: Any) -> None:
        with pytest.raises(TypeError, match="has to be within"):
            call()

    def test_message(self) -> None:
        expected = "SizedList: 'Length' has to be within int, got str"
        with pytest.raises(TypeError, match=f"^{expected}$"):
            S[str, int]([])

    def test_raises_every_time(self) -> None:
        alias = S[str, int]
        for _ in range(2):
            with pytest.raises(TypeError):
                alias([])

    def test_constraints(self) -> None:
        C = TypeVar("C", int, str)

        class Box(RuntimeGeneric[C]): ...

        Box[int]()
        Box[str]()
        make: Any = Box
        with pytest.raises(TypeError, match="has to be one of int, str, got float"):
            make[float]()

    def test_given_to_another_class(self) -> None:
        class Wrong(S[str, int]): ...  # type: ignore[misc]

        with pytest.raises(TypeError, match="'Length'"):
            Wrong([])

    def test_not_checked_when_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            S[str, int]([1])


class TestUnboundTypeVars:
    """A TypeVar that is still one stands for anything within its bound."""

    def test_dtype(self) -> None:
        F = TypeVar("F", bound=np.floating)
        C = TypeVar("C", np.int64, np.float64)
        B = TypeVar("B", bound=np.dtype[np.floating])
        for dtype in (np.dtype[F], np.dtype[C], B):  # type: ignore[valid-type]
            A[tuple[int], dtype](np.ones(3))
            with pytest.raises(DTypeError):
                A[tuple[int], dtype](np.ones(3, bool))

    def test_dtype_in_enforce_shapes(self) -> None:
        def f[F: np.floating](a: TypedNDArray[tuple[int], np.dtype[F]]) -> None: ...

        f = enforce_shapes(f)
        f(A(np.ones(3)))
        with pytest.raises(DTypeError):
            f(A(np.ones(3, int)))

    def test_items(self) -> None:
        T = TypeVar("T", bound=Number)
        C = TypeVar("C", int, str)
        S[int, T]([1, 2.5])
        S[int, C]([1, "a"])
        for item_type in (T, C):
            with pytest.raises(ItemError):
                S[int, item_type]([None])

    def test_sizes(self) -> None:
        Few = TypeVar("Few", bound=Literal[1, 2])
        S[Few, int]([1])
        with pytest.raises(LengthError):
            S[Few, int]([1, 2, 3])
        A[tuple[Few]](np.ones(2))  # type: ignore[valid-type]
        with pytest.raises(DimensionError):
            A[tuple[Few]](np.ones(3))  # type: ignore[valid-type]


def test_old_unions() -> None:
    assert satisfies_bound(Union[int, bool], int)  # pyright: ignore[reportDeprecated]

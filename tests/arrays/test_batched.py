"""
Batched
=======
Types of arrays with more dimensions in front.
"""
# tests/arrays/test_batched.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated"

from typing import Annotated, Any, Literal, TypeVarTuple, get_args

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import enforce_types, fits_type
from typingkit.numpy import Batched, DimensionError, RankError, TypedNDArray
from typingkit.numpy.dims import Add, Broadcast

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray
B: Any = Batched
U8 = np.dtype[np.uint8]
Image: Any = A[tuple[Literal[4], Literal[3]], U8]

type Alias = TypedNDArray[tuple[Literal[4], Literal[3]], np.dtype[np.uint8]]
type Vector[Size: int] = TypedNDArray[tuple[Size]]


@pytest.mark.parametrize(
    "batched, same",
    [
        (B[Image, N], A[tuple[N, Literal[4], Literal[3]], U8]),
        (B[Alias, N, M], A[tuple[N, M, Literal[4], Literal[3]], U8]),
        (B[Image, *Batch], A[tuple[*Batch, Literal[4], Literal[3]], U8]),
        (B[B[Image, N], M], A[tuple[M, N, Literal[4], Literal[3]], U8]),
        (B[Vector[M], N], A[tuple[N, M]]),
        (B[A[tuple[()]], N], A[tuple[N]]),
        (B[A[tuple[*Batch, M]], N], A[tuple[N, *Batch, M]]),
        (B[A[tuple[M]], Add[N, Literal[1]]], A[tuple[Add[N, Literal[1]], M]]),
        (B[Image | None, N], B[Image, N] | None),
        (B[A[tuple[M]] | Image, N], A[tuple[N, M]] | B[Image, N]),
        (B[np.ndarray[tuple[M], U8], N], np.ndarray[tuple[N, M], U8]),
    ],
)
def test_is_the_same_as_written_out(batched: Any, same: Any) -> None:
    assert batched == same


def test_any_shape() -> None:
    for tp in A, A[tuple[int, ...]], A[Any], np.ndarray:
        assert fits_type(np.ones((5, 2)), B[tp, Literal[5]])
        assert fits_type(np.ones(5), B[tp, Literal[5]])
        assert not fits_type(np.ones((4, 2)), B[tp, Literal[5]])
        assert not fits_type(np.ones(()), B[tp, Literal[5]])


def test_annotated() -> None:
    batched = B[Annotated[Image, "pixels"], N]
    assert get_args(batched) == (B[Image, N], "pixels")


def test_functions() -> None:
    @enforce_types
    def f(x: B[Image, N], y: B[Image, *Broadcast[*Batch]], z: A[tuple[N]]) -> None: ...

    def images(*sizes: int) -> Any:
        return np.zeros((*sizes, 4, 3), np.uint8)

    for _ in range(20):
        f(images(5), images(), np.ones(5))
        f(images(5), images(1, 2), np.ones(5))
        with pytest.raises(DimensionError):
            f(images(5), images(), np.ones(4))
        with pytest.raises(RankError):
            f(images(), images(), np.ones(4))


def test_makes_arrays() -> None:
    assert B[Image, N](np.zeros((2, 4, 3), np.uint8)).shape == (2, 4, 3)
    with pytest.raises(DimensionError):
        B[Image, N](np.zeros((2, 4, 4), np.uint8))


def test_refuses() -> None:
    for item in Image, (Image,), ():
        with pytest.raises(TypeError, match="at least one dimension"):
            B[item]
    for tp in int, list[Image], N, "Image", Image | int:
        with pytest.raises(TypeError, match="takes a type of arrays"):
            B[tp, N]
    with pytest.raises(TypeError, match="only one part"):
        B[A[tuple[*Batch]], *tuple[int, ...]]
    with pytest.raises(TypeError, match="only for annotations"):
        B(Image, N)

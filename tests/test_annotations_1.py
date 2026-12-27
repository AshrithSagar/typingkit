"""
Annotation tests
=======
The kinds of annotations that type arguments may use.
"""
# tests/test_annotations_1.py

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NewType

import numpy as np
import pytest
import typing_extensions
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    ItemError,
    LengthError,
    RuntimeGeneric,
    SizedDataclass,
    SizedDict,
    SizedList,
    SizeError,
)
from typingkit.core.generics import unwrap_annotation
from typingkit.numpy import DimensionError, DTypeError, TypedNDArray, enforce_shapes
from typingkit.numpy.dims import Add

# Type checkers don't follow what is only decided at runtime
S: Any = SizedList
D: Any = SizedDict
A: Any = TypedNDArray
z = np.zeros


class TestNestedContainers:
    """A container inside another is checked against the part that describes it."""

    @pytest.mark.parametrize(
        "item_type", [Any, object, list[int], Sequence[int], SizedList, S[int, int]]
    )
    def test_accepted(self, item_type: Any) -> None:
        inner = SizedList([1])
        assert S[int, item_type]([inner])[0] is inner
        S[int, item_type]([]).append(inner)

    def test_optional(self) -> None:
        Pair = S[Literal[2], int]
        S[int, Pair | None]([S([1, 2]), None])
        with pytest.raises(LengthError):
            S[int, Pair | None]([S([1])])
        with pytest.raises(LengthError):
            S[int, Pair | None]([]).append(S([1]))
        with pytest.raises(LengthError):
            D[int, str, Pair | None]({"a": S([1])})

    def test_arrays_in_a_union(self) -> None:
        Pair = A[tuple[Literal[2]]]
        S[int, Pair | int]([A(z(2)), 1])
        with pytest.raises(DimensionError):
            S[int, Pair | int]([A(z(3))])

    def test_attribute(self) -> None:
        class Box[T](RuntimeGeneric[T]):
            items: "SizedList[Literal[2], T] | None"

            def __init__(self, items: Any) -> None:
                self.items = items

        Box[int](None)
        Box[int](S([1, 2]))


type Three = Literal[3]
type Whole = int
type Pair[T] = tuple[T, T]
type Row = SizedList[Literal[2], int]
type MaybeRow = Row | None
OldAlias = typing_extensions.TypeAliasType("OldAlias", int)
UserId = NewType("UserId", int)


class TestContainers:
    @pytest.mark.parametrize(
        "item_type",
        [
            Whole,
            OldAlias,
            UserId,
            Annotated[int, "note"],
            Annotated[int, ["not hashable"]],
            Annotated[Whole, "note"],
            Whole | None,
        ],
        ids=str,
    )
    def test_item_type(self, item_type: Any) -> None:
        S[int, item_type]([1]).append(2)
        with pytest.raises(ItemError):
            S[int, item_type](["a"])
        with pytest.raises(ItemError):
            S[int, item_type]([1]).append("a")

    @pytest.mark.parametrize(
        "length",
        [Three, Annotated[Literal[3], []], AtLeast[Three], Three | Literal[4]],  # type: ignore[misc]
        ids=str,
    )
    def test_length(self, length: Any) -> None:
        assert len(S[length, int]([1, 2, 3])) == 3
        with pytest.raises(LengthError):
            S[length, int]([1])
        with pytest.raises(LengthError):
            S[length, int]([1, 2, 3]).pop()

    @pytest.mark.parametrize("item_type", [Row, MaybeRow, Annotated[Row, "note"]])
    def test_nested_container(self, item_type: Any) -> None:
        S[int, item_type]([S([1, 2])])
        with pytest.raises(LengthError):
            S[int, item_type]([S([1])])

    def test_dataclass(self) -> None:
        N = TypeVar("N", bound=int, default=int)

        @dataclass
        class Table(SizedDataclass[N]):
            row: Row
            maybe: MaybeRow
            named: Annotated[SizedList[N, str], "note"]

        T: Any = Table
        T(S([1, 2]), None, S(["a"]))
        with pytest.raises(LengthError):
            T(S([1]), None, S(["a"]))
        with pytest.raises(LengthError):
            T(S([1, 2]), S([1]), S(["a"]))
        with pytest.raises(LengthError):
            T[Literal[2]](S([1, 2]), None, S(["a"]))


def test_unwrap_annotation() -> None:
    type Swapped[A, B] = dict[B, A]
    assert unwrap_annotation(Swapped[int, str]) == dict[str, int]
    assert unwrap_annotation(Pair[int]) == tuple[int, int]
    assert unwrap_annotation(Annotated[Whole, 1]) is int
    assert unwrap_annotation(UserId) is int
    assert unwrap_annotation(list[Whole]) == list[Whole]  # Only the outermost


N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)

type Shape = tuple[Literal[3]]
type Swapped[P: int, Q: int] = tuple[Q, P]
type Next[P: int] = Add[P, Literal[1]]
type Float64 = np.dtype[np.float64]
type Scalar = np.floating
type Vector[P: int] = TypedNDArray[tuple[P]]
type MaybeVector[P: int] = Vector[P] | None


class TestArrays:
    @pytest.mark.parametrize(
        "shape",
        [
            Shape,
            tuple[Three],
            tuple[Annotated[Literal[3], "points"]],
            Annotated[tuple[Literal[3]], []],
            tuple[Next[Literal[2]]],
            tuple[Three, ...],
        ],
        ids=str,
    )
    def test_shape(self, shape: Any) -> None:
        A[shape](z(3))
        with pytest.raises(DimensionError):
            A[shape](z(4))

    def test_alias_with_parameters(self) -> None:
        A[Swapped[Literal[2], Literal[3]]](z((3, 2)))
        with pytest.raises(DimensionError):
            A[Swapped[Literal[2], Literal[3]]](z((2, 3)))
        A[tuple[N, Next[N]]](z((3, 4)))  # type: ignore[valid-type]
        with pytest.raises(DimensionError):
            A[tuple[N, Next[N]]](z((3, 3)))  # type: ignore[valid-type]

    @pytest.mark.parametrize(
        "dtype",
        [
            Float64,
            np.dtype[Scalar],
            np.dtype[Annotated[np.float64, "metres"]],
            Annotated[np.dtype[np.float64], "metres"],
            np.dtype[Scalar | np.bool],
        ],
        ids=str,
    )
    def test_dtype(self, dtype: Any) -> None:
        A[tuple[int], dtype](z(3))
        with pytest.raises(DTypeError):
            A[tuple[int], dtype](z(3, int))

    def test_enforce_shapes(self) -> None:
        @enforce_shapes
        def f(
            a: Vector[N],
            b: Annotated[TypedNDArray[tuple[Annotated[N, "same"]]], "note"],
            c: MaybeVector[N] = None,
            d: TypedNDArray[tuple[Next[N]], Float64] | None = None,
        ) -> Vector[N]:
            return a

        call: Any = f
        call(A(z(3)), A(z(3)))
        call(A(z(3)), A(z(3)), A(z(3)), A(z(4)))
        for wrong in [(z(4),), (z(3), z(4)), (z(3), None, z(3))]:
            with pytest.raises(DimensionError):
                call(A(z(3)), *wrong)
        with pytest.raises(DTypeError):
            call(A(z(3)), A(z(3)), None, z(4, int))

    def test_enforce_shapes_on_containers(self) -> None:
        @enforce_shapes
        def f(a: Vector[N], names: Annotated[SizedList[N, str], "note"]) -> None: ...

        f(A(z(1)), SizedList(["a"]))
        with pytest.raises(SizeError):
            f(A(z(2)), SizedList(["a"]))

    def test_dataclass(self) -> None:
        @dataclass
        class Batch(SizedDataclass[N]):
            a: Vector[N]
            b: TypedNDArray[tuple[Annotated[N, "same"]]]

        B: Any = Batch
        B(z(3), z(3))
        with pytest.raises(SizeError):
            B(z(3), z(4))

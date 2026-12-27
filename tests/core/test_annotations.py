"""
Annotation tests
=======
The kinds of annotations that type arguments may use.
"""
# tests/core/test_annotations.py

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, List, Literal, NewType, Tuple, Unpack, cast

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
    SizedListOptions,
    SizeError,
)
from typingkit.core.generics import describes_generic, unwrap_annotation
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


def test_wrong_items_with_annotations_that_are_not_hashable() -> None:
    for item_type in (list[Annotated[int, []]], tuple[Annotated[int, []], ...]):
        with pytest.raises(ItemError):
            S[int, item_type]([1])
        with pytest.raises(ItemError):
            S[int, item_type | None](["a"])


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


type Json = dict[str, Json] | list[Json] | str | int | None


class TestNestedItems:
    """The items of builtin containers in a container are checked too."""

    @pytest.mark.parametrize(
        ("item_type", "good", "bad"),
        [
            (list[int], [1, 2], [1, "a"]),
            (list[int], [], ("a",)),
            (set[int], {1}, {"a"}),
            (frozenset[int], frozenset({1}), frozenset({"a"})),
            (deque[int], deque([1]), deque(["a"])),
            (Sequence[int], (1, 2), (1, "a")),
            (Iterable[int], [1], ["a"]),
            (tuple[int, str], (1, "a"), ("a", 1)),
            (tuple[int, str], (1, "a"), (1,)),
            (tuple[int, ...], (1, 2, 3), (1, "a")),
            (tuple[int, ...], (), ("a",)),
            (tuple[()], (), (1,)),
            (dict[str, int], {"a": 1}, {"a": "b"}),
            (dict[str, int], {}, {1: 1}),
            (Mapping[str, int], {"a": 1}, {1: 1}),
            (list[list[int]], [[1], []], [[1], ["a"]]),
            (list[int] | None, None, ["a"]),
            (list[int] | list[str], ["a"], [1.5]),
            (list[Any], ["a", 1], {}),
            (list[float], [1, 2.5], ["a"]),
            (List[int], [1], ["a"]),  # pyright: ignore[reportDeprecated]
            (Tuple[int, ...], (1,), ("a",)),  # pyright: ignore[reportDeprecated]
            (Pair[int], (1, 2), (1, 2, 3)),
            (Json, {"a": [1, None, {"b": "c"}]}, {"a": [1.5]}),
            (Sequence[str], "abc", 1),
        ],
        ids=str,
    )
    def test_item_type(self, item_type: Any, good: Any, bad: Any) -> None:
        S[int, item_type]([good]).append(good)
        with pytest.raises(ItemError):
            S[int, item_type]([bad])
        with pytest.raises(ItemError):
            S[int, item_type]([good]).append(bad)

    @pytest.mark.parametrize(
        "item_type",
        [
            tuple,
            Tuple,  # pyright: ignore[reportDeprecated]
            tuple[int, *tuple[str, ...]],
            tuple[int, Unpack[tuple[str, ...]]],
        ],
        ids=str,
    )
    def test_tuples_without_fixed_items(self, item_type: Any) -> None:
        S[int, item_type]([(1, "a", "b")])
        with pytest.raises(ItemError):
            S[int, item_type]([[1]])

    def test_dict_values(self) -> None:
        D[int, str, list[int]]({"a": [1]})
        with pytest.raises(ItemError, match="Value of key 'a'"):
            D[int, str, list[int]]({"a": ["b"]})

    def test_message(self) -> None:
        with pytest.raises(ItemError, match=r"expected 'list\[int\]', got \['a'\]$"):
            S[int, list[int]]([["a"]])
        with pytest.raises(ItemError, match=r"expected 'list\[int\]', got 'int'$"):
            S[int, list[int]]([1])

    def test_iterators_are_not_consumed(self) -> None:
        items = iter(["a"])
        S[int, Iterable[int]]([items])
        assert list(items) == ["a"]

    def test_scoped_validate_item_type_off(self) -> None:
        with SizedListOptions.scoped(validate_item_type=False):
            S[int, list[int]]([["a"]])


class TestUnions:
    """The type of the value decides which part of a union it is checked against."""

    def test_different_types(self) -> None:
        @dataclass
        class Table(SizedDataclass[N]):
            index: TypedNDArray[tuple[N]]
            names: TypedNDArray[tuple[N]] | SizedList[N, str] | None

        T: Any = Table
        T(z(2), S(["a", "b"]))
        T(z(2), z(2))
        T(z(2), None)
        with pytest.raises(SizeError):
            T(z(2), S(["a"]))
        with pytest.raises(SizeError):
            T(z(2), z(3))

    def test_nested(self) -> None:
        item_type = S[Literal[2], int] | D[Literal[1], str, int]
        S[int, item_type]([S([1, 2]), D({"a": 1})])
        with pytest.raises(LengthError):
            S[int, item_type]([S([1])])
        with pytest.raises(LengthError):
            S[int, item_type]([D({})])

    def test_enforce_shapes(self) -> None:
        @enforce_shapes
        def f(a: Vector[N], b: Vector[N] | SizedList[N, int]) -> None: ...

        f(A(z(2)), A(z(2)))
        f(A(z(2)), SizedList([1, 2]))
        with pytest.raises(DimensionError):
            f(A(z(2)), A(z(3)))
        with pytest.raises(SizeError):
            f(A(z(2)), SizedList([1]))

    def test_other_kinds_of_arrays(self) -> None:
        class Tensor:
            shape = (3,)

        @enforce_shapes
        def f(a: Vector[Literal[2]] | None) -> None: ...

        with pytest.raises(DimensionError):
            f(cast(Any, Tensor()))


@pytest.mark.parametrize(
    ("item_type", "expected"),
    [
        (int, False),
        (Any, False),
        (list[int], False),
        (int | None, False),
        (SizedList, False),
        (Row, True),
        (MaybeRow, True),
        (Annotated[Row, "note"], True),
        (UserId | Row, True),
        (A[tuple[Three]], True),
    ],
    ids=str,
)
def test_describes_generic(item_type: Any, expected: bool) -> None:
    assert describes_generic(item_type) is expected

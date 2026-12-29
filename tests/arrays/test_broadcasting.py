"""
Broadcasting tests
=======
Sizes that may be 1 instead, as in ``tuple[*Broadcast[*Batch], N | Literal[1]]``.
"""
# tests/arrays/test_broadcasting.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated"

from dataclasses import dataclass
from itertools import product
from typing import Any, Literal, TypeVarTuple, Unpack

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric, SizeError, TypedDataclass, _quick
from typingkit.numpy import (
    DimensionError,
    RankError,
    ShapeError,
    TypedNDArray,
    enforce_types,
)
from typingkit.numpy.dims import Add, Broadcast

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Few = TypeVar("Few", bound=Literal[2, 3])
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray
One = Literal[1]
SHAPES = [s for rank in range(4) for s in product((0, 1, 2, 3), repeat=rank)]


def ones(*shape: int) -> Any:
    return np.ones(shape)


def broadcast_shape(*shapes: tuple[int, ...]) -> tuple[int, ...] | None:
    try:
        return np.broadcast_shapes(*shapes)
    except ValueError:
        return None


# ── Against NumPy ─────────────────────────────────────────────────────────────


@enforce_types
def both(
    a: A[tuple[*Broadcast[*Batch]]], b: A[tuple[*Broadcast[*Batch]]], result: Any
) -> A[tuple[*Batch]]:
    return result


@enforce_types
def to_first(a: A[tuple[*Batch]], b: A[tuple[*Broadcast[*Batch]]]) -> None: ...


@enforce_types
def to_second(b: A[tuple[*Broadcast[*Batch]]], a: A[tuple[*Batch]]) -> None: ...


def test_same_as_numpy() -> None:
    for first, second in product(SHAPES, SHAPES[::3]):
        a, b, expected = ones(*first), ones(*second), broadcast_shape(first, second)
        if expected is None:
            with pytest.raises(DimensionError, match="can't be broadcast"):
                both(a, b, None)
        else:
            both(a, b, a + b)
            with pytest.raises(DimensionError, match="return value"):
                both(a, b, ones(*expected, 2))
        for function, args in (to_first, (a, b)), (to_second, (b, a)):
            if expected == first:  # The other has to fit this one, not the reverse
                function(*args)
            else:
                with pytest.raises(DimensionError):
                    function(*args)


def test_single_dimensions_same_as_numpy() -> None:
    @enforce_types
    def f(a: A[tuple[N | One]], b: A[tuple[One | N]], c: A[tuple[N]]) -> None: ...

    for a, b, c in product(range(5), repeat=3):
        if broadcast_shape((a,), (b,)) in ((c,), (1,)) and {a, b} <= {1, c}:
            f(ones(a), ones(b), ones(c))
        else:
            with pytest.raises(DimensionError):
                f(ones(a), ones(b), ones(c))


# ── One array ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("dims", "right", "wrong"),
    [
        ((N | One, N), [(1, 5), (5, 5), (1, 1)], [(5, 1), (3, 5)]),
        ((N | One, N | One), [(1, 5), (5, 1), (5, 5)], [(3, 5)]),
        ((Few | One,), [(1,), (2,), (3,)], [(4,), (0,)]),
        (
            (*Broadcast[Literal[4], Literal[3]],),
            [(), (3,), (1, 3), (4, 1)],
            [(4,), (1, 4, 3)],
        ),
        ((*Broadcast[M, N], M, N), [(2, 3), (3, 2, 3), (1, 1, 2, 3)], [(2, 2, 3)]),
        ((*Broadcast[*Batch, N], N), [(5,), (5, 5), (1, 5), (9, 1, 5)], [(2, 5), ()]),
        ((*Broadcast[Unpack[tuple[int, ...]], N], N), [(5,), (7, 8, 1, 5)], [(2, 5)]),
        (
            (*Broadcast[Add[Literal[1], Literal[1]]], N),
            [(9,), (2, 9), (1, 9)],
            [(3, 9)],
        ),
        ((N, *Broadcast[Add[N, One]]), [(2,), (2, 3), (2, 1)], [(2, 2)]),
    ],
    ids=str,
)
def test_shapes(dims: Any, right: Any, wrong: Any) -> None:
    alias = A[tuple[dims]]

    @enforce_types
    def f(a: alias) -> None: ...

    for shape in right:
        assert alias(ones(*shape)).shape == shape
        f(ones(*shape))
    for shape in wrong:
        with pytest.raises(ShapeError):
            alias(ones(*shape))
        with pytest.raises(ShapeError):
            f(ones(*shape))


def test_type_arguments() -> None:
    alias = A[tuple[*Broadcast[*Batch], N | One]]
    given = alias[Literal[4], Literal[5], Literal[3]]
    shape: Any
    for shape in (4, 5, 3), (5, 3), (1, 5, 1), (1,):
        given(ones(*shape))
    for shape in (4, 4, 3), (5, 2), (4, 5, 3, 3):
        with pytest.raises(ShapeError):
            given(ones(*shape))
    with pytest.raises(RankError, match="^Expected at most 3 dimensions, got 4$"):
        given(ones(1, 1, 1, 1))


def test_only_the_first_varies() -> None:
    for dims in [(*Broadcast[N, *Batch],), (*Broadcast[*Batch], *Batch)]:
        with pytest.raises(TypeError, match="[Oo]nly"):
            A[tuple[dims]](ones(2))


# ── Functions and classes ─────────────────────────────────────────────────────


def test_errors() -> None:
    with pytest.raises(DimensionError) as info:
        both(ones(8, 5), ones(4, 5), None)
    assert str(info.value) == (
        f"In both(...), parameter `b` [{Batch}]: (4, 5) can't be broadcast with (8, 5)"
    )
    with pytest.raises(DimensionError) as info:
        to_second(ones(8, 5), ones(5))
    assert str(info.value) == (
        f"In to_second(...), parameter `b` [{Batch}]: (8, 5) can't be broadcast to (5,)"
    )
    with pytest.raises(DimensionError, match=r"^Dimension 0 \[~N\]: 3 can't be"):
        A[tuple[N | One, N]](ones(3, 5))


def test_numbers_and_computed_sizes() -> None:
    @enforce_types
    def f(
        n: N, a: A[tuple[N | One]], b: A[tuple[N | One]], c: A[tuple[Add[N, One]]]
    ) -> None: ...

    f(3, ones(3), ones(1), ones(4))
    f(3, ones(1), ones(1), ones(4))
    with pytest.raises(DimensionError):
        f(3, ones(2), ones(1), ones(4))
    with pytest.raises(DimensionError):
        f(3, ones(3), ones(1), ones(3))


def test_arrays_made_while_it_runs() -> None:
    @enforce_types
    def f(
        a: A[tuple[*Broadcast[*Batch]]], b: A[tuple[*Broadcast[*Batch]]], *to: int
    ) -> None:
        A[tuple[*Broadcast[*Batch]]](ones(to[-1]))
        A[tuple[*Batch]](ones(*to))

    f(ones(2, 1), ones(3), 2, 3)
    with pytest.raises(DimensionError, match="mismatch"):
        f(ones(2, 1), ones(3), 3, 3)
    with pytest.raises(DimensionError, match=r"\(4,\) can't be broadcast to \(2, 3\)"):
        f(ones(2, 1), ones(3), 2, 4)


class Model(RuntimeGeneric[*Batch, N]):
    @enforce_types
    def fit(
        self,
        x: A[tuple[*Broadcast[*Batch], N]],
        y: A[tuple[*Broadcast[*Batch], N | One]],
    ) -> None: ...

    @enforce_types
    def score(self, x: A[tuple[*Batch, N]]) -> None: ...


def test_instances_keep_what_they_are_broadcast_to() -> None:
    model: Any = Model()
    with pytest.raises(DimensionError):
        model.fit(ones(2, 3), ones(4, 3))
    model.fit(ones(8, 1, 3), ones(5, 1))
    model.score(ones(8, 5, 3))
    model.fit(ones(3), ones(1))
    with pytest.raises(DimensionError, match="class-level"):
        model.score(ones(8, 1, 3))
    with pytest.raises(DimensionError, match="to"):
        model.fit(ones(4, 3), ones(1))

    given: Any = Model
    model = given[Literal[2], int]()
    model.fit(ones(1, 3), ones(1))
    with pytest.raises(DimensionError):
        model.fit(ones(5, 3), ones(1))


@dataclass
class Scaled(TypedDataclass[*Batch, N]):
    x: A[tuple[*Batch, N]]
    scale: A[tuple[*Broadcast[*Batch], N | One]]


@dataclass
class Two(TypedDataclass[N]):
    a: A[tuple[N | One]]
    b: A[tuple[N | One]]


def test_dataclasses() -> None:
    scaled: Any = Scaled
    two: Any = Two
    for _ in range(_quick.CALLS_BEFORE + 2):
        scaled(ones(8, 5, 3), ones(1))
        scaled(ones(8, 5, 3), ones(5, 3))
        scaled(ones(8, 5, 3), ones(8, 5, 3))
        two(ones(1), ones(4))
        for shape in (4, 3), (8, 3), (8, 5, 2), (1, 8, 5, 3):
            with pytest.raises((SizeError, ShapeError)):
                scaled(ones(8, 5, 3), ones(*shape))
        with pytest.raises((SizeError, ShapeError)):
            two(ones(3), ones(4))
    two[Literal[4]](ones(1), ones(4))
    with pytest.raises((SizeError, ShapeError)):
        two[Literal[4]](ones(3), ones(1))


@pytest.mark.parametrize(
    ("annotation", "result"),
    [
        (A[tuple[N | One, N]], ones(1, 2)),
        (list[A[tuple[N | One]]], [ones(1), ones(2)]),
    ],
)
def test_size_first_seen_in_the_result(annotation: Any, result: Any) -> None:
    @enforce_types
    def f(x: A[tuple[N]] | None = None) -> annotation:
        return result

    for _ in range(_quick.CALLS_BEFORE + 2):
        assert f() is result
        assert f(ones(2)) is result
        with pytest.raises(DimensionError):
            f(ones(3))


def test_size_of_a_dataclass_first_seen_in_a_list() -> None:
    @dataclass
    class Data(TypedDataclass[N]):
        scale: A[tuple[N | One]]
        rows: list[A[tuple[N]]]
        edges: A[tuple[Add[N, One]]]

    make: Any = Data
    for _ in range(_quick.CALLS_BEFORE + 2):
        make(ones(1), [ones(3)], ones(4))
        make(ones(1), [], ones(2))
        for scale, row, edges in (1, 3, 2), (1, 3, 3), (2, 3, 4):
            with pytest.raises((SizeError, DimensionError)):
                make(ones(scale), [ones(row)], ones(edges))

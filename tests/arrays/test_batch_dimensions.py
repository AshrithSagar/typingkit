"""
Batch dimension tests
=======
Shapes with any number of dimensions in them, such as ``tuple[*Batch, N]``.
"""
# tests/arrays/test_batch_dimensions.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated"

from dataclasses import dataclass
from itertools import product
from typing import Any, Generic, Literal, TypeVarTuple, Unpack

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric, SizedList, SizeError, TypedDataclass
from typingkit.numpy import (
    DimensionError,
    DTypeError,
    RankError,
    ShapeError,
    TypedNDArray,
    enforce_types,
)
from typingkit.numpy.dims import Add

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Batch = TypeVarTuple("Batch")
Other = TypeVarTuple("Other")
A: Any = TypedNDArray

type Stacked[*B, K] = A[tuple[*B, K]]
Pair = tuple[Literal[2], Literal[3]]
ANY = Unpack[tuple[int, ...]]


def ones(*shape: int) -> Any:
    return np.ones(shape)


# ── One array ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("dims", "right", "wrong"),
    [
        ((*Batch,), [(), (1,), (2, 3)], []),
        ((*Batch, N), [(1,), (2, 3), (4, 5, 6)], [()]),
        ((N, *Batch, N), [(2, 2), (2, 5, 2)], [(2,), (2, 3), (2, 2, 3)]),
        ((2, *Batch), [(2,), (2, 9)], [(), (3,), (3, 2)]),
        ((*Batch, Literal[3, 4]), [(3,), (1, 4)], [(5,), (3, 5)]),
        ((*Batch, N, Add[Literal[1], Literal[1]]), [(7, 2)], [(2,), (2, 7)]),
        ((*Batch, N, Add[N, Literal[1]]), [(2, 3), (9, 2, 3)], [(3, 2)]),
        ((ANY, 3), [(3,), (1, 2, 3)], [(), (3, 1)]),
        ((3, ANY, N, N), [(3, 1, 1), (3, 5, 2, 2)], [(3, 1), (3, 1, 2)]),
        ((Unpack[tuple[N, ...]], 9), [(9,), (2, 2, 9)], [(2, 3, 9)]),
        ((Unpack[tuple[Literal[2], ...]],), [(), (2, 2)], [(2, 3)]),
        ((Unpack[tuple[Any, ...]], 9), [(9,), (2, 9)], [(2,)]),
        ((Unpack[Pair], N), [(2, 3, 1)], [(2, 3), (3, 2, 1)]),
        ((*Pair, *Batch), [(2, 3), (2, 3, 1)], [(2,)]),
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


def test_against_trying_every_split() -> None:
    """Compare to a check that only follows the definition."""
    kinds: list[Any] = [M, N, 2, Literal[1, 2], *Batch, ANY]
    shapes = [s for rank in range(5) for s in product((1, 2, 3), repeat=rank)]
    for dims in product(kinds, repeat=3):
        variadic = [i for i, dim in enumerate(dims) if dim in (kinds[4], ANY)]
        if len(variadic) != 1:
            continue
        for shape in shapes:
            count = len(shape) - 2
            fits = count >= 0
            if fits:
                (at,) = variadic
                sizes: dict[Any, int] = {}
                single = [*dims[:at], *dims[at + 1 :]]
                for dim, size in zip(single, shape[:at] + shape[at + count :]):
                    if dim == 2:
                        fits &= size == 2
                    elif dim == Literal[1, 2]:
                        fits &= size in (1, 2)
                    else:
                        fits &= sizes.setdefault(dim, size) == size
            try:
                A[tuple[dims]](ones(*shape))
            except ShapeError:
                assert not fits, (dims, shape)
            else:
                assert fits, (dims, shape)


def test_type_arguments() -> None:
    alias = A[tuple[*Batch, N]]
    two = Literal[2]
    alias[two, Literal[5], Literal[3]](ones(2, 5, 3))
    alias[two](ones(2))  # Without any others
    alias[ANY, two](ones(7, 7, 2))
    alias[*Batch, two](ones(7, 7, 2))
    Stacked[two, Literal[3]].__value__  # An alias made by a type statement
    for argument, shape in [
        ((two, Literal[3]), (2, 4)),
        ((two, Literal[3]), (2, 2, 3)),
        ((two,), (2, 2)),
        ((ANY, two), (2, 3)),
    ]:
        with pytest.raises(ShapeError):
            alias[argument](ones(*shape))


@pytest.mark.parametrize(
    "dims",
    [(*Batch, *Other), (*Batch, N, *Batch), (*Batch, ANY)],
)
def test_only_one_in_a_shape(dims: Any) -> None:
    with pytest.raises(TypeError, match="only one part with any number"):
        A[tuple[dims]](ones(2))


def test_errors_say_what_is_wrong() -> None:
    with pytest.raises(RankError, match="^Expected at least 2 dimensions, got 1$"):
        A[tuple[*Batch, M, N]](ones(1))
    with pytest.raises(DimensionError, match="^Dimension 3: expected one of"):
        A[tuple[*Batch, Literal[2, 3]]](ones(1, 1, 1, 4))


# ── Functions ─────────────────────────────────────────────────────────────────


@enforce_types
def norm(x: A[tuple[*Batch, N]], result: Any = None) -> A[tuple[*Batch]]:
    return x.sum(-1) if result is None else result


@enforce_types
def matmul(
    a: A[tuple[*Batch, M, N]],
    b: A[tuple[*Batch, N, M]],
) -> A[tuple[*Batch, M, M]]:
    return a @ b


def test_shared_in_a_call() -> None:
    assert norm(ones(2, 5, 3)).shape == (2, 5)
    norm(ones(3))
    matmul(ones(2, 3), ones(3, 2))
    matmul(ones(4, 5, 2, 3), ones(4, 5, 3, 2))
    with pytest.raises(DimensionError) as info:
        matmul(ones(4, 5, 2, 3), ones(4, 6, 3, 2))
    assert str(info.value) == (
        f"In matmul(...), parameter `b` [{Batch}] expected (4, 5)"  # ~Batch since 3.15
        " (method-level binding), got (4, 6)"
    )
    with pytest.raises(DimensionError, match=r"\[~?Batch\] expected \(4,\).*got \(\)"):
        matmul(ones(4, 2, 3), ones(3, 2))
    with pytest.raises(DimensionError, match="`b` dimension 1 .~N. expected 3"):
        matmul(ones(4, 2, 3), ones(4, 5, 2))
    with pytest.raises(DimensionError, match=r"return value \[~?Batch\]"):
        norm(ones(2, 3), ones(3))
    with pytest.raises(RankError):
        norm(np.float64(1))


def test_other_functions_are_apart() -> None:
    @enforce_types
    def outer(x: A[tuple[*Batch]]) -> None:
        norm(ones(7, 3))

    outer(ones(2, 5))
    outer(ones(3))


def test_with_other_types() -> None:
    @enforce_types
    def f(
        items: list[A[tuple[*Batch, N]]],
        names: SizedList[N, str],
        n: N,
        x: A[tuple[*Batch]] | None = None,
    ) -> None: ...

    call: Any = f
    call([ones(4, 2), ones(4, 2)], ["a", "b"], 2, ones(4))
    call([ones(4, 2)], ["a", "b"], 2)
    with pytest.raises(DimensionError):
        call([ones(4, 2), ones(5, 2)], ["a", "b"], 2)
    with pytest.raises(SizeError):
        call([ones(4, 2)], ["a"], 1)
    with pytest.raises(DimensionError):
        call([ones(4, 2)], ["a", "b"], 2, ones(5))


def test_unions() -> None:
    F32, F64 = np.dtype[np.float32], np.dtype[np.float64]

    @enforce_types
    def f(
        a: A[tuple[*Batch, Literal[3]], F32] | A[tuple[*Batch, Literal[4]], F64],
        b: A[tuple[*Batch]],
    ) -> None: ...

    f(np.ones((2, 3), np.float32), ones(2))
    f(ones(2, 4), ones(2))
    with pytest.raises(DimensionError):
        f(ones(2, 4), ones(3))
    with pytest.raises((ShapeError, DTypeError)):
        f(ones(2, 3), ones(2))


def test_type_parameters_and_plain_arrays() -> None:
    @enforce_types
    def f[*B, K: int](
        x: np.ndarray[tuple[*B, K]],
        y: "np.ndarray[tuple[*B]]",
    ) -> None: ...

    call: Any = f
    call(ones(2, 3), ones(2))
    with pytest.raises(DimensionError):
        call(ones(2, 3), ones(3))


def test_any_dimensions_are_not_compared() -> None:
    @enforce_types
    def f(a: A[tuple[ANY, N]], b: A[tuple[ANY, N]], n: N) -> None: ...

    f(ones(2, 3), ones(4, 5, 3), 3)
    with pytest.raises(DimensionError):
        f(ones(2, 3), ones(2, 4), 3)

    @enforce_types
    def g(a: A[tuple[Unpack[tuple[N, ...]]]], n: N) -> None: ...

    g(ones(2, 2), 2)
    with pytest.raises(SizeError):
        g(ones(2, 2), 3)


def test_arrays_made_while_it_runs() -> None:
    @enforce_types
    def f(x: A[tuple[*Batch, N]], *shape: int) -> None:
        A[tuple[*Batch, N]](ones(*shape))

    f(ones(2, 5, 3), 2, 5, 3)
    with pytest.raises(DimensionError, match=r"Batch mismatch: expected \(2, 5\)"):
        f(ones(2, 5, 3), 5, 2, 3)
    with pytest.raises(DimensionError, match=r"~N mismatch at dimension 2"):
        f(ones(2, 5, 3), 2, 5, 4)


# ── Classes ───────────────────────────────────────────────────────────────────


class Model(RuntimeGeneric[*Batch, N]):
    @enforce_types
    def fit(self, x: A[tuple[*Batch, N]]) -> None: ...

    @enforce_types
    def score(self, y: A[tuple[*Batch]]) -> None: ...


class Plain(Generic[*Batch, N]):
    @enforce_types
    def fit(self, x: A[tuple[*Batch, N]]) -> None: ...

    @enforce_types
    def score(self, y: A[tuple[*Batch]]) -> None: ...


class Child(Plain[*Other, M], Generic[*Other, M]): ...


@pytest.mark.parametrize("cls", [Model, Plain, Child])
def test_instances_keep_them(cls: Any) -> None:
    model = cls()
    model.fit(ones(2, 5, 3))
    model.score(ones(2, 5))
    with pytest.raises(DimensionError, match=r"expected \(2, 5\) \(class-level"):
        model.score(ones(5, 2))
    cls().score(ones(5, 2))

    model = cls[Literal[2], Literal[5], int]()
    with pytest.raises(DimensionError, match=r"expected \(2, 5\)"):
        model.fit(ones(2, 4, 3))
    model.fit(ones(2, 5, 3))

    model = cls[Literal[2], int, int]()
    with pytest.raises(DimensionError, match=r"expected 2 dimensions \(2, any\)"):
        model.fit(ones(2, 3))
    with pytest.raises(DimensionError):
        model.fit(ones(3, 9, 3))
    model.fit(ones(2, 9, 3))
    with pytest.raises(DimensionError, match=r"expected \(2, 9\)"):
        model.score(ones(2, 8))

    cls[ANY, int]().fit(ones(1, 2, 3, 4))
    with pytest.raises(DimensionError, match=r"expected \(\)"):
        cls[int]().fit(ones(1, 2))


def test_given_to_a_base() -> None:
    class Images(Plain[Literal[2], Literal[5], N], Generic[N]): ...

    images: Any = Images()
    images.fit(ones(2, 5, 3))
    with pytest.raises(DimensionError):
        Images().fit(ones(2, 4, 3))

    class Rows(Plain[Literal[2], N], Generic[N]): ...

    rows: Any = Rows()
    rows.fit(ones(2, 3))
    with pytest.raises(DimensionError, match=r"expected \(2,\)"):
        Rows().fit(ones(5, 3))


def test_type_arguments_that_are_not_sizes() -> None:
    class Base(Generic[Unpack[Batch]]):
        @enforce_types
        def name(self, name: str) -> str:
            return name

    class Mixed(Base[str, Unpack[tuple[int, ...]]]): ...

    class Two(Base[str, bytes]): ...

    instance: Any
    for instance in Base[str, "int"](), Mixed(), Two(), Base():
        assert instance.name("a") == "a"


def test_of_the_class_that_makes_the_array() -> None:
    class Holder(RuntimeGeneric[*Batch, N]):
        def __init__(self, x: Any) -> None:
            self.x = A[tuple[*Batch, N]](x)

    holder: Any = Holder
    assert holder[Literal[2], int, Literal[3]](ones(2, 9, 3)).x.shape == (2, 9, 3)
    holder[int](ones(3))
    holder(ones(2, 3))
    with pytest.raises(ShapeError):
        holder[Literal[2], int, Literal[3]](ones(3, 9, 3))
    with pytest.raises(ShapeError):
        holder[int](ones(2, 3))


@dataclass
class Data(TypedDataclass[*Batch, N]):
    x: A[tuple[*Batch, N]]
    y: A[tuple[*Batch]]


@dataclass
class Split(TypedDataclass[*Batch, N]):
    train: Data[*Batch, N]
    test: Data[Literal[2], N] | None = None
    mask: A[tuple[*Batch]] | None = None


def test_dataclasses() -> None:
    data: Any = Data
    split: Any = Split
    data(ones(2, 5, 3), ones(2, 5))
    data[Literal[2], Literal[5], int](ones(2, 5, 3), ones(2, 5))
    with pytest.raises((SizeError, ShapeError)):
        data(ones(2, 5, 3), ones(2, 4))
    with pytest.raises((SizeError, ShapeError)):
        data[Literal[2], Literal[4], int](ones(2, 5, 3), ones(2, 5))

    train = data(ones(7, 5, 3), ones(7, 5))
    split(train, data(ones(2, 3), ones(2)), ones(7, 5))
    with pytest.raises((SizeError, ShapeError)):
        split(train, None, ones(7, 4))
    with pytest.raises((SizeError, ShapeError)):
        split(train, data(ones(3, 3), ones(3)))
    with pytest.raises((SizeError, ShapeError)):
        split(train, data(ones(2, 5, 3), ones(2, 5)))

    @enforce_types
    def f(data: Data[*Batch, N], mask: A[tuple[*Batch]]) -> None: ...

    f(train, ones(7, 5))
    with pytest.raises(ShapeError):
        f(train, ones(7, 4))

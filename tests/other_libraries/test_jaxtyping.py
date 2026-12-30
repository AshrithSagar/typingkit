"""
jaxtyping
=======
Annotations of jaxtyping and what they are in typingkit, as in
``docs/coming-from-jaxtyping.md``. Both have to accept and refuse the same.
"""
# tests/other_libraries/test_jaxtyping.py

# Shapes made at runtime aren't types to a type checker, and jaxtyping may be missing
# mypy: ignore-errors
# pyright: basic, reportMissingImports = false, reportUndefinedVariable = false
# ruff: noqa: F722, F821

from itertools import product
from typing import Any, Literal, TypeVarTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

jaxtyping: Any = pytest.importorskip("jaxtyping")
beartype: Any = pytest.importorskip("beartype").beartype

from typingkit.core import PerLeaf, PyTree, check_type, enforce_types  # noqa: E402
from typingkit.numpy import Batched, TypedNDArray  # noqa: E402
from typingkit.numpy.dims import Add, Broadcast, Mul, Sub  # noqa: E402

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
S = TypeVar("S")
T = TypeVar("T")
Batch = TypeVarTuple("Batch")
Shape = TypeVarTuple("Shape")
A: Any = TypedNDArray
Tree: Any = PyTree

F = np.dtype[np.floating]
# In a namespace, as these names are those of types here
j: Any = jaxtyping
Array = np.ndarray


def of(*dims: Any) -> Any:
    return A[tuple[dims], F]


def shaped(dims: str) -> Any:
    return j.Float[Array, dims]


def accepts(check: Any, types: tuple[Any, ...], values: tuple[Any, ...]) -> bool:
    def function(*args: Any) -> None: ...

    names = "xyz"[: len(types)]
    scope: dict[str, Any] = {}
    exec(f"def function({', '.join(names)}): ...", scope)
    function = scope["function"]
    function.__annotations__ = dict(zip(names, types))
    try:
        check(function)(*values)
    except Exception:
        return False
    return True


SHAPES = [
    np.ones(shape)
    for shape in [(), (1,), (2,), (3,), (4,), (6,), (2, 2), (2, 3), (3, 2), (1, 3)]
    + [(3, 4), (2, 3, 4), (1, 3, 4), (5, 2, 3)]
]


@pytest.mark.parametrize(
    "theirs, ours",
    [
        (["n"], [of(N)]),
        (["3"], [of(Literal[3])]),
        (["rows=2 cols=3"], [of(Literal[2], Literal[3])]),
        (["m n", "n"], [of(M, N), of(N)]),
        (["n n"], [of(N, N)]),
        ([""], [of()]),
        (["_"], [of(int)]),
        (["_n _n"], [of(int, int)]),
        (["..."], [of(*tuple[int, ...])]),
        (["... n", "n"], [of(*tuple[int, ...], N), of(N)]),
        (["*batch n", "*batch"], [of(*Batch, N), of(*Batch)]),
        (["n", "#n"], [of(N), of(N | Literal[1])]),
        (["*batch", "*#batch"], [of(*Batch), of(*Broadcast[*Batch])]),
        (["n", "n+1"], [of(N), of(Add[N, Literal[1]])]),
        (["n", "n-1"], [of(N), of(Sub[N, Literal[1]])]),
        (["m n", "m*n"], [of(M, N), of(Mul[M, N])]),
    ],
)
def test_shapes(theirs: list[str], ours: list[Any]) -> None:
    check = j.jaxtyped(typechecker=beartype)
    seen = set()
    for values in product(SHAPES, repeat=len(ours)):
        expected = accepts(check, tuple(map(shaped, theirs)), values)
        found = accepts(enforce_types, tuple(ours), values)
        assert found == expected, [value.shape for value in values]
        seen.add(found)
    assert seen == ({True} if theirs == ["..."] else {True, False})


@pytest.mark.parametrize(
    "name, ours",
    [
        ("Float", np.floating),
        ("Float32", np.float32),
        ("Int", np.signedinteger),
        ("UInt", np.unsignedinteger),
        ("Integer", np.integer),
        ("Complex", np.complexfloating),
        ("Inexact", np.inexact),
        ("Num", np.number),
        ("Bool", np.bool),
        ("Real", np.floating | np.integer),
        ("Shaped", np.generic),
    ],
)
def test_dtypes(name: str, ours: Any) -> None:
    for dtype in "f2 f4 f8 i1 i8 u1 u8 c8 c16 ?".split():
        value = np.ones(2, dtype)
        expected = isinstance(value, getattr(j, name)[Array, "n"])
        assert accepts(enforce_types, (A[tuple[N], np.dtype[ours]],), (value,)) == (
            expected
        ), dtype


def test_unions_and_more_dimensions() -> None:
    check = j.jaxtyped(typechecker=beartype)
    image = shaped("2 3")
    for theirs, ours in (
        (shaped("n") | shaped("m n"), of(N) | of(M, N)),
        (j.Float[image, "n"], Batched[of(Literal[2], Literal[3]), N]),
        (j.Float[image, "*batch"], Batched[of(Literal[2], Literal[3]), *Batch]),
    ):
        for value in SHAPES:
            expected = accepts(check, (theirs,), (value,))
            assert accepts(enforce_types, (ours,), (value,)) == expected


def test_pytrees() -> None:
    pytest.importorskip("jax")
    check = j.jaxtyped(typechecker=beartype)
    trees = [
        1,
        (1, 2),
        [1, 2],
        {"a": 1, "b": 2},
        {"a": 1},
        [(1, 2), (3, 4)],
        {"a": (1, 2), "b": (3, 4)},
        {"a": (1, 2), "b": 3},
        [1, [2, 3]],
        (1, "a"),
        (None, 1),
        [],
        {"a": [], "b": 1},
    ]
    P = j.PyTree
    for theirs, ours in (
        ((P[int],), (Tree[int],)),
        ((P[int, "S"], P[int, "S"]), (Tree[int, S], Tree[int, S])),
        (
            (P[int, "S"], P[int, "T"], P[int, "S T"]),
            (Tree[int, S], Tree[int, T], Tree[int, tuple[S, T]]),
        ),
        ((P[int, "S"], P[int, "S ..."]), (Tree[int, S], Tree[int, tuple[S, Any]])),
        ((P[int, "S"], P[int, "... S"]), (Tree[int, S], Tree[int, tuple[Any, S]])),
    ):
        for values in product(trees, repeat=len(ours)):
            expected = accepts(check, theirs, values)
            assert accepts(enforce_types, ours, values) == expected, (theirs, values)

    per_leaf = P[j.Float[Array, "?*shape"], "S"]
    same = Tree[A[tuple[*PerLeaf[*Shape]], F], S]
    arrays = [
        [np.ones(3), np.ones(4)],
        [np.ones(3), np.ones(3)],
        (np.ones(3), np.ones(4)),
        [np.ones((3, 1)), np.ones(4)],
    ]
    for values in product(arrays, repeat=2):
        expected = accepts(check, (per_leaf,) * 2, values)
        assert accepts(enforce_types, (same,) * 2, values) == expected


def test_inside_a_function() -> None:
    @j.jaxtyped(typechecker=beartype)
    def theirs(x: shaped("n"), y: Any) -> None:
        assert isinstance(y, shaped("n"))

    @enforce_types
    def ours(x: of(N), y: Any) -> None:
        check_type(y, of(N))

    for function in theirs, ours:
        function(np.ones(3), np.ones(3))
        with pytest.raises(Exception):  # noqa: B017
            function(np.ones(3), np.ones(4))

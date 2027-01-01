"""
Strategy tests
=======
Whether the values that ``typingkit.strategies`` makes fit their types.
"""
# tests/test_strategies.py

# mypy: disable-error-code="misc, valid-type, type-arg, empty-body"

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypeVarTuple, Unpack, overload

import numpy as np
import numpy.typing as npt
import pytest
from annotated_types import Ge, Gt, Interval, Le, Len, Lt, MultipleOf
from hypothesis import find, given, settings
from hypothesis import strategies as st
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    AtMost,
    PyTree,
    RuntimeGeneric,
    SizedDeque,
    SizedDict,
    SizedFrozenDict,
    SizedFrozenSet,
    SizedList,
    SizedSet,
    SizedTuple,
    TypedDataclass,
    enforce_types,
    fits_type,
)
from typingkit.numpy import Batched, DimensionError, TypedNDArray
from typingkit.numpy.dims import Add, Broadcast, Mul, Sub
from typingkit.strategies import arguments, from_type
from typingkit.values import (
    All,
    AllFinite,
    AllNonNegative,
    AllPositive,
    Positive,
    Probabilities,
)

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
Few = TypeVar("Few", bound=Literal[2, 3])
D = TypeVar("D", bound=np.generic)
F = TypeVar("F", bound=np.floating)
DT = TypeVar("DT", bound=np.dtype)
T = TypeVar("T", default=Any)
C = TypeVar("C", int, str)
Batch = TypeVarTuple("Batch")

A: Any = TypedNDArray
F32 = np.dtype[np.float32]
Vector = TypedNDArray[tuple[N]]
type Alias[X] = tuple[X, TypedNDArray[tuple[N]]]
add: Any = Add
mul: Any = Mul
sub: Any = Sub


@dataclass(frozen=True)
class Rollout(TypedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: Vector[N]
    names: SizedList[N, str]
    count: N


@dataclass
class Tree(TypedDataclass[T]):
    value: T
    rate: Positive = 1.0
    children: list[int] = field(default_factory=list[int])
    total: int = field(init=False, default=0)


@dataclass
class Ordinary:
    x: A[tuple[N]]
    y: A[tuple[N]]
    others: "list[Ordinary]" = field(default_factory=list["Ordinary"], init=False)


@dataclass
class Node:
    value: int
    children: "list[Node]"


TYPES: list[Any] = [
    # Arrays
    A,
    A[tuple[N]],
    A[tuple[N, N]],
    A[tuple[Literal[3], N], F32],
    A[tuple[Literal[2, 4]]],
    A[tuple[()]],
    A[tuple[int, ...]],
    A[tuple[*Batch, N]],
    A[tuple[M, *Batch, M]],
    A[tuple[Few, Few]],
    A[tuple[AtLeast[Literal[3]], AtMost[N], N]],
    A[tuple[N, add[N, Literal[1]], mul[M, N]]],
    A[tuple[M, N, sub[M, N]]],
    A[tuple[N, N | Literal[1]]],
    A[tuple[*Batch], np.dtype[np.floating]],
    A[tuple[N], np.dtype[np.integer]],
    A[tuple[N], np.dtype[np.bool]],
    A[tuple[N], np.dtype[np.str_]],
    A[tuple[N], np.dtype[np.datetime64]],
    A[tuple[N], np.dtype[np.int8 | np.uint8]],
    A[tuple[N], np.dtype[F]],
    A[tuple[N], DT],
    tuple[A[tuple[N], np.dtype[D]], A[tuple[N], np.dtype[D]]],
    npt.NDArray,
    npt.NDArray[np.int16],
    np.ndarray[tuple[N, N], F32],
    Batched[A[tuple[N]], M],
    # Rules
    AllFinite[A[tuple[N], np.dtype[F]]],
    AllPositive[A[tuple[N]]],
    AllNonNegative[A[tuple[N], np.dtype[np.integer]]],
    Probabilities[A[tuple[M, N], np.dtype[F]]],
    Annotated[A[tuple[N], np.dtype[np.uint8]], All(Ge(3), Lt(7.5))],
    Annotated[A[tuple[N], F32], All(Gt(0.1), Le(0.3))],
    Annotated[A[tuple[N], np.dtype[np.int8]], All(Interval(gt=-3, lt=1000))],
    Annotated[A[tuple[Literal[1]], np.dtype[np.int8]], All(MultipleOf(2))],
    Annotated[A[tuple[N]], Len(1, 3)],
    Annotated[int, Gt(3)],
    Annotated[list[A[tuple[N]]], Len(1)],
    Positive | None,
    # Containers
    SizedList[N, int],
    SizedList[N, A[tuple[N]]],
    SizedList[AtLeast[Literal[2]], str],
    SizedTuple[Literal[2], float],
    SizedDeque[N, int],
    SizedSet[N, int],
    SizedFrozenSet[Literal[3], str],
    SizedDict[N, str, A[tuple[N]]],
    SizedFrozenDict[N, int, int],
    list[A[tuple[N]]],
    tuple[N, A[tuple[N]]],
    tuple[A[tuple[N]], ...],
    dict[str, list[A[tuple[N]]]],
    Mapping[str, A[tuple[N]]],
    Sequence[A[tuple[N]]],
    deque[A[tuple[N]]],
    tuple[list[N], A[tuple[N]]],
    A[tuple[N]] | A[tuple[M, N]] | None,
    Alias[str],
    # Dataclasses
    Rollout,
    Rollout[Literal[3]],
    tuple[Rollout[N], A[tuple[N]]],
    tuple[Rollout, Rollout],
    Tree[int],
    Tree[A[tuple[N]]],
    tuple[add[N, Literal[1]], A[tuple[N]]],
    AtMost[Literal[3]],
    Ordinary,
    Node,
    # Others
    int,
    Any,
    dict[str, int],
    Literal["a", "b"],
    Callable[[int], str],
    T,
    tuple[C, C],
    None,
]


@pytest.mark.parametrize("tp", TYPES, ids=str)
def test_values_fit(tp: Any) -> None:
    @settings(max_examples=60, deadline=None)
    @given(from_type(tp))
    def check(value: Any) -> None:
        assert fits_type(value, tp)

    check()


def check_calls(func: Any, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    @settings(max_examples=100, deadline=None)
    @given(arguments(func, *args, **kwargs))
    def check(arguments: dict[str, Any]) -> None:
        func(**arguments)
        seen.append(arguments)

    check()
    return seen


def test_arguments_go_together() -> None:
    @enforce_types
    def func(
        a: A[tuple[M, N], np.dtype[F]],
        x: A[tuple[N], np.dtype[F]],
        n: N,
        rows: Rollout[M],
        *args: int,
        scale: Positive = 1.0,
        x2: A[tuple[*Batch, N]],
        y: A[tuple[*Broadcast[*Batch]]] | None = None,
        **kwargs: int,
    ) -> A[tuple[M], np.dtype[F]]:
        with np.errstate(all="ignore"):
            return TypedNDArray(a @ x)

    seen = check_calls(func)
    assert {len(arguments["x"]) for arguments in seen} == {1, 2, 3, 4, 5}
    assert {"scale" in arguments for arguments in seen} == {True, False}


def test_finds_a_wrong_function() -> None:
    @enforce_types
    def gram(x: TypedNDArray[tuple[M, N]]) -> TypedNDArray[tuple[N, N]]:
        with np.errstate(all="ignore"):
            return TypedNDArray(x @ x.T)

    def is_wrong(arguments: dict[str, Any]) -> bool:
        try:
            gram(**arguments)
        except DimensionError:
            return True
        return False

    simplest = find(arguments(gram), is_wrong)
    assert sorted(simplest["x"].shape) == [1, 2]
    assert not simplest["x"].any()


def test_sizes_and_given() -> None:
    def func(x: Vector[N], rate: float, other): ...  # type: ignore[no-untyped-def]

    given = {"rate": st.just(0.5), "other": st.just("a")}
    seen = check_calls(func, given, sizes=st.just(7))
    assert all(a["x"].shape == (7,) and a["rate"] == 0.5 for a in seen)


def test_methods() -> None:
    class Model(RuntimeGeneric[N]):
        @enforce_types
        def fit(self, x: Vector[N], y: Vector[M]) -> None: ...

        @classmethod
        @enforce_types
        def make(cls, x: Vector[N]) -> None: ...

    model = Model[int]()
    x: Any = np.ones(9)
    model.fit(x, x)
    seen = check_calls(model.fit)
    assert {len(arguments["x"]) for arguments in seen} == {9}
    sizes = {len(arguments["y"]) for arguments in seen}
    assert len(sizes) > 1 and sizes <= {1, 2, 3, 4, 5}  # Random, so maybe not all
    check_calls(Model.make)


def test_overloads() -> None:
    @overload
    def func(x: Vector[N], n: N) -> None: ...
    @overload
    def func(x: str) -> None: ...
    @enforce_types
    def func(x: Any, n: Any = None) -> None: ...

    seen = check_calls(func)
    assert {type(arguments["x"]) for arguments in seen} == {str, TypedNDArray}


def test_type_parameters_and_strings() -> None:
    @enforce_types
    def func[K: int](x: "TypedNDArray[tuple[K, K]]", k: "K") -> None: ...

    check_calls(func)


def test_what_it_can_not_make() -> None:
    def positional(x: int, /) -> None: ...
    def bare(x) -> None: ...  # type: ignore[no-untyped-def]

    for func, given, message in (
        (positional, None, "'x' of positional.* can't be given by name"),
        (bare, None, "'x' of bare.* has no annotation"),
    ):
        with pytest.raises(TypeError, match=message):
            check_calls(func, given)
    with pytest.raises(TypeError, match="has no parameter 'y'"):
        arguments(positional, {"y": st.none()})
    others: list[Any] = [PyTree[int], tuple[int, Unpack[tuple[Vector[N], ...]]]]
    for tp in others:
        with pytest.raises(TypeError, match="Give a strategy for it"):
            find(from_type(tp), lambda _: True)

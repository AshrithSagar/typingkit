"""
Stress tests of memory and limits
=======
"""
# tests/stress/test_limits.py

import gc
import tracemalloc
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from types import new_class
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    ItemError,
    LengthError,
    RuntimeGeneric,
    SizedList,
    TypedDataclass,
    _binding,
)
from typingkit.numpy import DimensionError, TypedNDArray, enforce_types
from typingkit.numpy.dims import Add

N = TypeVar("N", bound=int, default=int)
A: Any = TypedNDArray
S: Any = SizedList


@dataclass
class Batch(TypedDataclass[N]):
    a: TypedNDArray[tuple[N]]
    b: TypedNDArray[tuple[N]]


class Model(RuntimeGeneric[N]):
    @enforce_types
    def fit(self, a: TypedNDArray[tuple[N]]) -> None: ...


@enforce_types
def add(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...


def growth(work: Callable[[int], object], times: int = 1500) -> int:
    """The bytes that more of ``work`` leaves behind, once every cache is full."""
    used = list[int]()
    tracemalloc.start()
    try:
        for start in (0, times, 2 * times):
            for index in range(start, start + times):
                work(index)
            gc.collect()
            used.append(tracemalloc.get_traced_memory()[0])
        return used[-1] - used[-2]
    finally:
        tracemalloc.stop()


def fails(call: Callable[[], object]) -> None:
    try:
        call()
    except Exception:
        return
    raise AssertionError


vector = np.empty(3)
Triple = A[tuple[Literal[3]]]


@pytest.mark.parametrize(
    "work",
    [
        lambda i: Triple(vector),
        lambda i: fails(lambda: Triple(np.empty(4))),
        lambda i: add(vector, vector),
        lambda i: fails(lambda: add(vector, np.empty(4))),
        lambda i: Model().fit(vector),
        lambda i: Batch(np.empty(i % 5000), np.empty(i % 5000)),
        lambda i: S[int, int]([1, 2]).append(3),
        lambda i: A[tuple[Literal[i]]](np.empty(i)),
        lambda i: A[tuple[int], np.dtype[np.str_]](np.array(["a" * (i % 5000)])),
    ],
)
def test_nothing_piles_up(work: Callable[[int], object]) -> None:
    assert growth(work) < 100_000


def test_sizes_of_instances_are_dropped_with_them() -> None:
    before = len(_binding._instance_bindings)
    models = [Model() for _ in range(1000)]
    for size, model in enumerate(models):
        model.fit(np.empty(size))
    assert len(_binding._instance_bindings) == before + 1000
    del models, model
    gc.collect()
    assert len(_binding._instance_bindings) == before


def test_arrays_are_freed() -> None:
    a = Triple(vector)
    reference = weakref.ref(a)
    add(a, a)
    del a
    gc.collect()
    assert reference() is None


def test_many_items() -> None:
    items = list(range(1_000_000))
    assert len(S[int, int](items)) == len(items)
    with pytest.raises(ItemError, match="index 1000000"):
        S[int, int]([*items, "a"])


def test_many_dimensions() -> None:
    shape = (1,) * 64
    alias = A[tuple[(Literal[1],) * 64]]
    assert alias(np.empty(shape)).ndim == 64
    with pytest.raises(DimensionError, match="Dimension 63|Shape mismatch"):
        alias(np.empty((*shape[:-1], 2)))


def test_deeply_nested_containers() -> None:
    depth = 50
    item_type = reduce(
        lambda tp, _: S[Literal[1], tp], range(depth), S[Literal[1], int]
    )
    value = reduce(lambda xs, _: S([xs]), range(depth), S([1]))
    assert item_type(value) == value
    wrong = reduce(lambda xs, _: S([xs]), range(depth), S([1, 2]))
    with pytest.raises(LengthError):
        item_type(wrong)


def test_deeply_nested_items() -> None:
    depth = 50
    item_type = reduce(lambda tp, _: list[tp], range(depth), int)
    S[int, item_type]([reduce(lambda xs, _: [xs], range(depth), 1)])
    with pytest.raises(ItemError):
        S[int, item_type]([reduce(lambda xs, _: [xs], range(depth), "a")])


def test_long_expressions() -> None:
    size: Any = reduce(lambda dim, _: Add[dim, Literal[1]], range(50), N)

    @enforce_types
    def f(a: TypedNDArray[tuple[N]], b: Any) -> None: ...

    f.__wrapped__.__annotations__["b"] = A[tuple[size]]
    f(vector, np.empty(53))
    with pytest.raises(DimensionError, match="expected 53, got 52"):
        f(vector, np.empty(52))


def test_long_chain_of_classes() -> None:
    cls: Any = Model
    for _ in range(50):
        cls = type("Model", (cls,), {})
    fixed: Any = new_class("Fixed", (SizedList[Literal[2], int],))
    for _ in range(50):
        fixed = type("Fixed", (fixed,), {})
    assert fixed([1, 2]) == [1, 2]
    with pytest.raises(LengthError):
        fixed([1])
    cls().fit(vector)


def test_items_that_contain_themselves() -> None:
    type Nested = list[Nested] | int
    xs: list[Any] = [1]
    xs.append([2, [3]])
    S[int, Nested]([xs])
    with pytest.raises(ItemError):
        S[int, Nested]([[1, [2, ["a"]]]])


def test_checks_do_not_read_the_data_of_an_array() -> None:
    """So they take the same time for any size. This one has no memory for its numbers."""
    huge = np.broadcast_to(np.float64(0), (10**15,))
    other = np.broadcast_to(np.float64(0), (10**15 + 1,))

    @enforce_types
    def func(a: TypedNDArray[tuple[N]], b: list[TypedNDArray[tuple[N]]]) -> None: ...

    call: Any = func
    call(huge, [huge, huge])
    with pytest.raises(DimensionError):
        call(huge, [huge, other])
    Batch(huge, huge)

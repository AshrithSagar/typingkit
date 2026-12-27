"""
Stress tests of threads and async tasks
=======
Many at the same time, each of which has to see only its own sizes and options.
"""
# tests/stress/test_concurrency.py

import asyncio
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import LengthError, RuntimeGeneric, RuntimeOptions, SizedList
from typingkit.numpy import DimensionError, TypedNDArray, enforce_shapes

N = TypeVar("N", bound=int, default=int)
THREADS = 16
A: Any = TypedNDArray


@pytest.fixture(autouse=True)
def switch_often() -> Iterator[None]:
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


def in_threads(work: Callable[[int], Any]) -> list[Any]:
    """Run ``work`` in many threads, which all start at the same moment."""
    barrier = Barrier(THREADS)

    def start(index: int) -> Any:
        barrier.wait()
        return work(index)

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(start, range(THREADS)))


def test_first_bare_call_of_a_class() -> None:
    for _ in range(50):

        class Pair(SizedList[Literal[2], int]): ...

        class Point(RuntimeGeneric[N]):
            def __init__(self, xs: Any) -> None:
                self.xs = SizedList[N, int](xs)

        class Point2(Point[Literal[2]]): ...

        def work(index: int, pair: Any = Pair, point: Any = Point2) -> list[bool]:
            refused = []
            for make in (pair, point):
                try:
                    make([1] * (2 + index % 2))
                    refused.append(False)
                except LengthError:
                    refused.append(True)
            return refused

        assert in_threads(work) == [[bool(i % 2)] * 2 for i in range(THREADS)]


def test_first_use_of_an_alias_and_a_function() -> None:
    for size in range(1, 51):
        alias = A[tuple[Literal[size]]]

        @enforce_shapes
        def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

        def work(index: int, size: int = size, alias: Any = alias, f: Any = f) -> bool:
            wrong = size + index % 2
            results = []
            for call in (
                lambda: alias(np.empty(wrong)),
                lambda: f(np.empty(size), np.empty(wrong)),
            ):
                try:
                    call()
                    results.append(True)
                except DimensionError:
                    results.append(False)
            assert results[0] == results[1]
            return results[0]

        assert in_threads(work) == [i % 2 == 0 for i in range(THREADS)]


@enforce_shapes
def recurse(a: TypedNDArray[tuple[N]], depth: int) -> TypedNDArray[tuple[N]]:
    A[tuple[N]](np.empty(len(a)))
    if depth:
        recurse(A(np.empty(len(a) + 1)), depth - 1)
    A[tuple[N]](np.empty(len(a)))
    return a


@enforce_shapes
def wrong_result(size: int) -> TypedNDArray[tuple[Literal[99]]]:
    return A(np.empty(size))


def test_sizes_in_threads() -> None:
    def work(index: int) -> None:
        for _ in range(100):
            recurse(A(np.empty(index)), 5)
            with pytest.raises(DimensionError):
                wrong_result(index)

    in_threads(work)


def test_options_in_threads() -> None:
    def work(index: int) -> None:
        for _ in range(200):
            if index % 2:
                with RuntimeOptions.scoped(validate=False):
                    A[tuple[Literal[3]]](np.empty(4))
            else:
                with pytest.raises(DimensionError):
                    A[tuple[Literal[3]]](np.empty(4))

    in_threads(work)


def test_async_tasks() -> None:
    @enforce_shapes
    async def f(a: TypedNDArray[tuple[N]], depth: int) -> TypedNDArray[tuple[N]]:
        await asyncio.sleep(0)
        A[tuple[N]](np.empty(len(a)))
        if depth:
            async with asyncio.TaskGroup() as group:
                for more in (1, 2):
                    group.create_task(f(A(np.empty(len(a) + more)), depth - 1))
        with pytest.raises(DimensionError):
            A[tuple[N]](np.empty(len(a) + 1))
        return a

    async def loose() -> None:
        with RuntimeOptions.scoped(validate=False):
            for _ in range(20):
                await asyncio.sleep(0)
                A[tuple[Literal[3]]](np.empty(4))

    async def main() -> None:
        async with asyncio.TaskGroup() as group:
            for size in range(20):
                group.create_task(f(A(np.empty(size)), 4))
                group.create_task(loose())

    asyncio.run(main())


def test_an_instance_shared_by_threads_keeps_one_size() -> None:
    class Model(RuntimeGeneric[N]):
        @enforce_shapes
        def fit(self, a: TypedNDArray[tuple[N]]) -> int:
            return len(a)

    for _ in range(50):
        model: Any = Model()

        def work(index: int, model: Any = model) -> int | None:
            try:
                return int(model.fit(np.empty(index)))
            except DimensionError:
                return None

        accepted = {size for size in in_threads(work) if size is not None}
        assert len(accepted) == 1

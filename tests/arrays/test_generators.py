"""
Generators
=======
What ``enforce_types`` checks while a generator runs, after its call.
"""
# tests/arrays/test_generators.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated, no-untyped-def"

import asyncio
import gc
import inspect
import weakref
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Generator,
    Iterator,
)
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AnnotationError,
    RuntimeGeneric,
    RuntimeOptions,
    check_type,
    current_sizes,
    enforce_types,
)
from typingkit.numpy import DimensionError, TypedNDArray

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
A: Any = TypedNDArray
check: Any = check_type


def ones(*shape: int) -> Any:
    return np.ones(shape)


@enforce_types
def batches(x: A[tuple[M, N]], size: int) -> Iterator[A[tuple[int, N]]]:
    for start in range(0, len(x), size):
        assert current_sizes() == {M: len(x), N: x.shape[1]}
        A[tuple[N]](x[start])
        yield x[start : start + size]


def test_body_knows_the_sizes() -> None:
    assert [len(x) for x in batches(ones(5, 3), 2)] == [2, 2, 1]
    assert current_sizes() == {}
    # Each has its own sizes, also if they take turns
    for first, second in zip(batches(ones(4, 3), 1), batches(ones(4, 5), 1)):
        assert first.shape == (1, 3) and second.shape == (1, 5)
        assert current_sizes() == {}


def test_arguments_are_checked_at_once() -> None:
    with pytest.raises(AnnotationError, match="size"):
        batches(ones(5, 3), "2")  # type: ignore[arg-type]  # pyright: ignore


def test_yielded_items() -> None:
    @enforce_types
    def items(x: A[tuple[N]], *arrays: Any) -> Iterator[A[tuple[N, K]]]:
        yield from arrays

    for count in 1, 40:  # Before and after code is written for it
        good = [ones(3, 4)] * count
        assert len(list(items(ones(3), *good))) == count
        for bad, error in (
            (ones(2, 4), DimensionError),
            (ones(3, 5), DimensionError),  # K is that of the first one
            ("a", AnnotationError),
        ):
            run = items(ones(3), *good, bad, ones(3, 4))
            for _ in good:
                next(run)
            with pytest.raises(error, match="yielded item|in items"):
                next(run)
            assert list(run) == []  # It is over


def test_what_is_sent_and_returned() -> None:
    @enforce_types
    def total(x: A[tuple[N]]) -> Generator[int, A[tuple[N]], str]:
        count, result = 0, x
        while count < 3:
            sent = yield count
            result, count = result + sent, count + 1
        return "done" if result[0] == 4 else result

    run = total(ones(3))
    assert next(run) == 0
    assert [run.send(ones(3)), run.send(ones(3))] == [1, 2]
    with pytest.raises(StopIteration) as stop:
        run.send(ones(3))
    assert stop.value.value == "done"

    run = total(ones(3))
    next(run)
    with pytest.raises(DimensionError, match="sent value"):
        run.send(ones(4))

    run = total(ones(3) * 2)
    next(run), run.send(ones(3)), run.send(ones(3))
    with pytest.raises(AnnotationError, match="return value"):
        run.send(ones(3))


def test_behaves_like_the_generator() -> None:
    log: list[str] = []

    @enforce_types
    def f(n: int) -> Generator[int, None, None]:
        try:
            for i in range(n):
                try:
                    yield i
                except KeyError:
                    log.append("caught")
                    yield -1
        finally:
            log.append("closed")

    run = f(3)
    assert inspect.isgenerator(run)
    run.close()  # Hasn't started
    assert log == []
    run = f(3)
    assert next(run) == 0
    assert run.throw(KeyError()) == -1
    assert next(run) == 1
    with pytest.raises(ValueError, match="mine"):
        run.throw(ValueError("mine"))
    assert log == ["caught", "closed"]
    run = f(3)
    next(run)
    del run
    gc.collect()
    assert log == ["caught", "closed", "closed"]


def test_closes_if_an_item_is_refused() -> None:
    log: list[str] = []

    @enforce_types
    def f() -> Iterator[int]:
        try:
            yield "a"  # type: ignore[misc]  # pyright: ignore
        finally:
            log.append("closed")

    with pytest.raises(AnnotationError, match="yielded item"):
        next(f())
    assert log == ["closed"]


def test_context_manager() -> None:
    @contextmanager
    @enforce_types
    def opened(x: A[tuple[N]], y: Any) -> Iterator[A[tuple[N]]]:
        try:
            yield y
        except KeyError:
            pass

    with opened(ones(3), ones(3)) as value:
        assert value.shape == (3,)
        raise KeyError  # Which it catches
    with pytest.raises(DimensionError):
        with opened(ones(3), ones(4)):
            pass


def test_check_type_inside() -> None:
    @enforce_types
    def f(x: A[tuple[N]], *others: Any) -> Iterator[A[tuple[K]]]:
        for y, z in others:
            check(y, A[tuple[N, K]])
            yield z

    assert len(list(f(ones(3), (ones(3, 4), ones(4)), (ones(3, 4), ones(4))))) == 2
    for wrong in (ones(2, 4), ones(4)), (ones(3, 5), ones(5)), (ones(3, 4), ones(5)):
        with pytest.raises(DimensionError):
            list(f(ones(3), (ones(3, 4), ones(4)), wrong))


def test_sizes_around_it_do_not_apply() -> None:
    @enforce_types
    def consume(x: A[tuple[N]], items: Any) -> None:
        for item in items:
            A[tuple[N]](x)
            assert current_sizes() == {N: 3}
            assert item.shape == (5,)

    @enforce_types
    def items(x: A[tuple[N]]) -> Iterator[A[tuple[N]]]:
        yield A[tuple[N]](x)
        yield x

    consume(ones(3), items(ones(5)))


class Loader(RuntimeGeneric[N]):
    @enforce_types
    def rows(self, x: Any) -> Iterator[A[tuple[N]]]:
        yield from x


def test_methods() -> None:
    loader: Any = Loader()
    assert len(list(loader.rows([ones(3)] * 30))) == 30
    with pytest.raises(DimensionError):
        list(loader.rows([ones(4)]))
    given: Any = Loader[Literal[3]]
    with pytest.raises(DimensionError):
        list(given().rows([ones(4)]))


def test_without_a_checker() -> None:
    @enforce_types(checker=None)
    def f(x: A[tuple[N]], *items: Any) -> Iterator[A[tuple[N]] | int]:
        yield from items

    assert list(f(ones(3), 1, "a")) == [1, "a"]
    with pytest.raises(DimensionError):
        list(f(ones(3), *[ones(3)] * 20, ones(4)))


def test_annotations_that_say_less() -> None:
    @enforce_types
    def bare(x: A[tuple[N]]) -> Iterator:  # type: ignore[type-arg]  # pyright: ignore
        yield current_sizes()

    @enforce_types
    def without(x: A[tuple[N]]):  # type: ignore[no-untyped-def]  # pyright: ignore
        yield current_sizes()

    @enforce_types
    def quoted(x: A[tuple[N]]) -> "Iterator[A[tuple[N]]]":
        yield ones(4)

    type Rows[Size: int] = Iterator[TypedNDArray[tuple[Size]]]

    @enforce_types
    def alias(x: A[tuple[N]]) -> Rows[N]:
        yield ones(4)

    @enforce_types
    def wrong(x: int) -> int:  # type: ignore[misc]  # pyright: ignore
        yield 1

    for function in bare, without:
        assert list(function(ones(3))) == [{N: 3}]
    for refused in quoted, alias:
        with pytest.raises(DimensionError):
            list(refused(ones(3)))
    with pytest.raises(AnnotationError, match="return value"):
        wrong(1)


def test_turned_off() -> None:
    with RuntimeOptions.scoped(validate=False):
        run = Loader().rows([ones(3), "a"])
    assert len(list(run)) == 2
    run = Loader().rows([ones(3), "a", "b"])
    next(run)
    with RuntimeOptions.scoped(validate=False):
        next(run)
    with pytest.raises(AnnotationError):
        next(run)


def test_keeps_no_values_alive() -> None:
    class Array(np.ndarray[Any, Any]):
        pass

    refs: list[Callable[[], Any]] = []

    @enforce_types
    def f() -> Iterator[A[tuple[N]]]:
        for _ in range(3):
            x = ones(3).view(Array)
            refs.append(weakref.ref(x))
            yield x
            del x

    run = f()
    for _ in range(3):
        next(run)
    gc.collect()
    assert [ref() is None for ref in refs] == [True, True, False]


def test_async_generators() -> None:
    log: list[str] = []

    @enforce_types
    async def f(x: A[tuple[N]], *items: Any) -> AsyncIterator[A[tuple[N]]]:
        try:
            for item in items:
                await asyncio.sleep(0)
                assert current_sizes() == {N: 3}
                yield item
        finally:
            await asyncio.sleep(0)
            log.append("closed")

    @enforce_types
    async def echo() -> AsyncGenerator[int, Any]:
        value = 0
        while True:
            try:
                value = yield value
            except KeyError:
                value = -1

    async def run() -> None:
        assert len([x async for x in f(ones(3), *[ones(3)] * 20)]) == 20
        assert current_sizes() == {}
        with pytest.raises(DimensionError, match="yielded item"):
            async for _ in f(ones(3), ones(3), ones(4)):
                assert log == ["closed"]
        assert log == ["closed", "closed"]
        with pytest.raises(AnnotationError):
            f("a")
        assert inspect.isasyncgen(echo())
        both: Any = echo()
        assert await anext(both) == 0
        assert await both.asend(5) == 5
        assert await both.athrow(KeyError()) == -1
        with pytest.raises(AnnotationError, match="yielded item"):
            await both.asend("a")
        early = f(ones(3), ones(3), ones(3))
        await anext(early)
        await early.aclose()  # type: ignore[attr-defined]  # pyright: ignore
        assert log == ["closed"] * 3

    asyncio.run(run())

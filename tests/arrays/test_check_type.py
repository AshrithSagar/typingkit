"""
Checks inside functions
=======
"""
# tests/arrays/test_check_type.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated, no-untyped-def"

import asyncio
import gc
import threading
import weakref
from collections.abc import Callable, Iterator
from typing import Any, Literal, TypeVarTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

import typingkit.core as core
from typingkit.core import (
    AnnotationError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
    _quick,
    check_type,
    current_sizes,
    enforce_types,
    fits_type,
)
from typingkit.core import check_type as renamed
from typingkit.numpy import DimensionError, RankError, TypedNDArray
from typingkit.numpy.dims import Add, Broadcast

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
K = TypeVar("K", bound=int)
T = TypeVar("T")
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray
check: Any = check_type  # Also takes what isn't a type to a type checker
fits: Any = fits_type

# Calls before and after code is written for a function
TIMES = _quick.CALLS_BEFORE + 3


def ones(*shape: int) -> Any:
    return np.ones(shape)


def test_returns_the_value() -> None:
    x = ones(2, 3)
    assert check(x, A[tuple[M, N]]) is x
    assert check([1], list[int]) == [1]
    assert check(None, int | None) is None


@pytest.mark.parametrize(
    "value, tp, error",
    [
        (ones(2, 3), A[tuple[N, N]], DimensionError),
        (ones(2, 3), A[tuple[N]], RankError),
        (ones(2), A[tuple[Literal[3]]], DimensionError),
        ("a", A[tuple[N]], AnnotationError),
        (None, A[tuple[N]], AnnotationError),
        (["a"], list[int], AnnotationError),
        ("a", int, AnnotationError),
        ((ones(2), ones(3)), tuple[A[tuple[N]], A[tuple[N]]], DimensionError),
        ([ones(2), "a"], list[A[tuple[N]]], AnnotationError),
    ],
)
def test_refuses(value: Any, tp: Any, error: type[Exception]) -> None:
    for _ in range(3):
        with pytest.raises(error):
            check(value, tp)
        assert not fits(value, tp)


def test_sizes_of_the_arguments() -> None:
    @enforce_types
    def f(x: A[tuple[M, N]], y: Any) -> Any:
        assert fits(y, A[tuple[N]]) == (y.shape == (x.shape[1],))
        return check(y, A[tuple[N]])

    for _ in range(TIMES):
        f(ones(2, 3), ones(3))
        with pytest.raises(DimensionError, match=r"f\(.*checked value.*3.*got 4"):
            f(ones(2, 3), ones(4))


def test_new_sizes_are_kept() -> None:
    @enforce_types
    def f(x: A[tuple[N]], y: Any, z: Any, result: Any) -> A[tuple[K]]:
        check(y, A[tuple[N, K]])
        assert current_sizes() == {N: 3, K: 4}
        check(z, A[tuple[K]])
        A[tuple[K]](z)
        with pytest.raises(DimensionError):
            A[tuple[K]](ones(9))
        return result

    for _ in range(TIMES):
        f(ones(3), ones(3, 4), ones(4), ones(4))
        with pytest.raises(DimensionError, match="checked value.*expected 4"):
            f(ones(3), ones(3, 4), ones(5), ones(4))
        with pytest.raises(DimensionError, match="return value.*expected 4"):
            f(ones(3), ones(3, 4), ones(4), ones(5))
    assert current_sizes() == {}


def test_without_sizes_in_the_signature() -> None:
    @enforce_types
    def f(x: int, *arrays: Any) -> int:
        for array in arrays:
            check(array, A[tuple[N]])
        return x

    @enforce_types
    def unannotated(a, b):  # type: ignore[no-untyped-def]  # pyright: ignore
        check(a, A[tuple[N]])
        check(b, A[tuple[N]])

    for size in range(1, TIMES):
        f(1, ones(size), ones(size))
        unannotated(ones(size), ones(size))
        with pytest.raises(DimensionError):
            f(1, ones(size), ones(size + 1))
        with pytest.raises(DimensionError):
            unannotated(ones(size), ones(size + 1))


def test_nothing_is_kept_if_it_does_not_fit() -> None:
    @enforce_types
    def f(x: int) -> A[tuple[K]]:
        assert not fits((ones(2), "a"), tuple[A[tuple[K]], int])
        assert not fits(ones(2, 3), A[tuple[K, K]])
        with pytest.raises(DimensionError):
            check(ones(2, 3), A[tuple[K, K]])
        assert current_sizes() == {}
        assert fits(ones(5), A[tuple[K]])
        assert current_sizes() == {K: 5}
        return ones(x)

    for _ in range(TIMES):
        f(5)
        with pytest.raises(DimensionError):
            f(2)


def test_parameter_without_a_size() -> None:
    @enforce_types
    def f(x: A[tuple[N]] | None, y: Any) -> A[tuple[N]]:
        check(y, A[tuple[N]])
        return ones(3)

    for _ in range(TIMES):
        f(None, ones(3))
        f(ones(3), ones(3))
        for x, y in ((None, 4), (3, 4), (4, 4)):
            with pytest.raises(DimensionError):
                f(None if x is None else ones(x), ones(y))


def test_numbers() -> None:
    P: Any = TypeVar("P")  # Only a size because the signature says so

    @enforce_types
    def f(x: A[tuple[P]], n: Any, m: Any) -> Any:
        check(n, P)
        check(m, M)
        return current_sizes()

    for _ in range(TIMES):
        assert f(ones(3), 3, 5) == {P: 3, M: 5}
        with pytest.raises(core.SizeError):
            f(ones(3), 4, 5)
    assert check("a", P) == "a"


def test_numbers_in_the_signature() -> None:
    @enforce_types
    def f(n: N, y: Any) -> None:
        check(y, A[tuple[N]])

    call: Any = f
    for _ in range(TIMES):
        call(3, ones(3))
        with pytest.raises(DimensionError):
            call(3, ones(4))


def test_any_number_of_dimensions_and_computed() -> None:
    @enforce_types
    def f(x: A[tuple[*Batch, N]], y: Any, z: Any) -> Any:
        check(y, A[tuple[*Broadcast[*Batch]]])
        check(z, A[tuple[*Batch, Add[N, Literal[1]]]])

    for _ in range(TIMES):
        f(ones(8, 5, 3), ones(5), ones(8, 5, 4))
        with pytest.raises(Exception, match="checked value"):
            f(ones(8, 5, 3), ones(4), ones(8, 5, 4))
        with pytest.raises(Exception, match="checked value"):
            f(ones(8, 5, 3), ones(5), ones(8, 5, 3))


class Model(RuntimeGeneric[N]):
    @enforce_types
    def load(self, weights: Any) -> None:
        check(weights, A[tuple[N]])

    @enforce_types
    def predict(self, x: A[tuple[M, N]]) -> A[tuple[M]]:
        return ones(x.shape[0])

    @enforce_types
    def number(self, n: Any, x: Any) -> None:
        check(n, N)
        check(x, A[tuple[N]])


class Child(Model[K], RuntimeGeneric[K]):
    @enforce_types
    def reload(self, weights: Any) -> None:
        check(weights, A[tuple[K]])


@pytest.mark.parametrize("cls", [Model, Child])
def test_sizes_of_the_instance(cls: Any) -> None:
    for _ in range(TIMES):
        model = cls()
        with pytest.raises(RankError):
            model.load(ones(2, 3))
        model.load(ones(3))
        model.load(ones(3))
        model.predict(ones(2, 3))
        for call in (lambda: model.predict(ones(2, 4)), lambda: model.load(ones(4))):
            with pytest.raises(DimensionError):
                call()
    child: Any = Child()
    child.reload(ones(3))
    with pytest.raises(DimensionError):
        child.load(ones(4))


def test_instance_with_type_arguments() -> None:
    given: Any = Model[Literal[3]]
    for _ in range(TIMES):
        model = given()
        model.load(ones(3))
        with pytest.raises(DimensionError):
            model.load(ones(4))


def test_number_for_the_instance() -> None:
    for _ in range(TIMES):
        model: Any = Model()
        model.number(3, ones(3))
        with pytest.raises(core.SizeError):
            model.number(4, ones(4))
        other: Any = Model()
        with pytest.raises(DimensionError):
            other.number(3, ones(4))


def test_number_before_the_result() -> None:
    class Owner(RuntimeGeneric[*Batch, N]):
        @enforce_types
        def f(self, n: Any, result: Any) -> A[tuple[*Batch, N]]:
            check(n, N)
            return result

    for _ in range(TIMES):
        Owner().f(3, ones(2, 3))
        with pytest.raises(DimensionError):
            Owner().f(3, ones(2, 4))


def helper(x: Any) -> Any:
    return check(x, A[tuple[N]])


def test_sizes_belong_to_the_function_they_are_written_in() -> None:
    @enforce_types
    def f(x: A[tuple[N]], y: Any) -> Any:
        check(x, A[tuple[N]])
        helper(y)
        assert current_sizes() == {N: 3}

        def inside() -> None:
            check(y, A[tuple[N]])

        with pytest.raises(DimensionError):
            inside()
        assert not any(fits(a, A[tuple[N]]) for a in [y])
        calls(inside)

    @enforce_types
    def calls(function: Callable[[], None]) -> None:
        check(ones(7), A[tuple[N]])  # Its own N
        with pytest.raises(DimensionError):
            function()

    for _ in range(TIMES):
        f(ones(3), ones(4))


def test_recursion() -> None:
    @enforce_types
    def f(size: int) -> None:
        check(ones(size), A[tuple[N]])
        if size:
            f(size - 1)
        check(ones(size), A[tuple[N]])

    for _ in range(TIMES):
        f(3)


def test_found_by_other_names() -> None:
    @enforce_types
    def by_name(x: A[tuple[N]], y: Any) -> None:
        renamed(y, A[tuple[N]])

    @enforce_types
    def by_module(x: A[tuple[N]], y: Any) -> None:
        core.check_type(y, A[tuple[N]])

    @enforce_types
    def by_import(x: A[tuple[N]], y: Any) -> None:
        from typingkit.core import check_type as imported

        imported(y, A[tuple[N]])

    around = check_type
    not_set: Any

    @enforce_types
    def by_closure(x: A[tuple[N]], y: Any) -> None:
        if y is None:
            print(not_set)
        around(y, A[tuple[N]])

    for function in (by_name, by_module, by_import, by_closure):
        for _ in range(TIMES):
            function(ones(3), ones(3))
            with pytest.raises(DimensionError):
                function(ones(3), ones(4))
    not_set = None


def test_async_functions() -> None:
    @enforce_types
    async def f(x: A[tuple[N]], y: Any) -> A[tuple[K]]:
        await asyncio.sleep(0)
        check(y, A[tuple[N, K]])
        await asyncio.sleep(0)
        return ones(5)

    async def run() -> None:
        await asyncio.gather(*(f(ones(n), ones(n, 5)) for n in range(1, 9)))
        with pytest.raises(DimensionError):
            await f(ones(3), ones(3, 4))
        with pytest.raises(DimensionError):
            await f(ones(3), ones(2, 5))

    asyncio.run(run())


def test_generators_compare_within_a_value_only() -> None:
    @enforce_types
    def items(x: A[tuple[N]]) -> Iterator[int]:
        check(ones(9), A[tuple[N]])  # The call is over by now
        yield 1

    @enforce_types
    def f(x: A[tuple[N]]) -> None:
        check(x, A[tuple[N]])
        list(items(ones(2)))

    f(ones(3))


def test_threads() -> None:
    errors: list[Exception] = []

    @enforce_types
    def f(x: A[tuple[N]], y: Any) -> A[tuple[K]]:
        check(y, A[tuple[N, K]])
        return ones(y.shape[1])

    def run(n: int) -> None:
        try:
            for _ in range(200):
                f(ones(n), ones(n, n + 1))
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=run, args=(n,)) for n in range(1, 6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


def test_turned_off() -> None:
    with RuntimeOptions.scoped(validate=False):
        assert check("a", int) == "a"
        assert check(ones(2, 3), A[tuple[N, N]]).shape == (2, 3)
        # Code may depend on these
        assert not fits("a", int)
        assert not fits(ones(2, 3), A[tuple[N, N]])
        assert fits(ones(2, 2), A[tuple[N, N]])


def test_function_without_a_checker() -> None:
    @enforce_types(checker=None)
    def f(x: int) -> bool:
        return fits(x, int)

    call: Any = f
    for _ in range(TIMES):
        assert call(1)
        assert not call("a")


def test_checker_of_the_function() -> None:
    seen = list[Any]()

    def refuse_strings(value: Any, tp: Any) -> None:
        seen.append(tp)
        if isinstance(value, str):
            raise TypeError("no strings")

    @enforce_types(checker=refuse_strings)
    def f(x: Any) -> bool:
        return fits(x, int)

    assert f(1) and not f("a")
    assert int in seen


def test_names_that_do_not_exist() -> None:
    type Missing = list[Nowhere]  # type: ignore[name-defined]  # noqa: F821  # pyright: ignore
    for function in (check, fits):
        with pytest.raises(NameError):
            function([1], Missing)


def test_containers() -> None:
    @enforce_types
    def f(x: SizedList[N, int], y: Any) -> None:
        check(y, SizedList[N, str])

    for _ in range(TIMES):
        f(SizedList([1, 2]), SizedList(["a", "b"]))
        with pytest.raises(core.SizeError):
            f(SizedList([1, 2]), SizedList(["a"]))
        with pytest.raises((core.ItemError, AnnotationError)):
            f(SizedList([1, 2]), ["a", 1])


def test_is_quick(monkeypatch: pytest.MonkeyPatch) -> None:
    vector = A[tuple[N]]

    @enforce_types
    def f(x: A[tuple[N]], y: Any) -> Any:
        return check(y, vector), check(3, int), fits(y, A[tuple[N]] | A[tuple[M, N]])

    for _ in range(TIMES):
        f(ones(3), ones(3))
        check(ones(3), vector)
    monkeypatch.setattr("typingkit.core._check_type.Call", None)  # Not needed anymore
    f(ones(3), ones(3))
    check(ones(4), vector)


def test_types_made_each_time() -> None:
    for size in range(600):
        assert fits(ones(size), A[tuple[Literal[size]]])
        assert not fits(ones(size), A[tuple[Literal[size + 1]]])


def test_keeps_no_values_alive() -> None:
    class Array(np.ndarray[Any, Any]):
        pass

    x = ones(3).view(Array)
    ref = weakref.ref(x)
    with pytest.raises(DimensionError):
        check(x, A[tuple[Literal[4]]])
    assert not fits(x, A[tuple[Literal[4]]])
    del x
    gc.collect()
    assert ref() is None

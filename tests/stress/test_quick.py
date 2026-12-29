"""
Quick check tests
=======
The code that is written for a function has to do the same as the checks it replaces. So
call random functions both ways, with arguments that are mostly right.
"""
# tests/stress/test_quick.py

# pyright: reportPrivateUsage = false
# mypy: disable-error-code="misc, valid-type"

from collections.abc import Callable
from dataclasses import make_dataclass
from random import Random
from typing import Any, Generic, Literal, TypeVarTuple, Unpack

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    SizedList,
    TypedDataclass,
    _instances,
    _quick,
)
from typingkit.core._sizes import class_sizes, method_sizes
from typingkit.numpy import DimensionError, NDArrayOptions, TypedNDArray, enforce_types
from typingkit.numpy.dims import Add, Broadcast

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray
F64, FLOATS = np.dtype[np.float64], np.dtype[np.floating]

type Make = Callable[[Random, dict[Any, Any]], Any]


class Special(TypedNDArray[Any]): ...


def array(*dims: Any) -> Make:
    """Make an array with those dimensions, or their sizes."""

    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        shape: list[int] = []
        for dim in dims:
            size = sizes.get(dim, dim)
            shape.extend(size if isinstance(size, tuple) else (size,))
        if rng.random() < 0.1:  # Wrong, unless that can be anything
            shape = [rng.randint(0, 3) for _ in range(rng.randint(0, 4))]
        dtype = rng.choice([np.float64] * 8 + [np.float32, np.int64])
        made = np.ones(shape, dtype)
        kind = rng.random()
        if kind < 0.6:
            return A(made)
        return made.view(Special) if kind < 0.65 else made

    return make


def number(dim: Any) -> Make:
    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        kind = rng.choice([int] * 9 + [np.int64])
        return kind(sizes[dim] + (rng.random() < 0.1))

    return make


def one_of(*values: Any) -> Make:
    return lambda rng, _: rng.choice(values)


KINDS: list[tuple[Any, Make]] = [
    (A[tuple[N]], array(N)),
    (A[tuple[M, N], F64], array(M, N)),
    (A[tuple[N, N], FLOATS], array(N, N)),
    (A[tuple[*Batch, N]], array(Batch, N)),
    (A[tuple[M, *Batch, N]], array(M, Batch, N)),
    (A[tuple[*Batch], F64], array(Batch)),
    (A[tuple[Unpack[tuple[int, ...]], N]], array(1, 2, N)),
    (A[tuple[Unpack[tuple[N, ...]]]], array(N, N)),
    (A[tuple[*Broadcast[*Batch], N]], array(Batch, N)),
    (A[tuple[*Broadcast[*Batch, N], M | Literal[1]], F64], array(Batch, N, M)),
    (A[tuple[N | Literal[1]]], array(N)),
    (A[tuple[*Broadcast[*Batch], N]], array(1, N)),
    (A[tuple[*Broadcast[*Batch]]], array()),
    (A[tuple[M | Literal[1], N]], array(1, N)),
    (A[tuple[Literal[2], N]], array(2, N)),
    (A[tuple[Literal[1, 2], int]], array(2, 5)),
    (A[tuple[Add[N, Literal[1]]]], array(2)),
    (A[tuple[()]], array()),
    (A, array(1, 2)),
    (np.ndarray[tuple[N], F64], array(N)),
    (A[tuple[N]] | None, array(N)),
    (A[tuple[N]] | A[tuple[M, N]], array(M, N)),
    (list[A[tuple[N]]], lambda rng, sizes: [array(N)(rng, sizes) for _ in "ab"]),
    (SizedList[N, int], lambda _, sizes: [1] * sizes[N]),
    (N, number(N)),
    (N | None, number(N)),
    (int, one_of(1, 2, 3, True, np.int64(1))),
    (float, one_of(1.0, 1.0, 2, np.float64(1))),
    (str | None, one_of("a", "b")),
    (list[int], one_of([1], [1, 2], [], ["a"])),
    (Any, one_of(1, None)),
]
OTHERS: list[Any] = [None, "a", 1, 2, 1.5, [1], np.float64(1), np.ones(2), np.ones(())]


def value_for(make: Make, rng: Random, sizes: dict[Any, Any]) -> Any:
    return rng.choice(OTHERS) if rng.random() < 0.05 else make(rng, sizes)


def random_sizes(rng: Random) -> dict[Any, Any]:
    batch = tuple(rng.randint(1, 3) for _ in range(rng.randint(0, 2)))
    return {M: rng.randint(1, 3), N: rng.randint(1, 3), Batch: batch}


def outcome(calls_before: int, call: Callable[[], Any]) -> Any:
    """What ``call`` does, if code is written after that many calls."""
    before = _quick.CALLS_BEFORE
    _quick.CALLS_BEFORE = calls_before
    try:
        return "result", call()
    except Exception as error:
        return type(error), str(error), getattr(error, "__notes__", None)
    finally:
        _quick.CALLS_BEFORE = before


def random_function(rng: Random, is_method: bool) -> tuple[str, Any, Any, Make]:
    """The source of a function with a random signature, and what it is about."""
    names = "abcd"[: rng.randint(1, 4)]
    kinds = {name: rng.choice(KINDS) for name in names}
    parts = ["self"] if is_method else []
    has_default = False
    keywords_from = rng.randint(1, 8)
    for index, name in enumerate(names):
        if index == keywords_from:
            parts.append("*")
        part = f"{name}: kinds[{name!r}][0]"
        if rng.random() < 0.3 or (has_default and index < keywords_from):
            has_default = True
            part += f" = {rng.choice(['None', 'None', '2'])}"
        parts.append(part)
        if index == 0 and rng.random() < 0.1:
            parts.append("/")
    result, make_result = rng.choice(KINDS)
    returns = " -> result" if rng.random() < 0.7 else ""
    source = f"def f({', '.join(parts)}){returns}: return body()"
    return source, kinds, result, make_result


def seen_sizes() -> dict[Any, Any]:
    method, own = method_sizes.get(), class_sizes.get()
    return {v: method.get(v, own.get(v)) for v in (M, N, Batch)}


@given(st.integers(0, 2**32), st.sampled_from(["function", "plain", "generic"]))
def test_functions(seed: int, kind: str) -> None:
    rng = Random(seed)
    source, kinds, result, make_result = random_function(rng, kind != "function")
    seen: list[Any] = []
    returned: list[Any] = [None]

    def body() -> Any:
        seen.append(seen_sizes())
        return returned[0]

    checker: Any = rng.choice(["builtin", "builtin", None])
    functions: list[Any] = []
    for _ in range(2):
        names: dict[str, Any] = {"kinds": kinds, "result": result, "body": body}
        exec(source, names)
        functions.append(enforce_types(checker=checker)(names["f"]))
    if kind != "function":
        bases = (object,) if kind == "plain" else (Generic[Unpack[Batch], N],)
        for index, function in enumerate(functions):
            function.__wrapped__.__qualname__ = "Owner.f"
            cls: Any = type("Owner", (), {"f": function})
            if kind == "generic":

                class Owner(*bases):
                    f = function

                Owner.__qualname__ = "Owner"
                cls = Owner
            functions[index] = cls().f
    sizes = random_sizes(rng)
    for _ in range(12):
        if rng.random() < 0.3:
            sizes = random_sizes(rng)
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        for name, (_, make) in kinds.items():
            choice = rng.random()
            if choice < 0.6 and not kwargs:
                args.append(value_for(make, rng, sizes))
            elif choice < 0.95:
                kwargs[name] = value_for(make, rng, sizes)
        returned[0] = value_for(make_result, rng, sizes)
        outcomes: list[Any] = []
        for before, function in zip((1, 10**9), functions):
            seen.clear()
            found = outcome(before, lambda: function(*args, **kwargs))
            owner = getattr(function, "__self__", None)
            known = _instances._instance_sizes.get(id(owner))
            kept = None if owner is None or known is None else known.sizes.copy()
            if found[0] == "result":
                assert found[1] is returned[0]
                found = ("result",)
            outcomes.append((found, seen.copy(), kept))
        assert outcomes[0] == outcomes[1], (source, kinds, args, kwargs, returned)


@given(st.integers(0, 2**32))
def test_dataclasses(seed: int) -> None:
    rng = Random(seed)
    kinds = {name: rng.choice(KINDS) for name in "abc"[: rng.randint(1, 3)]}
    fields: Any = [(name, tp) for name, (tp, _) in kinds.items()]
    base: Any = TypedDataclass[M, N]
    options: dict[str, Any] = {
        "slots": rng.random() < 0.3,
        "frozen": rng.random() < 0.3,
    }
    made = [make_dataclass("Data", fields, bases=(base,), **options) for _ in range(2)]
    arguments = rng.choice([None, (int, int), (int, Literal[2])])
    sizes = random_sizes(rng)
    for _ in range(12):
        if rng.random() < 0.3:
            sizes = random_sizes(rng)
        values = [value_for(make, rng, sizes) for _, make in kinds.values()]
        outcomes: list[Any] = []
        for before, cls in zip((1, 10**9), made):
            alias: Any = cls if arguments is None else cast_to_any(cls)[arguments]
            found = outcome(before, lambda: alias(*values))
            outcomes.append(("result",) if found[0] == "result" else found)
        assert outcomes[0] == outcomes[1], (kinds, arguments, values)


def cast_to_any(value: Any) -> Any:
    return value


def test_code_is_used() -> None:
    """Else the tests above compare the same thing."""

    class Model(RuntimeGeneric[N]):
        @enforce_types
        def fit(self, x: A[tuple[*Batch, N]], n: N, *, name: str = "") -> A[tuple[N]]:
            return A(np.ones(3))

    model: Any = Model()
    x = A(np.ones((2, 3)))
    for _ in range(_quick.CALLS_BEFORE):
        model.fit(x, 3, name="a")
    cells = [cell.cell_contents for cell in Model.fit.__closure__ or () if cell]
    written = [c for c in cells if getattr(c, "__name__", "") == "quick"]
    assert len(written) == 1


def test_size_of_only_the_result() -> None:
    class Model(RuntimeGeneric[N]):
        @enforce_types
        def fit(self, x: A[tuple[N]]) -> None: ...

        @enforce_types
        def make(self, size: int) -> A[tuple[N]]:
            return np.ones(size)

    model: Any = Model()
    model.fit(np.ones(3))
    for _ in range(_quick.CALLS_BEFORE + 1):
        model.make(3)
    with pytest.raises(DimensionError, match="class-level"):
        model.make(2)


def test_options_still_count() -> None:
    @enforce_types
    def f(x: A[tuple[N]], y: A[tuple[N]]) -> None: ...

    call: Any = f
    two, three = np.ones(2), np.ones(3)
    for _ in range(_quick.CALLS_BEFORE + 1):
        call(two, two)
    with NDArrayOptions.scoped(validate_shape=False):
        call(two, three)

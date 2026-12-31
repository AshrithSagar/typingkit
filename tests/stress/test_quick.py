"""
Quick check tests
=======
The code that is written for a function has to do the same as the checks it replaces. So
call random functions both ways, with arguments that are mostly right.
"""
# tests/stress/test_quick.py

# pyright: reportPrivateUsage = false
# mypy: disable-error-code="misc, valid-type"

from collections import UserDict, deque
from collections.abc import Callable, Sequence
from dataclasses import MISSING, field, make_dataclass
from random import Random
from typing import Annotated, Any, Generic, Literal, Protocol, TypeVarTuple, Unpack

import numpy as np
import pytest
from annotated_types import Gt, Interval, Lt, MinLen, Predicate
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import TypeVar

from typingkit.core import (
    AtMost,
    RuntimeGeneric,
    SizedDeque,
    SizedDict,
    SizedFrozenDict,
    SizedFrozenSet,
    SizedList,
    SizedSet,
    SizedTuple,
    TypedDataclass,
    _container,
    _instances,
    _quick,
    check_type,
    current_sizes,
)
from typingkit.core._matching import Matcher
from typingkit.core._sizes import class_sizes, method_sizes
from typingkit.numpy import DimensionError, NDArrayOptions, TypedNDArray, enforce_types
from typingkit.numpy.dims import Add, Broadcast, Log2, Mul, Sub
from typingkit.values import All, AllFinite

M = TypeVar("M", bound=int)
D = TypeVar("D", bound=np.generic)
DT = TypeVar("DT", bound=np.dtype)
N = TypeVar("N", bound=int)
Few = TypeVar("Few", bound=Literal[1, 2])
T = TypeVar("T", bound=float)
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray
F64, FLOATS = np.dtype[np.float64], np.dtype[np.floating]

FEW = Predicate(lambda x: len(x) < 3)

type Make = Callable[[Random, dict[Any, Any]], Any]


class Special(TypedNDArray[Any]): ...


class HasShape(Protocol):
    shape: tuple[int, ...]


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


def stretched(*dims: Any) -> Make:
    """Like ``array``, but some sizes are 1 instead, and the first ones may be missing."""

    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        shape: list[int] = []
        for dim in dims:
            size = sizes.get(dim, dim)
            shape.extend(size if isinstance(size, tuple) else (size,))
        if rng.random() < 0.4:
            shape = [1 if rng.random() < 0.4 else size for size in shape]
        if Batch in dims and rng.random() < 0.3:
            shape = shape[rng.randint(0, len(shape)) :]
        return array(*shape)(rng, sizes)

    return make


def several(make: Make, build: Callable[[list[Any]], Any]) -> Make:
    return lambda rng, sizes: build(
        [make(rng, sizes) for _ in range(rng.randint(0, 3))]
    )


def sized(dim: Any, item: Any, cls: Any) -> Make:
    """Make a builtin container with that many items, or one that is ``Sized``."""

    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        length = sizes.get(dim, dim) + (rng.random() < 0.1)
        items = [item] * length
        if items and rng.random() < 0.1:
            items[rng.randrange(length)] = rng.choice(["b", 2, True, None, 1.5])
        builtin = cls._runtime_view_of_
        return cls(items) if rng.random() < 0.3 else builtin(items)

    return make


def pairs(dim: Any, cls: Any) -> Make:
    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        made: dict[Any, Any] = {str(i): i for i in range(sizes[dim])}
        if rng.random() < 0.15:
            made[rng.choice(["z", 1])] = rng.choice([1, "a", True])
        kind = rng.random()
        return cls(made) if kind < 0.3 else UserDict(made) if kind < 0.35 else made

    return make


def number(dim: Any) -> Make:
    def make(rng: Random, sizes: dict[Any, Any]) -> Any:
        kind = rng.choice([int] * 9 + [np.int64])
        return kind(sizes[dim] + (rng.random() < 0.1))

    return make


def computed(shape: Callable[[int, int], tuple[int, ...]]) -> Make:
    """Make an array with a shape that depends on the sizes of M and N."""
    return lambda rng, sizes: array(*shape(sizes[M], sizes[N]))(rng, sizes)


def either(*makes: Make) -> Make:
    return lambda rng, sizes: rng.choice(makes)(rng, sizes)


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
    (A[tuple[*Broadcast[*Batch], N]], stretched(Batch, N)),
    (A[tuple[*Broadcast[*Batch]]], stretched(Batch)),
    (A[tuple[M, *Broadcast[*Batch]]] | None, stretched(M, Batch)),
    (A[tuple[*Broadcast[*Batch, N], M | Literal[1]], F64], stretched(Batch, N, M)),
    (A[tuple[N | Literal[1]]], stretched(N)),
    (A[tuple[N | Literal[1], M]], stretched(N, M)),
    (A[tuple[N | Literal[1], N]], stretched(N, N)),
    (list[A[tuple[*Batch, N]]], several(array(Batch, N), list)),
    (list[A[tuple[N | Literal[1]]]], several(stretched(N), list)),
    (Sequence[A[tuple[N]] | None], several(array(N), tuple)),
    (tuple[A[tuple[N]], ...], several(array(N), tuple)),
    (dict[str, A[tuple[M]]], several(array(M), lambda v: dict(zip("abc", v)))),
    (dict[int, list[A[tuple[M]]]], several(array(M), lambda v: {1: v})),
    (list[SizedList[N, int]], several(sized(N, 1, SizedList), list)),
    (
        tuple[A[tuple[N]], int, N],
        lambda r, s: (array(N)(r, s), r.choice([1, "a"]), s[N]),
    ),
    (tuple[A[tuple[N]], list[int]], lambda r, s: (array(N)(r, s), [1])),
    (tuple[A[tuple[*Batch]], A[tuple[*Batch]]], lambda r, s: (array(Batch)(r, s),) * 2),
    (tuple[A[tuple[N]], A[tuple[N]]], several(array(N), tuple)),
    (deque[A[tuple[N]]], several(array(N), deque)),
    (A[tuple[*Broadcast[*Batch], N]], array(1, N)),
    (A[tuple[*Broadcast[*Batch]]], array()),
    (A[tuple[M | Literal[1], N]], array(1, N)),
    (A[tuple[Literal[2], N]], array(2, N)),
    (A[tuple[Literal[1, 2], int]], array(2, 5)),
    (A[tuple[Add[N, Literal[1]]]], array(2)),
    (A[tuple[Add[N, Literal[1]]]], computed(lambda m, n: (n + 1,))),
    (A[tuple[Add[M, N]]] | None, computed(lambda m, n: (m + n,))),
    (A[tuple[M, Mul[M, N]], F64], computed(lambda m, n: (m, m * n))),
    (A[tuple[Sub[M, N]]], computed(lambda m, n: (abs(m - n),))),
    (A[tuple[Log2[N]]], computed(lambda m, n: (n // 2,))),
    (A[tuple[*Batch, Add[N, N]]], computed(lambda m, n: (n + n,))),
    (A[tuple[AtMost[N]]], array(N)),
    (A[tuple[AtMost[N], M]], computed(lambda m, n: (1, m))),
    (A[tuple[AtMost[Literal[2]], N]], array(1, N)),
    (list[A[tuple[Add[N, Literal[1]]]]], several(array(2), list)),
    (A[tuple[M], np.dtype[D]], array(M)),
    (A[tuple[N], np.dtype[D]] | None, array(N)),
    (np.ndarray[tuple[*Batch], np.dtype[D]], array(Batch)),
    (A[tuple[N], DT], array(N)),
    (list[A[tuple[N], np.dtype[D]]], several(array(N), list)),
    (A[tuple[N], np.dtype[D]] | A[tuple[M, N]], either(array(M, N), array(N))),
    (A[tuple[()]], array()),
    (A, array(1, 2)),
    (np.ndarray[tuple[N], F64], array(N)),
    (A[tuple[N]] | None, array(N)),
    (A[tuple[N]] | A[tuple[M, N]], array(M, N)),
    (A[tuple[N]] | A[tuple[M, N]] | None, either(array(M, N), array(N))),
    (A[tuple[N], F64] | A[tuple[M, M]], either(array(M, M), array(N))),
    (A[tuple[N], F64] | A[tuple[N], np.dtype[np.int64]], array(N)),
    (A[tuple[N]] | A[tuple[*Batch, N]], either(array(Batch, N), array(N))),
    (A[tuple[N]] | float, either(array(N), one_of(1.0, 1))),
    (A[tuple[N]] | A[tuple[N, M]] | str, either(array(N), one_of("a"), array(N, M))),
    (A[tuple[N]] | np.ndarray, either(array(N), array(M, N))),
    (A[tuple[N]] | list[int], either(array(N), one_of([1], ["a"]))),
    (A[tuple[N]] | SizedList[N, int], either(array(N), sized(N, 1, SizedList))),
    (A[tuple[N]] | object, either(array(N), one_of("a"))),
    (
        A[tuple[N]] | A[tuple[M, Add[M, N]]],
        either(array(N), computed(lambda m, n: (m, m + n))),
    ),
    (
        A[tuple[N | Literal[1]]] | A[tuple[Literal[2], N]],
        either(stretched(N), array(2, N)),
    ),
    (list[A[tuple[N]] | A[tuple[M, N]]], several(either(array(N), array(M, N)), list)),
    (list[A[tuple[N]]], lambda rng, sizes: [array(N)(rng, sizes) for _ in "ab"]),
    (SizedList[N, int], sized(N, 1, SizedList)),
    (SizedList[N, str] | None, sized(N, "a", SizedList)),
    (SizedList[Literal[2], Any], sized(2, 1, SizedList)),
    (SizedList[AtMost[Literal[2]], int | str], sized(M, 1, SizedList)),
    (SizedList[AtMost[N], int], sized(N, 1, SizedList)),
    (SizedList[Few, Literal[1]], sized(M, 1, SizedList)),
    (SizedList[N, T], sized(N, 1, SizedList)),
    (SizedList[N, list[int]], sized(N, [1], SizedList)),
    (SizedList[N, SizedList[M, int]], sized(N, [1], SizedList)),
    (SizedTuple[M, float], sized(M, 1, SizedTuple)),
    (SizedDict[N, str, int], pairs(N, SizedDict)),
    (SizedFrozenDict[M, str, int], pairs(M, SizedFrozenDict)),
    (N, number(N)),
    (N | None, number(N)),
    (int, one_of(1, 2, 3, True, np.int64(1))),
    (float, one_of(1.0, 1.0, 2, np.float64(1))),
    (str | None, one_of("a", "b")),
    (list[int], one_of([1], [1, 2], [], ["a"])),
    (Literal["a", "b"], one_of("a", "a", "b", "c", 1)),
    (Literal[1] | str | None, one_of(1, 1, True, "a", 2, None)),
    (Callable[[int], str], one_of(str, lambda x: x, lambda: 1, len, 1)),
    (Callable[[int], str] | None, one_of(None, lambda x: x, lambda: 1)),
    (HasShape, one_of(np.ones(1), np.ones(1), 1, None)),
    (HasShape | int, one_of(np.ones(1), 1, True, "a")),
    (Any, one_of(1, None)),
    (
        Annotated[float, Gt(0)],
        one_of(1.0, 1.0, 2, np.float64(2), 0, -1.0, np.nan, True),
    ),
    (Annotated[int, Interval(ge=0, lt=3)] | None, one_of(1, 1, 2, 3, -1, None)),
    (Annotated[int | None, Gt(0)], one_of(1, 1, 2, 0, None)),
    (Annotated[int, Gt(0)] | str, one_of(1, 0, "a")),
    (Annotated[Any, Gt(0)], one_of(1, 0, "a", None, np.ones(1))),
    (Annotated[str | list[int], MinLen(1)], one_of("a", "", [1], [], ["a"])),
    (Annotated[list[int], MinLen(1)], one_of([1], [1, 2], [], ["a"])),
    (Annotated[Any, FEW], one_of([1], [1, 2], 5)),
    (list[Annotated[int, Gt(0)]], one_of([1], [1, 2], [], [1, 0], ["a"])),
    (dict[str, Annotated[int, Gt(0)]], one_of({"a": 1}, {}, {"a": 0}, {1: 1})),
    (Annotated[N, Gt(1)], number(N)),
    (Annotated[A[tuple[N]], FEW], array(N)),
    (Annotated[A[tuple[N]], FEW] | None, array(N)),
    (Annotated[A[tuple[N]], Gt(0)], array(N)),
    (AllFinite[A[tuple[N]]], array(N)),
    (Annotated[A[tuple[N]], All(Lt(1))], array(N)),
    (Annotated[A[tuple[N]], FEW] | A[tuple[M, N]], either(array(N), array(M, N))),
    (A[tuple[N]] | Annotated[float, Gt(0)], either(array(N), one_of(1.0, -1.0))),
    (list[Annotated[A[tuple[N]], FEW]], several(array(N), list)),
    (
        tuple[A[tuple[N]], Annotated[int, Gt(0)]],
        lambda r, s: (array(N)(r, s), s[N] - 1),
    ),
    (Annotated[SizedList[N, int], MinLen(2)], sized(N, 1, SizedList)),
    (SizedList[N, Annotated[int, Gt(0)]], sized(N, 1, SizedList)),
    (SizedList[N, Annotated[int, Gt(1)]], sized(N, 1, SizedList)),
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


INSIDE = """
def f({parameters}):
    for value, tp in steps:
        seen.append(outcome_of(lambda: check_type(value, tp)))
        seen.append(current_sizes())
    return result
"""


@given(st.integers(0, 2**32), st.booleans())
def test_checks_inside(seed: int, is_method: bool) -> None:
    rng = Random(seed)
    (tp, make), (returned, make_result) = rng.choice(KINDS), rng.choice(KINDS)
    inside = rng.choices(KINDS, k=3)
    checker: Any = rng.choice(["builtin", "builtin", None])
    functions: list[Any] = []
    for _ in range(2):
        parameters = "x: tp, steps, seen, result"
        names: dict[str, Any] = {
            "tp": tp,
            "returned": returned,
            "check_type": check_type,
            "current_sizes": current_sizes,
            "outcome_of": outcome_of,
        }
        source = INSIDE.format(parameters="self, " * is_method + parameters)
        exec(source.replace("):", ") -> returned:", 1), names)
        function = names["f"]
        if is_method:
            function.__qualname__ = "Owner.f"
        functions.append(enforce_types(checker=checker)(function))

    def owner_of(function: Any) -> Any:
        class Owner(Generic[Unpack[Batch], N]):
            f = function

        Owner.__qualname__ = "Owner"
        return Owner()

    owners: list[Any] = [None, None]
    sizes = random_sizes(rng)
    for call in range(12):
        if rng.random() < 0.3:
            sizes = random_sizes(rng)
        if is_method and call % 4 == 0:
            owners = [owner_of(function) for function in functions]
        x = value_for(make, rng, sizes)
        result = value_for(make_result, rng, sizes)
        steps = [
            (value_for(make_inside, rng, sizes), inner)
            for inner, make_inside in rng.choices(inside, k=rng.randint(1, 4))
        ]
        outcomes: list[Any] = []
        for before, function, owner in zip((1, 10**9), functions, owners):
            seen: list[Any] = []
            run = function if owner is None else owner.f
            found = outcome(before, lambda: run(x, steps, seen, result))
            known = _instances._instance_sizes.get(id(owner))
            kept = None if owner is None or known is None else known.sizes.copy()
            if found[0] == "result":
                found = ("result",)
            outcomes.append((found, seen, kept))
        assert outcomes[0] == outcomes[1], (tp, returned, x, steps, result)


def outcome_of(call: Callable[[], Any]) -> Any:
    try:
        call()
    except Exception as error:
        return type(error), str(error)
    return "right"


@given(st.integers(0, 2**32))
def test_dataclasses(seed: int) -> None:
    """Make instances, and set their fields later."""
    rng = Random(seed)
    names = rng.sample(FIELD_NAMES, rng.randint(1, 3))
    kinds = {name: rng.choice(FIELD_KINDS) for name in names}
    keyword_only = {name for name in names if rng.random() < 0.2}
    extras: dict[str, dict[str, Any]] = {}
    has_default = False
    for name, (_, make) in kinds.items():
        extras[name] = {"kw_only": name in keyword_only}
        needs_default = has_default and name not in keyword_only
        if not needs_default and rng.random() < 0.7:
            continue
        has_default = has_default or name not in keyword_only
        value = value_for(make, rng, random_sizes(rng))
        if rng.random() < 0.5:
            extras[name]["default_factory"] = lambda value=value: value
        else:
            extras[name]["default"] = value if type(value).__hash__ else None
    base: Any = rng.choice([TypedDataclass, TypedDataclass, WithPostInit])[M, N]
    options: dict[str, Any] = {
        "slots": rng.random() < 0.3,
        "frozen": rng.random() < 0.3,
    }
    made = [
        make_dataclass(
            "Data",
            [(name, tp, field(**extras[name])) for name, (tp, _) in kinds.items()],
            bases=(base,),
            **options,
        )
        for _ in range(2)
    ]
    type_arguments = rng.choice([None, (int, int), (int, Literal[2])])
    sizes = random_sizes(rng)
    for _ in range(12):
        if rng.random() < 0.3:
            sizes = random_sizes(rng)
        keywords = {
            name: value_for(make, rng, sizes)
            for name, (_, make) in kinds.items()
            if len(extras[name]) == 1 or rng.random() < 0.6
        }
        given = keywords.copy()
        arguments: list[Any] = []
        for name in names:
            if name in keyword_only:
                continue
            if name not in keywords or rng.random() < 0.3:
                break
            arguments.append(keywords.pop(name))
        name = rng.choice(names)
        new = value_for(kinds[name][1], rng, sizes)
        outcomes: list[Any] = []
        for before, cls in zip((1, 10**9), made):
            alias: Any = cls if type_arguments is None else as_any(cls)[type_arguments]
            found = outcome(before, lambda: alias(*arguments, **keywords))
            if found[0] == "result":
                instance = found[1]
                assert all(getattr(instance, n) is value for n, value in given.items())
                state = repr([getattr(instance, name) for name in names])
                changed = outcome(before, lambda: setattr(instance, name, new))
                found = state, changed, getattr(instance, name) is new
            outcomes.append(found)
        assert outcomes[0] == outcomes[1], (kinds, extras, type_arguments, given)


# Also those that the code which is written uses for itself
FIELD_NAMES = """
    a b x type len int map tuple shape rank known own a0 b1 v0 v1 n0 i1 quick make cls
    _typingkit args
""".split()
FIELD_KINDS: list[tuple[Any, Make]] = [
    *KINDS,
    *[
        (int, lambda rng, _: rng.choice([1, 1, 1, True, "a"])),
        (str | None, lambda rng, _: rng.choice(["a", "b", None, 1])),
        (list[int], lambda rng, _: rng.choice([[1], [1, 2], [], ["a"], (1,)])),
        (Any, lambda rng, _: rng.choice([1, "a"])),
    ]
    * 4,
]


class WithPostInit(TypedDataclass[M, N]):
    def __post_init__(self, *args: Any) -> None:
        super().__post_init__(*args)


def as_any(value: Any) -> Any:
    return value


CONTAINERS: list[tuple[Any, Any]] = [
    (cls[(length, *([str] * (cls in (SizedDict, SizedFrozenDict))), item)], cls)
    for cls in as_any(
        (
            SizedList,
            SizedTuple,
            SizedSet,
            SizedFrozenSet,
            SizedDeque,
            SizedDict,
            SizedFrozenDict,
        )
    )
    for length in (int, Literal[2], Literal[1, 3], AtMost[Literal[2]])
    for item in (int, float, Any, int | str, Literal[1, 2], tuple[int, ...], object)
]
CHANGES: list[tuple[str, int]] = [
    ("append", 1),
    ("appendleft", 1),
    ("add", 1),
    ("discard", 1),
    ("remove", 1),
    ("extend", 3),
    ("extendleft", 3),
    ("update", 3),
    ("pop", 0),
    ("popleft", 0),
    ("popitem", 0),
    ("clear", 0),
    ("copy", 0),
    ("reverse", 0),
    ("__setitem__", 2),
    ("setdefault", 2),
    ("insert", 2),
    ("__delitem__", 4),
    ("__iadd__", 3),
    ("__imul__", 4),
    ("__ior__", 3),
]


@given(st.integers(0, 2**32))
def test_containers(seed: int) -> None:
    """Create and change containers, with items looked up by type and without."""
    rng = Random(seed)
    alias, cls = rng.choice(CONTAINERS)
    is_mapping = cls in (SizedDict, SizedFrozenDict)

    def item() -> Any:
        return rng.choice([1, 1, 1, 2, 2, True, 1.5, "a", (1,), None])

    def items() -> Any:
        if is_mapping:
            keys = rng.sample(["a", "b", "c", "d", 1], rng.randint(0, 3))
            return {key: item() for key in keys}
        first = item()
        return [
            first if rng.random() < 0.8 else item() for _ in range(rng.randint(0, 3))
        ]

    def state(container: Any) -> Any:
        contents = container.items() if is_mapping else container
        return (
            repr(list(contents))
            if not isinstance(container, (set, frozenset))
            else set(container),
            getattr(container, "maxlen", None),
            getattr(container, "_binding", None),
            vars(container).get("__orig_class__"),
            vars(container).get("__runtime_validated__"),
        )

    def both(call: Callable[[Any], Any], targets: Any = (None, None)) -> list[Any]:
        outcomes: list[Any] = []
        for is_quick, target in zip((True, False), targets):
            with pytest.MonkeyPatch.context() as patch:
                if not is_quick:
                    patch.setattr(_container, "checks_everything", lambda _: False)
                outcomes.append(outcome(_quick.CALLS_BEFORE, lambda: call(target)))
        return outcomes

    for _ in range(6):
        contents = items()
        made = both(lambda _: alias(contents))
        if made[0][0] != "result":
            assert made[0] == made[1], (alias, contents)
            continue
        assert made[1][0] == "result", (alias, contents)
        containers = [found[1] for found in made]
        assert state(containers[0]) == state(containers[1])
        for _ in range(8):
            name, kind = rng.choice(CHANGES)
            if not hasattr(cls, name):
                continue
            key = rng.choice(["a", "b", "z"]) if is_mapping else rng.randint(-1, 2)
            args = {0: (), 1: (item(),), 2: (key, item()), 3: (items(),), 4: (key,)}[
                kind
            ]
            changed = both(lambda c: getattr(c, name)(*args), containers)
            results = [
                (found[0], repr(found[1])) if found[0] == "result" else found
                for found in changed
            ]
            if (
                not isinstance(containers[0], (set, frozenset))
                or changed[0][0] != "result"
            ):
                assert results[0] == results[1], (alias, name, args)
            assert state(containers[0]) == state(containers[1]), (alias, name, args)


@given(st.integers(0, 2**32))
def test_items_together_or_one_by_one(seed: int) -> None:
    rng = Random(seed)
    item: Any = rng.choice([int, float, int | str, Literal[1, 2], Any, list[int]])
    origin: Any = rng.choice([list, deque, tuple, set, frozenset])
    inside = [1, 2, True, "a", 1.5] + ([[1], ["a"]] if origin in (list, deque) else [])
    containers = [list, deque] if origin in (list, deque) else [tuple, set, frozenset]
    values = [
        rng.choice([origin] * 5 + containers)(rng.choices(inside, k=rng.randint(0, 2)))
        for _ in range(rng.randint(0, 3))
    ]
    expected = tuple[item, ...] if origin is tuple else origin[item]
    matcher = Matcher(rng.random() < 0.5, rng.random() < 0.5)
    each = all(matcher.fits(value, expected) for value in values)
    assert matcher.all_fit(values, expected) == each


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

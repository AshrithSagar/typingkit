"""
Stress tests of the arrays
=======
Random shapes and annotations, checked by typingkit and by a simple model of what they
mean. And random NumPy programs, run on typed and on plain arrays.
"""
# tests/stress/test_arrays.py

import operator
import warnings
from collections.abc import Callable
from typing import Annotated, Any, Literal

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from typing_extensions import TypeVar

from typingkit.core import AtLeast, AtMost, Between, SizedDataclass, SizeError
from typingkit.numpy import DimensionError, RankError, TypedNDArray, enforce_shapes
from typingkit.numpy.dims import Add, Mul, Sub

A: Any = TypedNDArray
TYPEVARS: list[Any] = [TypeVar(name, bound=int, default=int) for name in "KMN"]
type Two = Literal[2]

# Dimensions, with whether they allow a size, given those of the TypeVars
Dim = tuple[Any, Callable[[int, dict[Any, int]], bool]]
_LITERALS: list[Dim] = [
    (int, lambda size, _: True),
    (Any, lambda size, _: True),
    (Literal[2], lambda size, _: size == 2),
    (Two, lambda size, _: size == 2),
    (Annotated[Literal[3], "note"], lambda size, _: size == 3),
    (Literal[1, 3], lambda size, _: size in (1, 3)),
    (Literal[1] | Literal[2], lambda size, _: size in (1, 2)),
    (AtLeast[Literal[2]], lambda size, _: size >= 2),
    (AtMost[Literal[2]], lambda size, _: size <= 2),
    (Between[Literal[1], Literal[2]], lambda size, _: 1 <= size <= 2),
    (Add[Literal[1], Literal[2]], lambda size, _: size == 3),
]


def _of_typevar(t: Any) -> list[Dim]:
    def is_equal(f: Callable[[int], int]) -> Callable[[int, dict[Any, int]], bool]:
        return lambda size, sizes: t not in sizes or size == f(sizes[t])

    return [
        (t, is_equal(lambda n: n)),
        (t, is_equal(lambda n: n)),  # More often
        (Add[t, Literal[1]], is_equal(lambda n: n + 1)),
        (Sub[t, Literal[1]], is_equal(lambda n: n - 1)),
        (Mul[t, Literal[2]], is_equal(lambda n: n * 2)),
        (AtMost[t], lambda size, sizes: t not in sizes or size <= sizes[t]),
    ]


dims = st.sampled_from([*_LITERALS, *(dim for t in TYPEVARS for dim in _of_typevar(t))])
shapes = st.lists(st.integers(0, 4), max_size=4).map(tuple)


def model(annotated: list[list[Dim]], actual: list[tuple[int, ...]]) -> bool:
    """Whether arrays of these shapes fit, when they share their TypeVars."""
    if any(len(a) != len(b) for a, b in zip(annotated, actual)):
        return False
    pairs = [p for a, b in zip(annotated, actual) for p in zip(a, b)]
    sizes: dict[Any, int] = {}
    for (dim, _), size in pairs:
        if isinstance(dim, TypeVar) and sizes.setdefault(dim, size) != size:
            return False
    return all(allows(size, sizes) for (_, allows), size in pairs)


def passes(call: Callable[[], object]) -> bool:
    try:
        call()
    except (DimensionError, RankError, SizeError):
        return False
    return True


@st.composite
def dims_and_shape(draw: st.DrawFn) -> tuple[list[Dim], tuple[int, ...]]:
    annotated = draw(st.lists(dims, max_size=4))
    if draw(st.integers(0, 9)) == 0:
        return annotated, draw(shapes)
    size = st.integers(0, 4)
    return annotated, tuple(draw(size) for _ in annotated)


def shape_of(annotated: list[Dim]) -> Any:
    return tuple[tuple(dim for dim, _ in annotated)]


@given(dims_and_shape())
def test_one_array(case: tuple[list[Dim], tuple[int, ...]]) -> None:
    annotated, actual = case
    fits = model([annotated], [actual])
    alias = A[shape_of(annotated)]
    for _ in range(2):  # What is prepared the first time has to agree
        assert passes(lambda: alias(np.empty(actual))) == fits


@given(st.lists(dims_and_shape(), min_size=1, max_size=4))
def test_arrays_that_share_sizes(
    cases: list[tuple[list[Dim], tuple[int, ...]]],
) -> None:
    arrays = [np.empty(actual) for _, actual in cases]
    fits = model([a for a, _ in cases], [b for _, b in cases])
    annotations = {f"a{i}": A[shape_of(a)] for i, (a, _) in enumerate(cases)}

    # As the parameters of a function
    names = ", ".join(annotations)
    namespace: dict[str, Any] = {}
    exec(f"def f({names}): pass", namespace)
    namespace["f"].__annotations__.update(annotations)
    f = enforce_shapes(namespace["f"])
    assert passes(lambda: f(*arrays)) == fits

    # As the fields of a dataclass
    import dataclasses

    params = tuple(TYPEVARS)
    cls: Any = dataclasses.make_dataclass(
        "Batch",
        list(annotations.items()),
        bases=(SizedDataclass[params],),
    )
    assert passes(lambda: cls(*arrays)) == fits

    # And in a tuple that a function returns
    def g() -> Any:
        return tuple(arrays)

    g.__annotations__["return"] = tuple[tuple(annotations.values())]
    assert passes(enforce_shapes(g)) == fits


UNARY: list[Callable[[Any], Any]] = [
    operator.neg,
    abs,
    np.exp,
    np.sort,
    np.ravel,
    np.cumsum,
    lambda x: x.T,
    lambda x: x[..., :1],
    lambda x: x[None],
    lambda x: x[x > 0],
    lambda x: x.sum(),
    lambda x: x.max(axis=0),
    lambda x: x.mean(axis=-1, keepdims=True),
    lambda x: x.astype(np.float32),
    lambda x: x.astype(int),
    lambda x: x.reshape(-1, 1),
    lambda x: np.concatenate([x, x]),
    lambda x: np.where(x > 0, x, 0),
    lambda x: x.copy(),
    lambda x: x.view(),
]
BINARY: list[Callable[[Any, Any], Any]] = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.pow,
    operator.lt,
    operator.eq,
    operator.matmul,
    operator.iadd,
    operator.imul,
    np.maximum,
    np.outer,
]
programs = st.lists(
    st.tuples(st.just(1), st.integers(0, len(UNARY) - 1), st.integers(0, 9))
    | st.tuples(st.just(2), st.integers(0, len(BINARY) - 1), st.integers(0, 9)),
    max_size=10,
)


def execute(program: list[tuple[int, int, int]], start: Any) -> list[Any]:
    values = [start]
    for arity, function, other in program:
        try:
            if arity == 1:
                values.append(UNARY[function](values[-1]))
            else:
                values.append(BINARY[function](values[-1], values[other % len(values)]))
        except Exception as error:
            return [*values, type(error)]
        if np.size(values[-1]) > 10_000:
            break
    return values


@given(
    hnp.arrays(
        st.sampled_from([np.float64, np.float32, np.int64, np.bool]),
        hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=3),
        elements=st.integers(0, 1),
    ),
    programs,
)
def test_programs_do_the_same_as_in_numpy(array: Any, program: Any) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = execute(program, array.copy())
        actual = execute(program, A(array))
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        if isinstance(e, type):
            assert a is e
            continue
        assert isinstance(a, np.ndarray) == isinstance(e, np.ndarray)
        assert (np.shape(a), a.dtype) == (np.shape(e), e.dtype)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(e))

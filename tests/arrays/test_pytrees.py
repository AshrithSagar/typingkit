"""
PyTrees
=======
Nested containers of arrays and other values, with ``PyTree``.
"""
# tests/arrays/test_pytrees.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated, no-untyped-def"

from collections import OrderedDict, defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeVarTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AnnotationError,
    PerLeaf,
    PyTree,
    RuntimeGeneric,
    RuntimeOptions,
    SizedList,
    StructureError,
    TypedDataclass,
    _quick,
    check_type,
    current_sizes,
    enforce_types,
    fits_type,
    register_pytree_node,
)
from typingkit.numpy import DimensionError, TypedNDArray

N = TypeVar("N", bound=int)
M = TypeVar("M", bound=int)
S = TypeVar("S")
T = TypeVar("T")
Shape = TypeVarTuple("Shape")
A: Any = TypedNDArray
Tree: Any = PyTree
check: Any = check_type
fits: Any = fits_type
TIMES = _quick.CALLS_BEFORE + 3


def ones(*shape: int) -> Any:
    return np.ones(shape)


class Point(NamedTuple):
    x: Any
    y: Any


@pytest.mark.parametrize(
    "value",
    [
        1,
        None,
        [],
        {},
        [1, 2],
        (1, [2, {"a": 3}]),
        {"a": 1, 2: 3},
        Point(1, [2]),
        OrderedDict(a=1),
        defaultdict(list, a=[1]),
        deque([1]),
        {"a": None, "b": (None, 1)},
    ],
)
def test_leaves(value: Any) -> None:
    assert fits(value, Tree[int])
    assert check(value, Tree[int, S]) is value
    assert not fits([value, "a"], Tree[int])
    assert not fits({"b": (value, 1.5)}, Tree[int])
    assert fits([value, "a"], PyTree)


def test_where_the_wrong_leaf_is() -> None:
    @enforce_types
    def f(x: Tree[int]) -> None: ...

    for value, where in (
        ({"a": [1, "b"]}, r"`x` at \['a'\]\[1\]: expected 'int'"),
        (Point(1, "b"), r"`x` at \.y"),
        ("b", "`x`: expected 'int'"),
        (SizedList([1]), "`x`"),  # A subclass is a leaf, as for JAX
    ):
        with pytest.raises(AnnotationError, match=where):
            f(value)


def test_leaves_that_are_containers() -> None:
    assert fits({"a": (1, 2)}, Tree[tuple[int, int]])
    assert not fits({"a": (1, 2, 3)}, Tree[tuple[int, int]])
    assert fits([SizedList([1])], Tree[SizedList[N, int]])
    assert fits([None, 1], Tree[int | None])
    assert fits([[1.5], ["a"]], Tree[list[float] | str])


def test_sizes() -> None:
    @enforce_types
    def f(x: A[tuple[N]], tree: Tree[A[tuple[M, N]] | float]) -> None: ...

    for _ in range(TIMES):
        f(ones(3), {"a": ones(2, 3), "b": [ones(2, 3), 1.0]})
        with pytest.raises(DimensionError, match=r"\['b'\]\[0\]"):
            f(ones(3), {"a": ones(2, 3), "b": [ones(2, 4)]})
        with pytest.raises(DimensionError):
            f(ones(3), {"a": ones(2, 3), "b": [ones(1, 3)]})
        with pytest.raises(AnnotationError):
            f(ones(3), {"a": "b"})


def test_same_structure() -> None:
    @enforce_types
    def f(x: Tree[int, S], y: Tree[str, S]) -> Tree[float, S]:
        assert isinstance(current_sizes()[S], tuple)
        return result

    x: Any
    y: Any
    result: Any
    for _ in range(TIMES):
        for x, y, result in (  # noqa: B007
            (1, "a", 2.0),
            ({"a": 1, "b": [2]}, {"b": ["c"], "a": "d"}, {"a": 1.0, "b": [2.0]}),
            (Point(1, None), Point("a", None), Point(1.0, None)),
        ):
            f(x, y)
        result = [1.0]
        for x, y, where in (
            ([1], ("a",), r"`y` has to be \[\*\] as in ~S, got \(\*,\)"),
            ([1], ["a", "b"], "`y`"),
            ([1], [["a"]], r"`y` at \[0\] has to be a leaf"),
            ({"a": 1}, {"b": "a"}, "`y`"),
            ([None], ["a"], r"`y` at \[0\] has to be None"),
            ((1,), ("a",), "return value"),
        ):
            with pytest.raises(StructureError, match=where):
                f(x, y)


def test_sizes_of_each_leaf() -> None:
    type Params[Structure] = PyTree[TypedNDArray[tuple[*PerLeaf[*Shape]]], Structure]

    @enforce_types
    def step(params: Params[S], gradients: Params[S]) -> Params[S]:
        return result

    params = {"w": ones(2, 3), "b": [ones(3), ones()]}
    for _ in range(TIMES):
        result: Any = params
        step(params, params)
        for wrong, where in (
            ({"w": ones(2, 4), "b": [ones(3), ones()]}, r"\['w'\]"),
            ({"w": ones(2, 3), "b": [ones(3), ones(1)]}, r"\['b'\]\[1\]"),
        ):
            with pytest.raises(DimensionError, match=f"`gradients` at {where}"):
                step(params, wrong)
            result = wrong
            with pytest.raises(DimensionError, match=f"return value at {where}"):
                step(params, params)
            result = params


def test_some_sizes_of_each_leaf() -> None:
    @enforce_types
    def f(
        x: A[tuple[M]],
        a: Tree[A[tuple[M, *PerLeaf[N]]]],
        b: Tree[A[tuple[*PerLeaf[N], M]]],
    ) -> None: ...

    f(ones(2), [ones(2, 3), ones(2, 4)], [ones(3, 2), ones(4, 2)])
    for a, b in (((3, 3), (3, 2)), ((2, 3), (4, 2)), ((2, 3), (3, 3))):
        with pytest.raises(DimensionError):
            f(ones(2), [ones(*a)], [ones(*b)])


def test_outside_of_a_tree_these_are_ordinary_sizes() -> None:
    assert fits(ones(2, 2), A[tuple[*PerLeaf[N, N]]])
    assert not fits(ones(2, 3), A[tuple[*PerLeaf[N, N]]])


@enforce_types
def composed(
    below: Tree[int, tuple[S, T]],
    x: Tree[int, S],
    y: Tree[int, T],
    above: Tree[int, tuple[Any, T]],
    any_below: Tree[int, tuple[S, ...]],
) -> None: ...


def test_structures_of_others() -> None:
    right: list[Any] = [
        {"a": (1, 1), "b": (1, 1)},
        {"a": 1, "b": 1},
        (1, 1),
        [(1, 1), {"k": (1, 1)}],
        {"a": 1, "b": [1, [1]]},
    ]
    composed(*right)
    for index, wrong in (
        (0, {"a": (1, 1), "b": 1}),
        (0, {"a": (1, 1), "b": (1, [1])}),
        (0, 1),
        (3, [(1, 1), 1]),
        (3, (1, 1, 1)),
        (3, 1),
        (4, {"a": 1}),
        (4, 1),
    ):
        values = right.copy()
        values[index] = wrong
        with pytest.raises(StructureError):
            composed(*values)


def test_structure_above_what_is_empty() -> None:
    @enforce_types
    def f(x: Tree[int, S], y: Tree[int, tuple[Any, S]]) -> None: ...

    for empty in None, [], {}, [None, {}]:
        f((1, 2), empty)
        f((1, 2), [(3, 4), empty])
        with pytest.raises(StructureError):
            f((1, 2), [3, empty])


def test_structures_that_are_not_known() -> None:
    @enforce_types
    def below(x: Tree[int, S], y: Tree[int, tuple[S, T]]) -> Tree[int, T]:
        return (1, 1)

    below([1, 2], [(1, 2), (3, 4)])  # Each leaf has the same below, which is T
    with pytest.raises(StructureError):
        below([1, 2], [(1, 2), 3])
    with pytest.raises(StructureError, match="return value"):
        below([1, 2], [1, 2])

    structure: Any
    for structure in tuple[S, T], tuple[Any, S], tuple[S, Any]:
        with pytest.raises(StructureError, match="isn't known"):
            check([1], Tree[int, structure])
    for structure in int, tuple[int, S], tuple[()]:
        with pytest.raises(TypeError, match="has to be a TypeVar"):
            check([1], Tree[int, structure])


class Optimizer(RuntimeGeneric[S]):
    @enforce_types
    def start(self, params: Tree[float, S]) -> None: ...

    @enforce_types
    def step(self, gradients: Tree[float, S]) -> None: ...


def test_structure_of_an_instance() -> None:
    first: Any = Optimizer()
    second: Any = Optimizer()
    with pytest.raises(AnnotationError):
        first.start(["a"])
    first.start({"a": 1.0})
    second.start([1.0])
    first.step({"a": 2.0})
    second.step([2.0])
    with pytest.raises(StructureError):
        first.step([1.0])


def test_dataclass() -> None:
    @dataclass
    class State(TypedDataclass[N, S]):
        params: PyTree[TypedNDArray[tuple[N]], S]
        momentum: PyTree[TypedNDArray[tuple[N]], S]

    make: Any = State
    make([ones(3)], [ones(3)])
    with pytest.raises(StructureError):
        make([ones(3)], (ones(3),))
    with pytest.raises(DimensionError):
        make([ones(3)], [ones(4)])
    with pytest.raises(AnnotationError):
        make([ones(3)], ["a"])


def test_inside_functions_and_generators() -> None:
    @enforce_types
    def f(params: Tree[int, S], *others: Any) -> Iterator[Tree[int, S]]:
        for other in others:
            check(other, Tree[float, S])
            yield other

    assert list(f([1], [2], [3])) == [[2], [3]]
    with pytest.raises(StructureError, match="checked value"):
        list(f([1], (2,)))
    with pytest.raises(AnnotationError, match="yielded item"):
        list(f([1], [2.5]))


def test_in_other_types() -> None:
    @enforce_types
    def f(x: list[Tree[int, S]], y: Tree[int, S] | None = None) -> None: ...

    f([[1], [2]])
    f([[1], [2]], [3])
    for x, y in (([[1], (2,)], None), ([[1]], (2,))):
        with pytest.raises(StructureError):
            f(x, y)


def test_checker_of_the_function() -> None:
    @enforce_types(checker=None)
    def sizes_only(x: Tree[A[tuple[N]], S], y: Tree[int, S]) -> None: ...

    sizes_only([ones(3), "a"], ["a", "b"])
    with pytest.raises(StructureError):
        sizes_only([ones(3)], 1)
    with pytest.raises(DimensionError):
        sizes_only([ones(3), ones(4)], [1, 2])

    @enforce_types(checker="beartype")
    def with_beartype(x: Tree[list[int]]) -> None: ...

    with_beartype({"a": [1]})
    with pytest.raises(AnnotationError, match=r"at \['a'\]"):
        with_beartype({"a": ["b"]})


def test_register() -> None:
    class Layer:
        def __init__(self, weights: Any, name: str) -> None:
            self.weights: Any = weights
            self.name: str = name

    assert not fits(Layer(1, "a"), Tree[int])
    register_pytree_node(Layer, lambda layer: ((layer.weights,), layer.name))
    assert fits(Layer([1, 2], "a"), Tree[int])
    assert not fits(Layer(["b"], "a"), Tree[int])

    @enforce_types
    def f(x: Tree[int, S], y: Tree[int, S]) -> None: ...

    f(Layer(1, "a"), Layer(2, "a"))
    with pytest.raises(StructureError):
        f(Layer(1, "a"), Layer(2, "b"))
    wrong: Any = register_pytree_node
    with pytest.raises(TypeError, match="a class and a function"):
        wrong(Layer(1, "a"), None)


def test_turned_off() -> None:
    @enforce_types
    def f(x: Tree[int, S], y: Tree[int, S]) -> None: ...

    with RuntimeOptions.scoped(validate=False):
        f([1], "a")


def test_is_not_a_class_of_values() -> None:
    make: Any = PyTree
    for call in make, Tree[int]:
        with pytest.raises(TypeError, match="only for annotations"):
            call([1])

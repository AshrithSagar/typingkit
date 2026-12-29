"""
JAX tests
=======
Skipped if JAX isn't installed.
"""
# tests/other_libraries/test_jax.py

from dataclasses import dataclass
from typing import Any, Literal, TypeVarTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    PerLeaf,
    PyTree,
    SizeError,
    StructureError,
    TypedDataclass,
    check_type,
    fits_type,
)

jax: Any = pytest.importorskip("jax")
jnp: Any = pytest.importorskip("jax.numpy")

from typingkit.jax import (  # noqa: E402
    DimensionError,
    DTypeError,
    RankError,
    TypedArray,
    enforce_types,
)
from typingkit.numpy.dims import Add, Broadcast  # noqa: E402

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
F32 = np.dtype[np.float32]

A: Any = TypedArray
Matrix = A[tuple[Literal[2], Literal[3]], F32]


def test_returns_the_same_array() -> None:
    x = jnp.zeros((2, 3))
    assert Matrix(x) is x
    assert TypedArray(x) is x


def test_broadcasting() -> None:
    @enforce_types
    def add[*Batch](
        x: A[tuple[*Broadcast[*Batch]]],  # type: ignore[valid-type]
        y: A[tuple[*Broadcast[*Batch]]],  # type: ignore[valid-type]
    ) -> A[tuple[*Batch]]:  # type: ignore[valid-type]
        return x + y

    assert add(jnp.ones((8, 1, 3)), jnp.ones((5, 3))).shape == (8, 5, 3)
    with pytest.raises(DimensionError, match=r"\(4, 3\) can't be broadcast with"):
        add(jnp.ones((8, 5, 3)), jnp.ones((4, 3)))


def test_checks_inside_functions() -> None:
    check: Any = check_type  # Shapes made at runtime aren't types to a type checker

    @enforce_types
    def f(x: A[tuple[N]], y: Any, z: Any) -> A[tuple[M]]:
        check(y, A[tuple[N, M]])
        return z

    for _ in range(20):
        f(jnp.zeros(3), jnp.zeros((3, 4)), jnp.zeros(4))
        with pytest.raises(DimensionError):
            f(jnp.zeros(3), jnp.zeros((2, 4)), jnp.zeros(4))
        with pytest.raises(DimensionError):
            f(jnp.zeros(3), jnp.zeros((3, 4)), jnp.zeros(5))


def test_is_quick(monkeypatch: pytest.MonkeyPatch) -> None:
    @enforce_types
    def f(
        x: A[tuple[N]] | A[tuple[M, N]] | float,
        y: A[tuple[Add[N, Literal[1]]]],  # type: ignore[valid-type]
    ) -> A[tuple[Add[N, Literal[1]]]]:  # type: ignore[valid-type]
        return y

    for _ in range(20):
        f(jnp.zeros(3), jnp.zeros(4))
    # From here on, only code that was written for it runs
    monkeypatch.setattr("typingkit.core._enforce.Call", None)
    f(jnp.zeros(3), jnp.zeros(4))
    f(jnp.zeros((2, 3)), jnp.zeros(4))


def test_batch_dimensions() -> None:
    @enforce_types
    def total[*Batch, D: int](
        x: A[tuple[*Batch, D], F32],  # type: ignore[valid-type]
        mask: A[tuple[*Batch]],  # type: ignore[valid-type]
    ) -> A[tuple[*Batch]]:  # type: ignore[valid-type]
        return x.sum(-1) * mask

    assert total(jnp.ones((2, 5, 3)), jnp.ones((2, 5))).shape == (2, 5)
    with pytest.raises(DimensionError, match=r"Batch. expected \(2, 5\)"):
        total(jnp.ones((2, 5, 3)), jnp.ones((2, 4)))
    # One program for each number of dimensions
    assert jax.jit(total)(jnp.ones((2, 5, 3)), jnp.ones((2, 5))).shape == (2, 5)


def test_shape_and_dtype() -> None:
    with pytest.raises(DimensionError):
        Matrix(jnp.zeros((2, 2)))
    with pytest.raises(RankError):
        Matrix(jnp.zeros(2))
    with pytest.raises(DTypeError):
        Matrix(jnp.zeros((2, 3), int))
    with pytest.raises(TypeError, match="expected a jax"):
        Matrix(np.zeros((2, 3), np.float32))


def test_dtypes_that_numpy_does_not_have() -> None:
    x = jnp.zeros(3, jnp.bfloat16)
    for expected in (np.floating, np.number, jnp.bfloat16):
        assert A[tuple[int], np.dtype[expected]](x) is x  # type: ignore[valid-type]
    for expected in (np.float16, np.float32, np.integer):
        with pytest.raises(DTypeError, match="got bfloat16"):
            A[tuple[int], np.dtype[expected]](x)  # type: ignore[valid-type]
    A[tuple[int], np.dtype[np.signedinteger]](jnp.zeros(3, jnp.int4))


class TestTransformations:
    def test_jit_checks_while_tracing(self) -> None:
        calls = 0

        @jax.jit  # type: ignore[untyped-decorator]
        def double(x: Any) -> Any:
            nonlocal calls
            calls += 1
            return Matrix(x) * 2

        for _ in range(3):
            assert double(jnp.ones((2, 3))).shape == (2, 3)
        assert calls == 1
        with pytest.raises(DimensionError):
            double(jnp.ones((3, 3)))

    def test_vmap_checks_each_example(self) -> None:
        f = jax.vmap(lambda x: A[tuple[Literal[3]]](x).sum())
        assert f(jnp.ones((5, 3))).shape == (5,)
        with pytest.raises(DimensionError):
            f(jnp.ones((5, 4)))

    def test_grad(self) -> None:
        gradient = jax.grad(lambda x: (Matrix(x) ** 2).sum())(jnp.ones((2, 3)))
        assert gradient.tolist() == [[2.0] * 3] * 2


def test_enforce_types_under_jit() -> None:
    @enforce_types
    def matvec(
        a: TypedArray[tuple[M, N], F32], x: TypedArray[tuple[N], F32]
    ) -> TypedArray[tuple[M], F32]:
        return a @ x

    for call in (matvec, jax.jit(matvec)):
        assert call(jnp.ones((2, 3)), jnp.ones(3)).shape == (2,)
        with pytest.raises(DimensionError):
            call(jnp.ones((2, 3)), jnp.ones(4))
        with pytest.raises(DTypeError):
            call(jnp.ones((2, 3)), jnp.ones(3, int))


def test_checks_inside_functions_under_jit() -> None:
    check: Any = check_type

    @enforce_types
    @jax.jit  # type: ignore[untyped-decorator, unused-ignore]
    def f(x: A[tuple[N]], y: Any) -> Any:
        check(y, A[tuple[N]])
        return x + y

    f(jnp.zeros(3), jnp.zeros(3))
    with pytest.raises(DimensionError):
        f(jnp.zeros(3), jnp.zeros(1))


def test_dataclass() -> None:
    @dataclass
    class Batch(TypedDataclass[N]):
        x: TypedArray[tuple[N, Literal[2]]]
        y: TypedArray[tuple[N]]

    make: Any = Batch
    make(jnp.ones((3, 2)), jnp.ones(3))
    with pytest.raises(SizeError):
        make(jnp.ones((3, 2)), jnp.ones(4))


def test_pytrees() -> None:
    S = TypeVar("S")
    Shape = TypeVarTuple("Shape")
    tree: Any = PyTree
    params: Any = tree[A[tuple[*PerLeaf[*Shape]]], S]  # type: ignore[valid-type]

    @enforce_types
    def step(x: params, gradients: params) -> params:  # type: ignore[valid-type]
        return x

    x = {"w": jnp.zeros((2, 3)), "b": (jnp.zeros(3),)}
    step(x, x)
    with pytest.raises(DimensionError, match=r"at \['b'\]\[0\]"):
        step(x, {**x, "b": (jnp.zeros(4),)})
    with pytest.raises(StructureError):
        step(x, {**x, "b": [jnp.zeros(3)]})

    # Those of the instance under jax.grad and jax.jit have it too
    @jax.jit  # type: ignore[untyped-decorator, unused-ignore]
    @enforce_types
    def loss(x: Any) -> Any:
        return x["w"].sum() + x["b"][0].sum()

    step(x, jax.grad(loss)(x))


def test_registered_pytrees() -> None:
    @jax.tree_util.register_pytree_with_keys_class
    class Layer:
        def __init__(self, weights: Any, name: str) -> None:
            self.weights: Any = weights
            self.name: str = name

        def tree_flatten_with_keys(self) -> Any:
            key = jax.tree_util.GetAttrKey("weights")
            return ((key, self.weights),), self.name

        @classmethod
        def tree_unflatten(cls, name: str, children: Any) -> Any:
            make: Any = cls
            return make(*children, name)

    S = TypeVar("S")
    tree: Any = PyTree
    fits: Any = fits_type
    assert fits([Layer(1, "a"), Layer([2, None], "b")], tree[int])
    assert not fits(object(), tree[int])

    @enforce_types
    def f(x: tree[int, S], y: tree[int, S]) -> None: ...  # type: ignore[valid-type]

    f(Layer([1], "a"), Layer([2], "a"))
    for other in Layer([1], "b"), Layer((1,), "a"), 1:
        with pytest.raises(StructureError):
            f(Layer([1], "a"), other)
    with pytest.raises(Exception, match=r"at \.weights\[0\]"):
        f(Layer(["a"], "a"), 1)

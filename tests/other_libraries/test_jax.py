"""
JAX tests
=======
Skipped if JAX isn't installed.
"""
# tests/other_libraries/test_jax.py

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import SizeError, TypedDataclass, check_type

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
    @jax.jit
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

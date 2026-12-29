"""
Static type tests of JAX
=======
What type checkers see for operations on arrays, against what JAX returns. Like
``tests/arrays/test_static.py``, but type checkers need JAX to be installed for it.
"""
# tests/other_libraries/test_jax_static.py

# mypy: warn-unused-ignores
# pyright: reportUnnecessaryTypeIgnoreComment = true, reportUnusedExpression = false
# pyright: reportUnusedVariable = false
# The types of JAX are partly unknown
# pyright: reportUnknownMemberType = false

from typing import TYPE_CHECKING, Any, TypeAlias
from typing import Literal as L

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import assert_type

    import jax
    import jax.numpy as jnp
else:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def assert_type(value: Any, expected: Any) -> Any:
        if expected is Any:
            return value
        if isinstance(expected, type):
            assert isinstance(value, expected)
        else:
            expected(value)
        return value


from typingkit.jax import Key, ScalarLike, TypedArray, enforce_types
from typingkit.jax import Scalar as AnyScalar

F32: TypeAlias = np.dtype[np.float32]
F16: TypeAlias = np.dtype[np.float16]
I32: TypeAlias = np.dtype[np.int32]
Bool: TypeAlias = np.dtype[np.bool]

Scalar: TypeAlias = TypedArray[tuple[()], F32]
Vector: TypeAlias = TypedArray[tuple[L[3]], F32]
Matrix: TypeAlias = TypedArray[tuple[L[2], L[3]], F32]
Mask: TypeAlias = TypedArray[tuple[L[2], L[3]], Bool]
Sizes: TypeAlias = TypedArray[tuple[int, int], F32]
SomeShape: TypeAlias = TypedArray[tuple[int, ...], F32]

scalar = TypedArray[tuple[()], F32](jnp.array(2.0))
vector = TypedArray[tuple[L[3]], F32](jnp.ones((3,)))
matrix = TypedArray[tuple[L[2], L[3]], F32](jnp.ones((2, 3)))
cube = TypedArray[tuple[L[2], L[3], L[4]], F32](jnp.ones((2, 3, 4)))
images = TypedArray[tuple[L[2], L[3], L[4], L[5]], F32](jnp.ones((2, 3, 4, 5)))
sizes = TypedArray[tuple[int, int], F32](jnp.ones((2, 3)))
column = TypedArray[tuple[L[2], L[1]], F32](jnp.ones((2, 1)))
counts = TypedArray[tuple[L[2], L[3]], I32](jnp.ones((2, 3), jnp.int32))
halves = TypedArray[tuple[L[2], L[3]], F16](jnp.ones((2, 3), jnp.float16))
plain = jnp.ones((2, 3))
weights = np.ones((3, 2), np.float32)
anything: TypedArray[Any, F32] = TypedArray(jnp.ones((2, 3)))


def test_arithmetic() -> None:
    assert_type(matrix + 1, Matrix)
    assert_type(1 + matrix, Matrix)
    assert_type(matrix * 2.5, Matrix)
    assert_type(1 - matrix, Matrix)
    assert_type(matrix / 2, Matrix)
    assert_type(1 / matrix, Matrix)
    assert_type(matrix // 2, Matrix)
    assert_type(matrix % 2, Matrix)
    assert_type(matrix**2, Matrix)
    assert_type(2**matrix, Matrix)
    assert_type(-matrix, Matrix)
    assert_type(+matrix, Matrix)
    assert_type(matrix + matrix, Matrix)
    assert_type(matrix * matrix / matrix, Matrix)
    assert_type(matrix * (matrix + 1) - matrix, Matrix)


def test_arithmetic_of_other_dtypes() -> None:
    assert_type(counts + 1, TypedArray[tuple[L[2], L[3]], I32])
    assert_type(counts * counts, TypedArray[tuple[L[2], L[3]], I32])
    # It depends on JAX's default dtype
    assert_type(counts * 0.5, TypedArray[tuple[L[2], L[3]], Any])
    assert_type(counts / 2, TypedArray[tuple[L[2], L[3]], Any])
    assert_type(counts / counts, TypedArray[tuple[L[2], L[3]], Any])
    assert_type(matrix + 1j, TypedArray[tuple[L[2], L[3]], Any])
    assert_type(matrix + halves, TypedArray[tuple[L[2], L[3]], Any])
    assert_type((matrix > 0) + (matrix > 0), TypedArray[tuple[L[2], L[3]], Any])


def test_scalars() -> None:
    assert_type(matrix / scalar, Matrix)
    assert_type(scalar * matrix, Matrix)
    assert_type(scalar + scalar, Scalar)
    assert_type(scalar + 1, Scalar)
    assert_type(matrix - matrix.mean(), Matrix)
    assert_type(counts * scalar, TypedArray[tuple[L[2], L[3]], Any])
    assert_type(matrix > scalar, Mask)
    assert_type(scalar < matrix, Mask)


def test_broadcasting() -> None:
    assert_type(matrix + vector, SomeShape)
    assert_type(vector + matrix, SomeShape)
    assert_type(matrix + column, Sizes)
    assert_type(sizes + matrix, Sizes)
    assert_type(sizes + sizes, Sizes)
    assert_type(matrix > vector, TypedArray[tuple[int, ...], Bool])


def test_plain_tensors() -> None:
    assert_type(matrix + plain, jax.Array)
    assert_type(plain + matrix, jax.Array)
    assert_type(matrix * weights.T, jax.Array)
    assert_type(matrix > plain, jax.Array)
    assert_type(matrix @ weights, jax.Array)
    assert_type(jnp.ones((3, 2)) @ matrix, jax.Array)
    assert_type(vector @ weights, jax.Array)
    assert_type(cube @ jnp.ones((4,)), jax.Array)


def test_unknown_shapes() -> None:
    a: TypedArray[tuple[L[7], L[7], L[7]], Any]
    if TYPE_CHECKING:  # Allowed only if the shape is still unknown
        a = anything + 1
        a = matrix + anything
        a = anything > 1
        a = anything.T
        a = anything @ matrix
        a = matrix @ anything
        a = anything.transpose()


def test_comparisons() -> None:
    assert_type(matrix > 0, Mask)
    assert_type(matrix == 0, Mask)
    assert_type(matrix != matrix, Mask)
    assert_type(matrix <= halves, Mask)
    assert_type(sizes >= matrix, TypedArray[tuple[int, int], Bool])


def test_bitwise() -> None:
    assert_type((matrix > 0) & (matrix < 1), Mask)
    assert_type((matrix > 0) | (matrix < 1), Mask)
    assert_type((matrix > 0) ^ (matrix < 1), Mask)
    assert_type((matrix > 0) & True, Mask)
    assert_type(~(matrix > 0), Mask)
    assert_type(counts & 1, TypedArray[tuple[L[2], L[3]], I32])


def test_matmul() -> None:
    assert_type(matrix @ matrix.T, TypedArray[tuple[L[2], L[2]], F32])
    assert_type(matrix @ vector, TypedArray[tuple[L[2]], F32])
    assert_type(vector @ matrix.T, TypedArray[tuple[L[2]], F32])
    assert_type(vector @ vector, Scalar)
    assert_type(sizes @ matrix.T, TypedArray[tuple[int, L[2]], F32])
    assert_type(matrix @ sizes.T, TypedArray[tuple[L[2], int], F32])


def test_matmul_of_batches() -> None:
    last = TypedArray[tuple[L[4]], F32](jnp.ones((4,)))
    right = TypedArray[tuple[L[4], L[5]], F32](jnp.ones((4, 5)))
    assert_type(cube @ last, TypedArray[tuple[L[2], L[3]], F32])
    assert_type(cube @ right, TypedArray[tuple[L[2], L[3], L[5]], F32])
    assert_type(cube @ cube.mT, TypedArray[tuple[L[2], L[3], L[3]], F32])
    assert_type(matrix @ cube, TypedArray[tuple[L[2], L[2], L[4]], F32])
    assert_type(sizes @ cube, TypedArray[tuple[L[2], int, L[4]], F32])
    assert_type(images @ images.mT, Any)


def test_matmul_reports_sizes_that_differ() -> None:
    # Type checkers have to report these, or they complain about the unused comment
    with pytest.raises(TypeError):
        matrix @ matrix  # type: ignore
    with pytest.raises(TypeError):
        matrix.T @ vector  # type: ignore
    with pytest.raises(TypeError):
        vector @ matrix  # type: ignore
    with pytest.raises(TypeError):
        cube @ vector  # type: ignore
    with pytest.raises(TypeError):
        cube @ cube  # type: ignore


def test_transposed() -> None:
    assert_type(vector.T, Vector)
    assert_type(matrix.T, TypedArray[tuple[L[3], L[2]], F32])
    assert_type(cube.T, TypedArray[tuple[L[4], L[3], L[2]], F32])
    assert_type(images.T, SomeShape)
    assert_type(matrix.mT, TypedArray[tuple[L[3], L[2]], F32])
    assert_type(cube.mT, TypedArray[tuple[L[2], L[4], L[3]], F32])
    assert_type(vector.transpose(), Vector)
    assert_type(matrix.transpose(), TypedArray[tuple[L[3], L[2]], F32])
    assert_type(cube.transpose(), TypedArray[tuple[L[4], L[3], L[2]], F32])
    assert_type(cube.transpose(1, 0, 2), SomeShape)


def test_reductions() -> None:
    assert_type(matrix.sum(), Scalar)
    assert_type(vector.sum(0), Scalar)
    assert_type(matrix.sum(0), Vector)
    assert_type(matrix.mean(axis=1), TypedArray[tuple[L[2]], F32])
    assert_type(matrix.std(axis=-1), TypedArray[tuple[L[2]], F32])
    assert_type(matrix.var(axis=0), Vector)
    assert_type(matrix.prod(axis=0), Vector)
    assert_type(matrix.max(axis=0), Vector)
    assert_type(cube.min(axis=0), TypedArray[tuple[L[3], L[4]], F32])
    assert_type(cube.sum(axis=1), TypedArray[tuple[L[2], L[4]], F32])
    assert_type(cube.sum(axis=-1), TypedArray[tuple[L[2], L[3]], F32])
    assert_type(counts.sum(axis=0), TypedArray[tuple[L[3]], np.dtype[Any]])
    assert_type(matrix.argmax(axis=1), TypedArray[tuple[L[2]], np.dtype[Any]])
    assert_type(counts.sum(), TypedArray[tuple[()], np.dtype[Any]])
    assert_type(matrix.argmin(), TypedArray[tuple[()], np.dtype[Any]])
    assert_type((matrix > 0).all(axis=0), TypedArray[tuple[L[3]], Bool])
    assert_type((matrix > 0).any(), TypedArray[tuple[()], Bool])


def test_reductions_that_keep_dimensions() -> None:
    assert_type(matrix.sum(axis=1, keepdims=True), TypedArray[tuple[L[2], L[1]], F32])
    assert_type(matrix.sum(0, keepdims=True), TypedArray[tuple[L[1], L[3]], F32])
    assert_type(
        cube.mean(axis=1, keepdims=True), TypedArray[tuple[L[2], L[1], L[4]], F32]
    )
    assert_type(matrix - matrix.mean(axis=0, keepdims=True), Sizes)


def test_other_reductions() -> None:
    assert_type(cube.sum(axis=(0, 1)), jax.Array)
    assert_type(matrix.sum(dtype=jnp.float16), jax.Array)
    assert_type(images.sum(axis=0), jax.Array)


def test_shapes() -> None:
    assert_type(matrix.reshape(3, 2), Sizes)
    assert_type(matrix.reshape(-1), TypedArray[tuple[int], F32])
    assert_type(matrix.reshape((3, 2)), jax.Array)
    assert_type(matrix.ravel(), TypedArray[tuple[int], F32])
    assert_type(matrix.flatten(), TypedArray[tuple[int], F32])
    assert matrix.shape == (2, 3)
    if TYPE_CHECKING:
        assert_type(matrix.shape, tuple[L[2], L[3]])
        assert_type(matrix.dtype, F32)


def test_methods_that_do_not_keep_the_shape() -> None:
    """JAX's own types say that they do."""
    assert_type(matrix[0], jax.Array)
    assert_type(list(matrix)[0], jax.Array)
    assert_type(matrix.repeat(2), jax.Array)
    assert_type(column.squeeze(), jax.Array)
    assert_type(matrix.swapaxes(0, 1), jax.Array)
    assert_type(matrix.take(jnp.array([0])), jax.Array)


def test_methods_that_keep_the_shape() -> None:
    assert_type(matrix.copy().round().block_until_ready(), Matrix)
    assert_type(abs(matrix).conj().real, Matrix)


def test_dtypes() -> None:
    assert_type(counts.astype(np.float32), Matrix)
    assert_type(counts.astype(np.dtype(np.float32)), Matrix)
    assert_type(counts.astype("float32"), TypedArray[tuple[L[2], L[3]], Any])
    assert_type(counts.astype(jnp.float32), TypedArray[tuple[L[2], L[3]], Any])


def test_typevars() -> None:
    @enforce_types
    def attention[Q: int, K: int, D: int, V: int](
        queries: TypedArray[tuple[Q, D], F32],
        keys: TypedArray[tuple[K, D], F32],
        values: TypedArray[tuple[K, V], F32],
    ) -> TypedArray[tuple[Q, V], F32]:
        scores = queries @ keys.T / keys.std()
        assert_shape: TypedArray[tuple[Q, K], F32] = scores
        return assert_shape @ values

    result = attention(matrix, matrix, column)
    assert_type(result, TypedArray[tuple[L[2], L[1]], F32])


def test_transformations_still_work() -> None:
    @jax.jit
    def f(x: jax.Array) -> jax.Array:
        x = TypedArray[tuple[L[3]], F32](x)
        return (x * 2) @ x

    assert jax.grad(f)(jnp.ones(3)).tolist() == [4, 4, 4]


def test_keys_and_scalars() -> None:
    @enforce_types
    def noise[N: int](
        key: Key[()], x: TypedArray[tuple[N], F32], by: ScalarLike
    ) -> Any:
        return x + by * jax.random.normal(key, x.shape)

    key = Key[()](jax.random.key(0))
    noise(key, TypedArray[tuple[L[3]], F32](jnp.ones(3)), 2.0)
    noise(key, TypedArray[tuple[L[3]], F32](jnp.ones(3)), AnyScalar(jnp.ones(())))
    assert_type(AnyScalar[F32](jnp.ones(())), Scalar)
    if TYPE_CHECKING:
        keys: Key[L[3]]
        noise(keys, TypedArray[tuple[L[3]], F32](jnp.ones(3)), 1)  # type: ignore
        noise(key, TypedArray[tuple[L[3]], F32](jnp.ones(3)), "a")  # type: ignore

"""
Static type tests
=======
What type checkers see for operations on arrays, against what NumPy returns.

Each ``assert_type`` is checked twice. Type checkers compare the type of the expression.
At runtime, typingkit checks the value against that same type.
"""
# tests/test_static_1.py

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from typingkit.numpy import TypedNDArray

if TYPE_CHECKING:
    from typing import assert_type
else:

    def assert_type(value: Any, expected: Any) -> Any:
        if expected is Any:
            return value
        assert isinstance(value, TypedNDArray)
        expected(value)
        return value


F64 = np.dtype[np.float64]

vector = TypedNDArray[tuple[Literal[3]], F64](np.ones(3))
matrix = TypedNDArray[tuple[Literal[2], Literal[3]], F64](np.ones((2, 3)))
cube = TypedNDArray[tuple[Literal[2], Literal[3], Literal[4]], F64](np.ones((2, 3, 4)))
sizes = TypedNDArray[tuple[int, int], F64](np.ones((2, 3)))
anything: TypedNDArray[Any, F64] = TypedNDArray(np.ones((2, 3)), np.float64)


def test_transposed() -> None:
    assert_type(vector.T, TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.T, TypedNDArray[tuple[Literal[3], Literal[2]], F64])
    assert_type(matrix.T.T, TypedNDArray[tuple[Literal[2], Literal[3]], F64])
    assert_type(cube.T, TypedNDArray[tuple[Literal[4], Literal[3], Literal[2]], F64])
    assert_type(sizes.T, TypedNDArray[tuple[int, int], F64])


def test_matrix_transposed() -> None:
    assert_type(matrix.mT, TypedNDArray[tuple[Literal[3], Literal[2]], F64])
    assert_type(cube.mT, TypedNDArray[tuple[Literal[2], Literal[4], Literal[3]], F64])


def test_transpose() -> None:
    assert_type(vector.transpose(), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.transpose(), TypedNDArray[tuple[Literal[3], Literal[2]], F64])
    assert_type(
        cube.transpose(), TypedNDArray[tuple[Literal[4], Literal[3], Literal[2]], F64]
    )
    assert_type(cube.transpose(1, 0, 2), TypedNDArray[tuple[Any, ...], F64])
    assert_type(cube.transpose((1, 0, 2)), TypedNDArray[tuple[Any, ...], F64])


def test_unknown_shape_is_not_guessed() -> None:
    a: TypedNDArray[tuple[Literal[7], Literal[7], Literal[7]], F64]
    if TYPE_CHECKING:
        a = anything.T  # Allowed only if the shape is still unknown
        a = anything.mT
        a = anything.transpose()


def test_typevars() -> None:
    def f[M: int, N: int](
        a: TypedNDArray[tuple[M, N], F64],
    ) -> TypedNDArray[tuple[N, M], F64]:
        return a.T

    assert f(matrix).shape == (3, 2)

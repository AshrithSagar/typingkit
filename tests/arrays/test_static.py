"""
Static type tests
=======
What type checkers see for operations on arrays, against what NumPy returns.

Each ``assert_type`` is checked twice. Type checkers compare the type of the expression.
At runtime, typingkit checks the value against that same type.
"""
# tests/arrays/test_static.py

# mypy: warn-unused-ignores
# pyright: reportUnnecessaryTypeIgnoreComment = true, reportUnusedExpression = false
# pyright: reportUnusedVariable = false

import asyncio
from typing import TYPE_CHECKING, Any, Literal, TypeAlias
from typing import Literal as L

import numpy as np
import pytest

from typingkit.checkers import Rules
from typingkit.core import check_type, enforce_types, fits_type
from typingkit.numpy import TypedNDArray
from typingkit.numpy.dims import Broadcast
from typingkit.values import Positive, Probability

if TYPE_CHECKING:
    from typing import assert_type
else:

    def assert_type(value: Any, expected: Any) -> Any:
        if expected is Any:
            return value
        if isinstance(expected, type):
            assert type(value) is expected
            return value
        assert isinstance(value, TypedNDArray)
        expected(value)
        return value


F32: TypeAlias = np.dtype[np.float32]
F64: TypeAlias = np.dtype[np.float64]
I64: TypeAlias = np.dtype[np.int64]
Bool: TypeAlias = np.dtype[np.bool]
Index: TypeAlias = np.dtype[np.intp]

Matrix: TypeAlias = TypedNDArray[tuple[Literal[2], Literal[3]], F64]
Counts: TypeAlias = TypedNDArray[tuple[Literal[2], Literal[3]], I64]
Mask: TypeAlias = TypedNDArray[tuple[Literal[2], Literal[3]], Bool]

vector = TypedNDArray[tuple[Literal[3]], F64](np.ones(3))
matrix = TypedNDArray[tuple[Literal[2], Literal[3]], F64](np.ones((2, 3)))
cube = TypedNDArray[tuple[Literal[2], Literal[3], Literal[4]], F64](np.ones((2, 3, 4)))
sizes = TypedNDArray[tuple[int, int], F64](np.ones((2, 3)))
column = TypedNDArray[tuple[Literal[2], Literal[1]], F64](np.ones((2, 1)))
counts = TypedNDArray[tuple[Literal[2], Literal[3]], I64](np.ones((2, 3), np.int64))
mask: Mask = TypedNDArray[tuple[Literal[2], Literal[3]], Bool](np.ones((2, 3), np.bool))
singles = TypedNDArray[tuple[Literal[3]], F32](np.ones(3, np.float32))
plain: np.ndarray[tuple[Any, ...], F64] = np.ones((5, 2, 3))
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
    assert_type(cube.transpose(1, 0, 2), TypedNDArray[tuple[int, ...], F64])
    assert_type(cube.transpose((1, 0, 2)), TypedNDArray[tuple[int, ...], F64])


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


def test_arithmetic_with_a_number() -> None:
    assert_type(matrix + 1, Matrix)
    assert_type(matrix - 1.5, Matrix)
    assert_type(matrix * 2, Matrix)
    assert_type(matrix / 2, Matrix)
    assert_type(matrix // 2.0, Matrix)
    assert_type(matrix % 2, Matrix)
    assert_type(matrix**2, Matrix)
    assert_type(1 + matrix, Matrix)
    assert_type(1.5 - matrix, Matrix)
    assert_type(2 * matrix, Matrix)
    assert_type(2 / matrix, Matrix)
    assert_type(2 // matrix, Matrix)
    assert_type(2 % matrix, Matrix)
    assert_type(2**matrix, Matrix)
    assert_type(singles * 2.5, TypedNDArray[tuple[Literal[3]], F32])
    assert_type(
        matrix * np.float32(2), TypedNDArray[tuple[Literal[2], Literal[3]], Any]
    )
    assert_type(matrix * 1j, TypedNDArray[tuple[Literal[2], Literal[3]], Any])


def test_arithmetic_with_integers() -> None:
    assert_type(counts + 1, Counts)
    assert_type(counts // 2, Counts)
    assert_type(counts**2, Counts)
    assert_type(counts + counts, Counts)
    assert_type(counts * 1.5, Matrix)
    assert_type(counts / 2, Matrix)
    assert_type(counts / counts, TypedNDArray[tuple[Literal[2], Literal[3]], Any])
    assert_type(mask + 1, TypedNDArray[tuple[Literal[2], Literal[3]], Any])


def test_arithmetic_with_an_array() -> None:
    assert_type(matrix + matrix, Matrix)
    assert_type(matrix - matrix, Matrix)
    assert_type(matrix * matrix, Matrix)
    assert_type(matrix / matrix, Matrix)
    assert_type(matrix + matrix * 2 - matrix / 3, Matrix)
    assert_type(matrix * counts, TypedNDArray[tuple[Literal[2], Literal[3]], Any])


def test_broadcasting() -> None:
    assert_type(matrix * column, TypedNDArray[tuple[int, int], F64])
    assert_type(column * matrix, TypedNDArray[tuple[int, int], F64])
    assert_type(column * column.T, TypedNDArray[tuple[int, int], F64])
    assert_type(counts * column, TypedNDArray[tuple[int, int], Any])
    assert_type(matrix / column, TypedNDArray[tuple[int, int], F64])
    assert_type(matrix * vector, TypedNDArray[tuple[int, ...], F64])
    assert_type(vector * matrix, TypedNDArray[tuple[int, ...], F64])
    assert_type(matrix + [1, 2, 3], TypedNDArray[tuple[int, ...], Any])


def test_nested_expressions() -> None:
    # Broadcasting inside of another expression must not take on the shape around it
    assert_type(column + (column * column.T), TypedNDArray[tuple[int, int], F64])
    assert_type((column * column.T) + column, TypedNDArray[tuple[int, int], F64])
    assert_type(column + (column * vector), TypedNDArray[tuple[int, ...], F64])
    assert_type(column == (column * vector), TypedNDArray[tuple[int, ...], Bool])
    assert_type(column / (column.T + column), TypedNDArray[tuple[int, int], F64])
    assert_type(matrix + (matrix * 2), Matrix)
    assert_type(matrix * (matrix.T.T + matrix), Matrix)


def test_comparisons() -> None:
    assert_type(matrix == 1, Mask)
    assert_type(matrix != 1, Mask)
    assert_type(matrix < 1.5, Mask)
    assert_type(matrix <= 1.5, Mask)
    assert_type(matrix > matrix, Mask)
    assert_type(matrix >= matrix, Mask)
    assert_type(1 < matrix, Mask)
    assert_type(matrix == counts, Mask)
    assert_type(matrix == column, TypedNDArray[tuple[int, int], Bool])
    assert_type(matrix == vector, TypedNDArray[tuple[int, ...], Bool])


def test_bitwise() -> None:
    assert_type(mask & mask, Mask)
    assert_type((matrix > 0) & (matrix < 1), Mask)
    assert_type((matrix > 0) | (counts == 1), Mask)
    assert_type(mask ^ True, Mask)
    assert_type(True & mask, Mask)
    assert_type(~mask, Mask)
    assert_type(counts & 1, TypedNDArray[tuple[Literal[2], Literal[3]], I64])
    assert_type(counts & mask, TypedNDArray[tuple[Literal[2], Literal[3]], Any])


def test_matmul() -> None:
    assert_type(matrix @ matrix.T, TypedNDArray[tuple[Literal[2], Literal[2]], F64])
    assert_type(matrix.T @ matrix, TypedNDArray[tuple[Literal[3], Literal[3]], F64])
    assert_type(matrix @ vector, TypedNDArray[tuple[Literal[2]], F64])
    assert_type(vector @ matrix.T, TypedNDArray[tuple[Literal[2]], F64])
    assert_type(matrix @ matrix.T @ matrix, Matrix)
    assert_type(vector @ vector, np.float64)
    assert_type(vector @ singles, Any)
    assert_type(matrix @ singles, TypedNDArray[tuple[Literal[2]], Any])
    assert_type(sizes @ sizes.T, TypedNDArray[tuple[int, int], F64])
    assert_type(matrix @ sizes.T, TypedNDArray[tuple[Literal[2], int], F64])
    assert_type(sizes @ matrix.T, TypedNDArray[tuple[int, Literal[2]], F64])
    assert_type(sizes @ vector, TypedNDArray[tuple[int], F64])
    assert_type(vector @ sizes.T, TypedNDArray[tuple[int], F64])
    assert_type(matrix @ (vector * 1 + sizes).T, Any)
    assert_type(matrix @ np.ones((5, 4, 3, 2)), Any)
    assert_type(matrix @ [1, 2, 3], Any)
    assert_type([1, 2] @ matrix, Any)


def test_matmul_reports_sizes_that_differ() -> None:
    # Type checkers have to report these, or they complain about the unused comment
    with pytest.raises(ValueError):
        matrix @ matrix  # type: ignore
    with pytest.raises(ValueError):
        matrix.T @ vector  # type: ignore
    with pytest.raises(ValueError):
        vector @ matrix  # type: ignore
    with pytest.raises(ValueError):
        vector @ column  # type: ignore


def test_matmul_of_batches() -> None:
    last = TypedNDArray[tuple[L[4]], F64](np.ones(4))
    right = TypedNDArray[tuple[L[4], L[5]], F64](np.ones((4, 5)))
    left = TypedNDArray[tuple[L[6], L[3]], F64](np.ones((6, 3)))
    other = TypedNDArray[tuple[L[1], L[4], L[5]], F64](np.ones((1, 4, 5)))
    cubes = TypedNDArray[tuple[int, int, int], F64](np.ones((2, 3, 4)))
    thirds = TypedNDArray[tuple[L[2], L[3], L[4]], F32](np.ones((2, 3, 4), np.float32))

    assert_type(cube @ last, TypedNDArray[tuple[L[2], L[3]], F64])
    assert_type(cube @ right, TypedNDArray[tuple[L[2], L[3], L[5]], F64])
    assert_type(cube @ cube.mT, TypedNDArray[tuple[L[2], L[3], L[3]], F64])
    assert_type(cube @ other, TypedNDArray[tuple[int, L[3], L[5]], F64])
    assert_type(left @ cube, TypedNDArray[tuple[L[2], L[6], L[4]], F64])
    assert_type(vector @ cube, TypedNDArray[tuple[L[2], L[4]], F64])
    assert_type(cube @ thirds.mT, TypedNDArray[tuple[L[2], L[3], L[3]], Any])

    assert_type(cubes @ last, TypedNDArray[tuple[int, int], F64])
    assert_type(cubes @ cube.mT, TypedNDArray[tuple[int, int, L[3]], F64])
    assert_type(cube @ cubes.mT, TypedNDArray[tuple[int, L[3], int], F64])
    assert_type(left @ cubes, TypedNDArray[tuple[int, L[6], int], F64])
    assert_type(vector @ cubes, TypedNDArray[tuple[int, int], F64])

    with pytest.raises(ValueError):
        cube @ cube  # type: ignore
    with pytest.raises(ValueError):
        cube @ vector  # type: ignore
    with pytest.raises(ValueError):
        matrix @ cube.mT  # type: ignore
    with pytest.raises(ValueError):
        last @ cube  # type: ignore


def test_matmul_of_typevars() -> None:
    def f[M: int, N: int, K: int](
        a: TypedNDArray[tuple[M, K], F64], b: TypedNDArray[tuple[K, N], F64]
    ) -> TypedNDArray[tuple[M, N], F64]:
        return a @ b

    assert f(matrix, matrix.T).shape == (2, 2)


def test_reductions_of_a_matrix() -> None:
    assert_type(matrix.sum(axis=0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.sum(axis=1), TypedNDArray[tuple[Literal[2]], F64])
    assert_type(matrix.mean(0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.mean(axis=-1), TypedNDArray[tuple[Literal[2]], F64])
    assert_type(matrix.std(axis=-2), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.var(axis=0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.prod(axis=0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(matrix.max(axis=0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(counts.min(axis=1), TypedNDArray[tuple[Literal[2]], I64])
    assert_type(counts.sum(axis=0), TypedNDArray[tuple[Literal[3]], np.dtype[Any]])
    assert_type(matrix.argmax(axis=1), TypedNDArray[tuple[Literal[2]], Index])
    assert_type(matrix.argmin(axis=0), TypedNDArray[tuple[Literal[3]], Index])
    assert_type((matrix > 0).all(axis=0), TypedNDArray[tuple[Literal[3]], Bool])
    assert_type((matrix > 0).any(axis=1), TypedNDArray[tuple[Literal[2]], Bool])


def test_reductions_that_keep_dimensions() -> None:
    assert_type(
        matrix.sum(axis=0, keepdims=True),
        TypedNDArray[tuple[Literal[1], Literal[3]], F64],
    )
    assert_type(
        matrix.max(axis=1, keepdims=True),
        TypedNDArray[tuple[Literal[2], Literal[1]], F64],
    )
    assert_type(
        matrix - matrix.mean(axis=0, keepdims=True), TypedNDArray[tuple[int, int], F64]
    )


def test_reductions_of_a_cube() -> None:
    assert_type(cube.sum(axis=0), TypedNDArray[tuple[Literal[3], Literal[4]], F64])
    assert_type(cube.sum(axis=1), TypedNDArray[tuple[Literal[2], Literal[4]], F64])
    assert_type(cube.sum(axis=2), TypedNDArray[tuple[Literal[2], Literal[3]], F64])
    assert_type(cube.sum(axis=-1), TypedNDArray[tuple[Literal[2], Literal[3]], F64])
    assert_type(
        cube.sum(axis=1, keepdims=True),
        TypedNDArray[tuple[Literal[2], Literal[1], Literal[4]], F64],
    )


def test_reductions_to_a_scalar() -> None:
    assert_type(matrix.sum(), np.float64)
    assert_type(matrix.mean(axis=None), np.float64)
    assert_type(vector.max(), np.float64)
    assert_type(vector.sum(axis=0), np.float64)
    assert_type(cube.std(), np.float64)
    assert_type(singles.sum(), np.float32)
    assert_type(counts.max(), np.int64)
    assert_type(matrix.argmax(), np.intp)
    assert_type((matrix > 0).all(), np.bool)
    assert_type((matrix * vector).sum(), np.float64)
    assert_type(vector.sum(keepdims=True), TypedNDArray[tuple[Literal[1]], F64])


def test_other_reductions() -> None:
    assert_type(counts.sum(), Any)
    assert_type(cube.sum(axis=(0, 1)), Any)
    assert_type(matrix.sum(keepdims=True), Any)
    assert_type(matrix.sum(axis=0, dtype=np.float32), Any)
    assert_type((matrix * vector).sum(axis=0), Any)


def test_in_place() -> None:
    a = matrix.copy()
    a += 1
    a *= a
    assert_type(a, TypedNDArray[tuple[Literal[2], Literal[3]], F64])


def test_unknown_shapes_in_operators() -> None:
    # The plain array has 3 dimensions, which its type doesn't say
    assert (matrix + plain).shape == (matrix < plain).shape == (5, 2, 3)
    a: TypedNDArray[tuple[L[7], L[7], L[7]], Any]
    if TYPE_CHECKING:  # Allowed only if the shape is still unknown
        a = matrix + plain
        a = matrix / plain
        a = matrix < plain
        a = anything + matrix
        a = matrix + anything
        a = anything / 2


def test_typevars_in_operators() -> None:
    def f[M: int, N: int](
        a: TypedNDArray[tuple[M, N], F64], b: TypedNDArray[tuple[M, N], F64]
    ) -> TypedNDArray[tuple[N, M], F64]:
        return ((a + b) * 2 - a / 3).T

    assert f(matrix, matrix).shape == (3, 2)


@enforce_types
def scaled(a: Matrix, by: float = 1.0, *, name: str = "") -> Matrix:
    return matrix


@enforce_types(checker=None)
def column_of(a: Matrix, index: int) -> TypedNDArray[tuple[Literal[3]], F64]:
    return vector


@enforce_types
async def later(a: Matrix) -> Matrix:
    return a


@enforce_types(checker="builtin", rules=Rules(int_as_float=True))
async def later_too(a: Matrix) -> Matrix:
    return a


@enforce_types
def same[N: int](a: TypedNDArray[tuple[N], F64]) -> TypedNDArray[tuple[N], F64]:
    return a


@enforce_types(checker="builtin")
def same_too[N: int](a: TypedNDArray[tuple[N], F64]) -> TypedNDArray[tuple[N], F64]:
    return a


# Without enforce_types, as ty doesn't know a TypeVarTuple in what is decorated yet
def total[*Batch, N: int](
    a: TypedNDArray[tuple[*Batch, N], F64],
) -> TypedNDArray[tuple[*Batch], F64]:
    assert_type(a + 1, TypedNDArray[tuple[*Batch, N], F64])
    assert_type(a.copy(), TypedNDArray[tuple[*Batch, N], F64])
    a = -a * a
    result: TypedNDArray[tuple[*Batch], F64] = a.sum(axis=-1)
    return result


AnyBatch: TypeAlias = TypedNDArray[tuple[*tuple[int, ...], Literal[3]], F64]


def test_batch_dimensions() -> None:
    assert_type(total(cube), TypedNDArray[tuple[Literal[2], Literal[3]], F64])
    assert_type(total(matrix), TypedNDArray[tuple[Literal[2]], F64])
    batches: list[AnyBatch] = [vector, matrix]
    assert len(batches) == 2
    if TYPE_CHECKING:
        wrong: AnyBatch = column  # type: ignore


# As above, for ty
def scaled_by[*Batch, N: int](
    a: TypedNDArray[tuple[*Batch, N], F64],
    scale: TypedNDArray[tuple[*Broadcast[*Batch], N | Literal[1]], F64],
) -> TypedNDArray[tuple[*Batch, N], F64]:
    result: TypedNDArray[tuple[*Batch, N], F64] = TypedNDArray(np.multiply(a, scale))
    return result


def pick[N: int](
    a: TypedNDArray[tuple[N | Literal[1]], F64],
    b: TypedNDArray[tuple[N], F64],
) -> TypedNDArray[tuple[N], F64]:
    return b if a.size == 1 else b


def test_broadcast_annotations() -> None:
    assert_type(scaled_by(matrix, column), Matrix)
    assert_type(scaled_by(matrix, vector), Matrix)
    single = TypedNDArray[tuple[Literal[1]], F64](np.ones(1))
    assert_type(pick(single, vector), TypedNDArray[tuple[Literal[3]], F64])


class Scaler:
    @enforce_types
    def scale(self, a: Matrix) -> Matrix:
        return a

    @enforce_types()
    def name(self) -> str:
        return "a"


def test_enforce_types_keeps_the_signature() -> None:
    assert_type(scaled(matrix, 2.0, name="a"), Matrix)
    assert_type(column_of(matrix, index=0), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(same(vector), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(same_too(vector), TypedNDArray[tuple[Literal[3]], F64])
    assert_type(Scaler().scale(matrix), Matrix)
    assert_type(Scaler().name(), str)

    async def results() -> None:
        assert_type(await later(matrix), Matrix)
        assert_type(await later_too(matrix), Matrix)

    asyncio.run(results())
    if TYPE_CHECKING:
        scaled(vector)  # type: ignore
        scaled(matrix, 2.0, "a")  # type: ignore
        column_of(matrix)  # type: ignore
        column_of(matrix, "a")  # type: ignore
        Scaler().scale(vector)  # type: ignore


def test_checks_inside_functions() -> None:
    value: Any = np.ones((2, 3))
    assert_type(check_type(TypedNDArray(value), Matrix), Matrix)
    number: object = 3
    if fits_type(number, int | None):
        assert_type(number, int | None) if TYPE_CHECKING else None
    assert not fits_type(value, TypedNDArray[tuple[Literal[4]]])


def test_values() -> None:
    @enforce_types
    def f(rate: Positive, count: Positive[int], share: Probability | None) -> None:
        assert_type(rate, float)
        assert_type(count, int)

    f(1.0, 1, None)
    with pytest.raises(TypeError):
        f("a", 1, 0.5)  # type: ignore
    with pytest.raises(TypeError):
        f(1.0, 1.5, 0.5)  # type: ignore

"""
Static type tests of PyTorch
=======
What type checkers see for operations on tensors, against what PyTorch returns. Like
``tests/arrays/test_static.py``, but type checkers need PyTorch to be installed for it.
"""
# tests/other_libraries/test_torch_static.py

# mypy: warn-unused-ignores
# pyright: reportUnnecessaryTypeIgnoreComment = true, reportUnusedExpression = false
# pyright: reportUnusedVariable = false
# The types of PyTorch are partly unknown
# pyright: reportUnknownMemberType = false

from typing import TYPE_CHECKING, Any, TypeAlias
from typing import Literal as L

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import assert_type

    import torch
else:
    torch = pytest.importorskip("torch")

    def assert_type(value: Any, expected: Any) -> Any:
        if expected is Any:
            return value
        if isinstance(expected, type):
            assert type(value) is expected
        else:
            expected(value)
        return value


from typingkit.torch import TypedTensor, enforce_shapes

F32: TypeAlias = np.dtype[np.float32]
F64: TypeAlias = np.dtype[np.float64]
I64: TypeAlias = np.dtype[np.int64]
Bool: TypeAlias = np.dtype[np.bool]

Scalar: TypeAlias = TypedTensor[tuple[()], F32]
Vector: TypeAlias = TypedTensor[tuple[L[3]], F32]
Matrix: TypeAlias = TypedTensor[tuple[L[2], L[3]], F32]
Mask: TypeAlias = TypedTensor[tuple[L[2], L[3]], Bool]
Sizes: TypeAlias = TypedTensor[tuple[int, int], F32]
SomeShape: TypeAlias = TypedTensor[tuple[int, ...], F32]

scalar = TypedTensor[tuple[()], F32](torch.tensor(2.0))
vector = TypedTensor[tuple[L[3]], F32](torch.ones(3))
matrix = TypedTensor[tuple[L[2], L[3]], F32](torch.ones(2, 3))
cube = TypedTensor[tuple[L[2], L[3], L[4]], F32](torch.ones(2, 3, 4))
images = TypedTensor[tuple[L[2], L[3], L[4], L[5]], F32](torch.ones(2, 3, 4, 5))
sizes = TypedTensor[tuple[int, int], F32](torch.ones(2, 3))
column = TypedTensor[tuple[L[2], L[1]], F32](torch.ones(2, 1))
counts = TypedTensor[tuple[L[2], L[3]], I64](torch.ones(2, 3, dtype=torch.int64))
doubles = TypedTensor[tuple[L[2], L[3]], F64](torch.ones(2, 3, dtype=torch.float64))
plain = torch.ones(2, 3)
weights = torch.nn.Parameter(torch.ones(3, 2))
anything: TypedTensor[Any, F32] = TypedTensor(torch.ones(2, 3))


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
    assert_type(counts + 1, TypedTensor[tuple[L[2], L[3]], I64])
    assert_type(counts * counts, TypedTensor[tuple[L[2], L[3]], I64])
    # It depends on PyTorch's default dtype
    assert_type(counts * 0.5, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(counts / 2, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(counts / counts, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(matrix + 1j, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(matrix + doubles, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type((matrix > 0) + (matrix > 0), TypedTensor[tuple[L[2], L[3]], Any])


def test_scalars() -> None:
    assert_type(matrix / scalar, Matrix)
    assert_type(scalar * matrix, Matrix)
    assert_type(scalar + scalar, Scalar)
    assert_type(scalar + 1, Scalar)
    assert_type(matrix - matrix.mean(), Matrix)
    assert_type(counts * scalar, TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(matrix > scalar, Mask)
    assert_type(scalar < matrix, Mask)


def test_broadcasting() -> None:
    assert_type(matrix + vector, SomeShape)
    assert_type(vector + matrix, SomeShape)
    assert_type(matrix + column, Sizes)
    assert_type(sizes + matrix, Sizes)
    assert_type(sizes + sizes, Sizes)
    assert_type(matrix > vector, TypedTensor[tuple[int, ...], Bool])


def test_plain_tensors() -> None:
    assert_type(matrix + plain, torch.Tensor)
    assert_type(plain + matrix, torch.Tensor)
    assert_type(matrix * weights.T, torch.Tensor)
    assert_type(matrix > plain, torch.Tensor)
    assert_type(matrix @ weights, torch.Tensor)
    assert_type(weights @ matrix, torch.Tensor)
    assert_type(vector @ weights, torch.Tensor)
    assert_type(cube @ torch.ones(4), torch.Tensor)


def test_unknown_shapes() -> None:
    a: TypedTensor[tuple[L[7], L[7], L[7]], Any]
    if TYPE_CHECKING:  # Allowed only if the shape is still unknown
        a = anything + 1
        a = matrix + anything
        a = anything > 1
        a = anything.T
        a = anything @ matrix
        a = matrix @ anything
        a = anything.transpose(0, 1)


def test_comparisons() -> None:
    assert_type(matrix > 0, Mask)
    assert_type(matrix == 0, Mask)
    assert_type(matrix != matrix, Mask)
    assert_type(matrix <= doubles, Mask)
    assert_type(sizes >= matrix, TypedTensor[tuple[int, int], Bool])


def test_bitwise() -> None:
    assert_type((matrix > 0) & (matrix < 1), Mask)
    assert_type((matrix > 0) | (matrix < 1), Mask)
    assert_type((matrix > 0) ^ (matrix < 1), Mask)
    assert_type((matrix > 0) & True, Mask)
    assert_type(~(matrix > 0), Mask)
    assert_type(counts & 1, TypedTensor[tuple[L[2], L[3]], I64])


def test_matmul() -> None:
    assert_type(matrix @ matrix.T, TypedTensor[tuple[L[2], L[2]], F32])
    assert_type(matrix @ vector, TypedTensor[tuple[L[2]], F32])
    assert_type(vector @ matrix.T, TypedTensor[tuple[L[2]], F32])
    assert_type(vector @ vector, Scalar)
    assert_type(sizes @ matrix.T, TypedTensor[tuple[int, L[2]], F32])
    assert_type(matrix @ sizes.T, TypedTensor[tuple[L[2], int], F32])
    assert_type(matrix.matmul(matrix.T), TypedTensor[tuple[L[2], L[2]], F32])
    assert_type(matrix.mm(matrix.T), TypedTensor[tuple[L[2], L[2]], F32])
    assert_type(matrix.mv(vector), TypedTensor[tuple[L[2]], F32])
    assert_type(vector.dot(vector), Scalar)


def test_matmul_of_batches() -> None:
    last = TypedTensor[tuple[L[4]], F32](torch.ones(4))
    right = TypedTensor[tuple[L[4], L[5]], F32](torch.ones(4, 5))
    assert_type(cube @ last, TypedTensor[tuple[L[2], L[3]], F32])
    assert_type(cube @ right, TypedTensor[tuple[L[2], L[3], L[5]], F32])
    assert_type(cube @ cube.mT, TypedTensor[tuple[L[2], L[3], L[3]], F32])
    assert_type(cube.bmm(cube.mT), TypedTensor[tuple[L[2], L[3], L[3]], F32])
    assert_type(matrix @ cube, TypedTensor[tuple[L[2], L[2], L[4]], F32])
    assert_type(sizes @ cube, TypedTensor[tuple[L[2], int, L[4]], F32])
    assert_type(images @ images.mT, Any)


def test_matmul_reports_sizes_that_differ() -> None:
    # Type checkers have to report these, or they complain about the unused comment
    with pytest.raises(RuntimeError):
        matrix @ matrix  # type: ignore
    with pytest.raises(RuntimeError):
        matrix.T @ vector  # type: ignore
    with pytest.raises(RuntimeError):
        vector @ matrix  # type: ignore
    with pytest.raises(RuntimeError):
        cube @ vector  # type: ignore
    with pytest.raises(RuntimeError):
        cube @ cube  # type: ignore


def test_transposed() -> None:
    assert_type(matrix.T, TypedTensor[tuple[L[3], L[2]], F32])
    assert_type(matrix.t(), TypedTensor[tuple[L[3], L[2]], F32])
    assert_type(matrix.mT, TypedTensor[tuple[L[3], L[2]], F32])
    assert_type(cube.mT, TypedTensor[tuple[L[2], L[4], L[3]], F32])
    assert_type(images.mT, SomeShape)
    assert_type(matrix.transpose(0, 1), TypedTensor[tuple[L[3], L[2]], F32])
    assert_type(matrix.transpose(-1, -2), TypedTensor[tuple[L[3], L[2]], F32])
    assert_type(cube.transpose(1, 2), TypedTensor[tuple[L[2], L[4], L[3]], F32])
    assert_type(cube.transpose(-1, -2), TypedTensor[tuple[L[2], L[4], L[3]], F32])
    assert_type(cube.transpose(0, 1), TypedTensor[tuple[L[3], L[2], L[4]], F32])
    assert_type(cube.transpose(0, 2), SomeShape)


def test_reductions() -> None:
    assert_type(matrix.sum(), Scalar)
    assert_type(vector.sum(0), Scalar)
    assert_type(matrix.sum(0), Vector)
    assert_type(matrix.mean(dim=1), TypedTensor[tuple[L[2]], F32])
    assert_type(matrix.std(dim=-1), TypedTensor[tuple[L[2]], F32])
    assert_type(matrix.var(dim=0), Vector)
    assert_type(matrix.prod(dim=0), Vector)
    assert_type(matrix.amax(dim=0), Vector)
    assert_type(cube.sum(dim=1), TypedTensor[tuple[L[2], L[4]], F32])
    assert_type(cube.sum(dim=-1), TypedTensor[tuple[L[2], L[3]], F32])
    assert_type(cube.amin(dim=0), TypedTensor[tuple[L[3], L[4]], F32])
    assert_type(counts.sum(dim=0), TypedTensor[tuple[L[3]], np.dtype[Any]])
    assert_type(matrix.argmax(dim=1), TypedTensor[tuple[L[2]], I64])
    assert_type(counts.sum(), TypedTensor[tuple[()], np.dtype[Any]])
    assert_type(matrix.argmin(), TypedTensor[tuple[()], I64])
    assert_type((matrix > 0).all(dim=0), TypedTensor[tuple[L[3]], Bool])
    assert_type((matrix > 0).any(), TypedTensor[tuple[()], Bool])


def test_reductions_that_keep_dimensions() -> None:
    assert_type(matrix.sum(dim=1, keepdim=True), TypedTensor[tuple[L[2], L[1]], F32])
    assert_type(matrix.sum(0, keepdim=True), TypedTensor[tuple[L[1], L[3]], F32])
    assert_type(
        cube.mean(dim=1, keepdim=True), TypedTensor[tuple[L[2], L[1], L[4]], F32]
    )
    assert_type(matrix - matrix.mean(dim=0, keepdim=True), Sizes)


def test_other_reductions() -> None:
    assert_type(cube.sum(dim=(0, 1)), torch.Tensor)
    assert_type(matrix.sum(dtype=torch.float64), torch.Tensor)
    assert_type(images.sum(dim=0), torch.Tensor)


def test_max_and_min() -> None:
    assert_type(matrix.max(), Scalar)
    assert_type(matrix.max(dim=0).values, Vector)
    assert_type(matrix.max(dim=0).indices, TypedTensor[tuple[L[3]], I64])
    assert_type(matrix.min(1, keepdim=True)[0], TypedTensor[tuple[L[2], L[1]], F32])
    assert_type(vector.max(0).values, Scalar)
    assert_type(cube.median(dim=-1).values, TypedTensor[tuple[L[2], L[3]], F32])
    values, indices = cube.max(dim=2)
    assert_type(values, TypedTensor[tuple[L[2], L[3]], F32])
    assert_type(indices, TypedTensor[tuple[L[2], L[3]], I64])
    assert_type(images.max(dim=0).values, SomeShape)
    assert_type(matrix.max(plain), torch.Tensor)
    assert_type(matrix.max(matrix), torch.Tensor)


def test_shapes() -> None:
    assert_type(matrix.reshape(3, 2), Sizes)
    assert_type(matrix.view(-1), TypedTensor[tuple[int], F32])
    assert_type(matrix.view(1, 2, 3), TypedTensor[tuple[int, int, int], F32])
    assert_type(matrix.reshape((3, 2)), torch.Tensor)
    assert_type(matrix.view(torch.int32), torch.Tensor)
    assert_type(vector.unsqueeze(0), TypedTensor[tuple[L[1], L[3]], F32])
    assert_type(vector.unsqueeze(-1), TypedTensor[tuple[L[3], L[1]], F32])
    assert_type(matrix.unsqueeze(0), TypedTensor[tuple[L[1], L[2], L[3]], F32])
    assert_type(matrix.unsqueeze(1), TypedTensor[tuple[L[2], L[1], L[3]], F32])
    assert_type(matrix.unsqueeze(-1), TypedTensor[tuple[L[2], L[3], L[1]], F32])
    assert_type(cube.unsqueeze(0), SomeShape)


def test_methods_that_keep_the_shape() -> None:
    assert_type(matrix.clone().detach().contiguous().cpu(), Matrix)
    assert_type(matrix.clone().requires_grad_(), Matrix)
    assert_type(matrix.clone().zero_(), Matrix)
    assert_type(matrix.clone().fill_(3), Matrix)
    assert_type(matrix.relu().clamp(min=0).round().floor().ceil().trunc(), Matrix)
    assert_type(matrix.sign().square().tril().triu(), Matrix)
    assert_type(matrix.flip(0).roll(1, 0), Matrix)
    assert_type(matrix.exp().log().sqrt().rsqrt(), Matrix)
    assert_type(matrix.exp2().expm1().log1p().log2().log10(), Matrix)
    assert_type(matrix.sin().cos().tan().sinh().cosh().tanh().sigmoid(), Matrix)
    assert_type(matrix.softmax(dim=1), Matrix)
    assert_type(matrix.log_softmax(-1), Matrix)
    assert_type(counts.exp(), TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(matrix.isnan() | matrix.isinf(), Mask)
    assert_type(matrix.isfinite().logical_not(), Mask)


def test_dtypes() -> None:
    assert_type(counts.float(), Matrix)
    assert_type(matrix.double(), TypedTensor[tuple[L[2], L[3]], F64])
    assert_type(matrix.long(), TypedTensor[tuple[L[2], L[3]], I64])
    assert_type(matrix.bool(), Mask)
    assert_type(matrix.half(), TypedTensor[tuple[L[2], L[3]], np.dtype[np.float16]])
    assert_type(
        matrix.int().short(), TypedTensor[tuple[L[2], L[3]], np.dtype[np.int16]]
    )
    assert_type(matrix.int(), TypedTensor[tuple[L[2], L[3]], np.dtype[np.int32]])
    assert_type(matrix.to("cpu"), Matrix)
    assert_type(matrix.to(torch.device("cpu"), copy=True), Matrix)
    assert_type(matrix.to(torch.float64), TypedTensor[tuple[L[2], L[3]], Any])
    assert_type(matrix.to("cpu", torch.float64), TypedTensor[tuple[L[2], L[3]], Any])
    array = matrix.numpy()
    if TYPE_CHECKING:
        assert_type(array, np.ndarray[tuple[L[2], L[3]], F32])
    assert array.shape == (2, 3)


def test_typevars() -> None:
    @enforce_shapes
    def attention[Q: int, K: int, D: int, V: int](
        queries: TypedTensor[tuple[Q, D], F32],
        keys: TypedTensor[tuple[K, D], F32],
        values: TypedTensor[tuple[K, V], F32],
    ) -> TypedTensor[tuple[Q, V], F32]:
        scores = queries @ keys.T / keys.std()
        assert_shape: TypedTensor[tuple[Q, K], F32] = scores
        return assert_shape.softmax(dim=-1) @ values

    result = attention(matrix, matrix, column)
    assert_type(result, TypedTensor[tuple[L[2], L[1]], F32])


def test_gradients_still_work() -> None:
    x = TypedTensor[tuple[L[3]], F32](torch.ones(3, requires_grad=True))
    total: Any = ((x * 2) @ x).sum()  # PyTorch has no types for backward
    total.backward()
    assert x.grad is not None
    assert x.grad.tolist() == [4, 4, 4]

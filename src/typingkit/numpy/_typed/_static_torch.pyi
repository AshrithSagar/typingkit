"""
Static types of PyTorch
=======
What type checkers see for operations on a ``TypedTensor``. They have the same rules as
those on a ``TypedNDArray``, which ``_static.pyi`` explains. Python's type system can't
share them between libraries, as each has its own type for the results.

Where these have no rule, the result is the ``torch.Tensor`` that it would be otherwise.

Add a case to ``tests/other_libraries/test_torch_static.py`` for each rule.
"""
# src/typingkit/numpy/_typed/_static_torch.pyi

# These differ from the types of PyTorch on purpose
# mypy: disable-error-code="assignment, override, misc, unused-ignore, valid-type"
# mypy: disable-error-code="no-any-unimported, import-not-found"
# pyright: reportIncompatibleMethodOverride = false, reportMissingImports = false
# pyright: reportOverlappingOverload = false, reportImplicitOverride = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false
# pyright: reportIncompatibleVariableOverride = false, reportUntypedBaseClass = false

from typing import (
    Any,
    Generic,
    Literal,
    NamedTuple,
    Never,
    Protocol,
    Self,
    TypeAlias,
    overload,
)

import numpy as np
import torch
from typing_extensions import TypeVar

from typingkit.torch import TypedTensor

_AnyShape: TypeAlias = tuple[Any, ...]
_SomeShape: TypeAlias = tuple[int, ...]
# Also those with a TypeVarTuple, which may be of anything to type checkers
_WithBatch: TypeAlias = tuple[object, ...]
_UnknownShape: TypeAlias = tuple[Never, Never, Never, Never, Never]

# A tensor that isn't a ``TypedTensor``, which has another type for its ``T``. The rules
# can't take a ``torch.Tensor`` instead, as they would then take every ``TypedTensor`` too,
# and no longer report sizes that differ.
class _Plain(Protocol):
    T: torch.Tensor

_ShapeT_co = TypeVar("_ShapeT_co", bound=_AnyShape, default=_AnyShape, covariant=True)
_DTypeT_co = TypeVar("_DTypeT_co", bound=np.dtype, default=np.dtype, covariant=True)

# Not covariant, so that a rule for two arrays of one dtype isn't used for others. Type
# checkers would find a dtype that fits both, such as a union.
_DType = TypeVar("_DType", bound=np.dtype, default=np.dtype)

# ── Matrix multiplication ─────────────────────────────────────────────────────

_K = TypeVar("_K", bound=int)
_M_co = TypeVar("_M_co", bound=int, covariant=True)
_N_co = TypeVar("_N_co", bound=int, covariant=True)

# Not covariant, so that two batches have to be of one size. Others may broadcast.
_B = TypeVar("_B", bound=int)

# There are no rules for more than 3 dimensions
_ManyDims: TypeAlias = tuple[int, int, int, int, *tuple[int, ...]]

# For type checkers that never look at ``__rmatmul__`` if both have the same class: arrays
# whose K is exactly ``int``, or whose number of dimensions isn't known. These can't be told
# by their shape, as that of any other array fits too, but by the rules in ``__rmatmul__``.

class _AnyDims(Protocol):
    @property
    def __rmatmul__(self) -> _MatMulUnknown: ...

class _IntVector(Protocol):
    @property
    def __rmatmul__(self) -> _VectorRMatMul[int, Any]: ...

class _IntMatrix(Protocol[_N_co, _DType]):
    @property
    def __rmatmul__(self) -> _MatrixRMatMul[int, _N_co, _DType]: ...

class _IntBatch(Protocol[_B, _N_co, _DType]):
    @property
    def __rmatmul__(self) -> _BatchRMatMul[_B, int, _N_co, _DType]: ...

class _MatMulUnknown:
    def __call__(self, other: Any, /) -> Any: ...

class _MatrixMatMul(Generic[_M_co, _K, _DType]):
    @overload
    def __call__(self, other: TypedTensor[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedTensor[tuple[_K], D], /
    ) -> TypedTensor[tuple[_M_co], D]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[_K], Any], /
    ) -> TypedTensor[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedTensor[tuple[_K, N], D], /
    ) -> TypedTensor[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedTensor[tuple[_K, N], Any], /
    ) -> TypedTensor[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedTensor[tuple[B, _K, N], D], /
    ) -> TypedTensor[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: TypedTensor[tuple[B, _K, N], Any], /
    ) -> TypedTensor[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedTensor[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedTensor[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedTensor[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedTensor[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedTensor[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedTensor[_ManyDims, Any], /) -> torch.Tensor: ...

class _VectorMatMul(Generic[_K, _DType]):
    @overload
    def __call__(self, other: TypedTensor[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[T: np.generic](
        self: _VectorMatMul[Any, np.dtype[T]],
        other: TypedTensor[tuple[_K], np.dtype[T]],
        /,
    ) -> TypedTensor[tuple[()], np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[_K], Any], /
    ) -> TypedTensor[tuple[()], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: TypedTensor[tuple[_K, N], D], /
    ) -> TypedTensor[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedTensor[tuple[_K, N], Any], /
    ) -> TypedTensor[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: TypedTensor[tuple[B, _K, N], D], /
    ) -> TypedTensor[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: TypedTensor[tuple[B, _K, N], Any], /
    ) -> TypedTensor[tuple[B, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedTensor[tuple[()], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntMatrix[N, D], /
    ) -> TypedTensor[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedTensor[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedTensor[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedTensor[tuple[B, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedTensor[_ManyDims, Any], /) -> torch.Tensor: ...

class _BatchMatMul(Generic[_B, _M_co, _K, _DType]):
    """A stack of matrices."""

    @overload
    def __call__(self, other: TypedTensor[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: TypedTensor[tuple[_K], D], /
    ) -> TypedTensor[tuple[_B, _M_co], D]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[_K], Any], /
    ) -> TypedTensor[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: TypedTensor[tuple[_K, N], D], /
    ) -> TypedTensor[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedTensor[tuple[_K, N], Any], /
    ) -> TypedTensor[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[_B, Any, Any, D], other: TypedTensor[tuple[_B, _K, N], D], /
    ) -> TypedTensor[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedTensor[tuple[_B, _K, N], Any], /
    ) -> TypedTensor[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D],
        other: TypedTensor[tuple[int, _K, N], D],
        /,
    ) -> TypedTensor[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedTensor[tuple[int, _K, N], Any], /
    ) -> TypedTensor[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedTensor[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedTensor[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedTensor[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedTensor[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedTensor[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedTensor[_ManyDims, Any], /) -> torch.Tensor: ...

class _MatMul:
    @overload
    def __get__(
        self, obj: StaticTensor[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticTensor[tuple[K], D], owner: Any = ..., /
    ) -> _VectorMatMul[K, D]: ...
    @overload
    def __get__[M: int, K: int, D: np.dtype](
        self, obj: StaticTensor[tuple[M, K], D], owner: Any = ..., /
    ) -> _MatrixMatMul[M, K, D]: ...
    @overload
    def __get__[B: int, M: int, K: int, D: np.dtype](
        self, obj: StaticTensor[tuple[B, M, K], D], owner: Any = ..., /
    ) -> _BatchMatMul[B, M, K, D]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

class _MatrixRMatMul(Generic[_K, _N_co, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedTensor[tuple[M, int], D], /
    ) -> TypedTensor[tuple[M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _MatrixRMatMul[int, Any, Any], other: TypedTensor[tuple[M, int], Any], /
    ) -> TypedTensor[tuple[M, _N_co], Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedTensor[tuple[int], D], /
    ) -> TypedTensor[tuple[_N_co], D]: ...
    @overload
    def __call__(
        self: _MatrixRMatMul[int, Any, Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[_N_co], Any]: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedTensor[tuple[B, M, int], D], /
    ) -> TypedTensor[tuple[B, M, _N_co], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _MatrixRMatMul[int, Any, Any],
        other: TypedTensor[tuple[B, M, int], Any],
        /,
    ) -> TypedTensor[tuple[B, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...

class _VectorRMatMul(Generic[_K, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: TypedTensor[tuple[M, int], D], /
    ) -> TypedTensor[tuple[M], D]: ...
    @overload
    def __call__[M: int](
        self: _VectorRMatMul[int, Any], other: TypedTensor[tuple[M, int], Any], /
    ) -> TypedTensor[tuple[M], Any]: ...
    @overload
    def __call__(
        self: _VectorRMatMul[int, Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[()], Any]: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: TypedTensor[tuple[B, M, int], D], /
    ) -> TypedTensor[tuple[B, M], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _VectorRMatMul[int, Any], other: TypedTensor[tuple[B, M, int], Any], /
    ) -> TypedTensor[tuple[B, M], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...

class _BatchRMatMul(Generic[_B, _K, _N_co, _DType]):
    @overload
    def __call__[D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: TypedTensor[tuple[int], D], /
    ) -> TypedTensor[tuple[_B, _N_co], D]: ...
    @overload
    def __call__(
        self: _BatchRMatMul[Any, int, Any, Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[_B, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: TypedTensor[tuple[M, int], D], /
    ) -> TypedTensor[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: TypedTensor[tuple[M, int], Any],
        /,
    ) -> TypedTensor[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[_B, int, Any, D],
        other: TypedTensor[tuple[_B, M, int], D],
        /,
    ) -> TypedTensor[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[_B, int, Any, Any],
        other: TypedTensor[tuple[_B, M, int], Any],
        /,
    ) -> TypedTensor[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D],
        other: TypedTensor[tuple[int, M, int], D],
        /,
    ) -> TypedTensor[tuple[int, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: TypedTensor[tuple[int, M, int], Any],
        /,
    ) -> TypedTensor[tuple[int, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...

class _RMatMul:
    @overload
    def __get__(
        self, obj: StaticTensor[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticTensor[tuple[K], D], owner: Any = ..., /
    ) -> _VectorRMatMul[K, D]: ...
    @overload
    def __get__[K: int, N: int, D: np.dtype](
        self, obj: StaticTensor[tuple[K, N], D], owner: Any = ..., /
    ) -> _MatrixRMatMul[K, N, D]: ...
    @overload
    def __get__[B: int, K: int, N: int, D: np.dtype](
        self, obj: StaticTensor[tuple[B, K, N], D], owner: Any = ..., /
    ) -> _BatchRMatMul[B, K, N, D]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

# ── Reductions ────────────────────────────────────────────────────────────────

# Without a ``dim``, they give a tensor with no dimensions.

_A_co = TypeVar("_A_co", bound=int, covariant=True)
_B_co = TypeVar("_B_co", bound=int, covariant=True)
_C_co = TypeVar("_C_co", bound=int, covariant=True)
_One: TypeAlias = Literal[1]

class _ReduceUnknown(Generic[_DTypeT_co]):
    @overload
    def __call__(
        self,
        dim: None = ...,
        *,
        keepdim: Literal[False] = ...,
    ) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

class _Reduce1D(Generic[_DTypeT_co]):
    @overload
    def __call__(
        self,
        dim: Literal[0, -1] | None = ...,
        *,
        keepdim: Literal[False] = ...,
    ) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -1] | None = ..., *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

class _Reduce2D(Generic[_A_co, _B_co, _DTypeT_co]):
    @overload
    def __call__(
        self,
        dim: None = ...,
        *,
        keepdim: Literal[False] = ...,
    ) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -2], *, keepdim: Literal[False] = ...
    ) -> TypedTensor[tuple[_B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -2], *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_One, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -1], *, keepdim: Literal[False] = ...
    ) -> TypedTensor[tuple[_A_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -1], *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_A_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

class _Reduce3D(Generic[_A_co, _B_co, _C_co, _DTypeT_co]):
    @overload
    def __call__(
        self,
        dim: None = ...,
        *,
        keepdim: Literal[False] = ...,
    ) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -3], *, keepdim: Literal[False] = ...
    ) -> TypedTensor[tuple[_B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -3], *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_One, _B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -2], *, keepdim: Literal[False] = ...
    ) -> TypedTensor[tuple[_A_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -2], *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_A_co, _One, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[2, -1], *, keepdim: Literal[False] = ...
    ) -> TypedTensor[tuple[_A_co, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[2, -1], *, keepdim: Literal[True]
    ) -> TypedTensor[tuple[_A_co, _B_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...

class _ReduceToSame:
    """The result has the dtype of the array."""

    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_UnknownShape, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A], D], owner: Any = ..., /
    ) -> _Reduce1D[D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B], D], owner: Any = ..., /
    ) -> _Reduce2D[A, B, D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B, C], D], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_WithBatch, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...

class _ReduceToFloat:
    """Like ``_ReduceToSame``, but the dtype is only known for floats."""

    @overload
    def __get__[T: np.inexact](
        self, obj: StaticTensor[_UnknownShape, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, T: np.inexact](
        self, obj: StaticTensor[tuple[A], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[T]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticTensor[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, T: np.inexact](
        self, obj: StaticTensor[tuple[A, B], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticTensor[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, C: int, T: np.inexact](
        self, obj: StaticTensor[tuple[A, B, C], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticTensor[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[Any]]: ...
    @overload
    def __get__[T: np.inexact](
        self, obj: StaticTensor[_WithBatch, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...

class _ReduceToBool:
    """The result is a bool, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticTensor[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticTensor[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticTensor[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticTensor[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[np.bool]]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...

class _ReduceToIndex:
    """The result is an index, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticTensor[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.int64]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticTensor[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[np.int64]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticTensor[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[np.int64]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticTensor[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[np.int64]]: ...
    @overload
    def __get__(
        self, obj: StaticTensor[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.int64]]: ...

# With a ``dim``, these also give the indices

class _WithIndices(NamedTuple, Generic[_ShapeT_co, _DTypeT_co]):
    values: TypedTensor[_ShapeT_co, _DTypeT_co]
    indices: TypedTensor[_ShapeT_co, np.dtype[np.int64]]

class _SelectUnknown(Generic[_DTypeT_co]):
    @overload
    def __call__(self) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: int, keepdim: bool = ...
    ) -> _WithIndices[_SomeShape, _DTypeT_co]: ...
    @overload
    def __call__(self, other: torch.Tensor, /) -> torch.Tensor: ...

class _Select1D(Generic[_DTypeT_co]):
    @overload
    def __call__(self) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -1], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -1], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_One], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: int, keepdim: bool = ...
    ) -> _WithIndices[_SomeShape, _DTypeT_co]: ...
    @overload
    def __call__(self, other: torch.Tensor, /) -> torch.Tensor: ...

class _Select2D(Generic[_A_co, _B_co, _DTypeT_co]):
    @overload
    def __call__(self) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -2], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[_B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -2], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_One, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -1], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[_A_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -1], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_A_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: int, keepdim: bool = ...
    ) -> _WithIndices[_SomeShape, _DTypeT_co]: ...
    @overload
    def __call__(self, other: torch.Tensor, /) -> torch.Tensor: ...

class _Select3D(Generic[_A_co, _B_co, _C_co, _DTypeT_co]):
    @overload
    def __call__(self) -> TypedTensor[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -3], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[_B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[0, -3], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_One, _B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -2], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[_A_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[1, -2], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_A_co, _One, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[2, -1], keepdim: Literal[False] = ...
    ) -> _WithIndices[tuple[_A_co, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: Literal[2, -1], keepdim: Literal[True]
    ) -> _WithIndices[tuple[_A_co, _B_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(
        self, dim: int, keepdim: bool = ...
    ) -> _WithIndices[_SomeShape, _DTypeT_co]: ...
    @overload
    def __call__(self, other: torch.Tensor, /) -> torch.Tensor: ...

class _Select:
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_UnknownShape, D], owner: Any = ..., /
    ) -> _SelectUnknown[D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A], D], owner: Any = ..., /
    ) -> _Select1D[D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B], D], owner: Any = ..., /
    ) -> _Select2D[A, B, D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B, C], D], owner: Any = ..., /
    ) -> _Select3D[A, B, C, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_WithBatch, D], owner: Any = ..., /
    ) -> _SelectUnknown[D]: ...

# ── Transposing ───────────────────────────────────────────────────────────────

class _Transposed:
    """The dimensions in reverse."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedTensor[_AnyShape, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[tuple[()], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[()], D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[A], D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[C, B, A], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_WithBatch, D], owner: Any = ..., /
    ) -> TypedTensor[_SomeShape, D]: ...

class _MatrixTransposed:
    """The last two dimensions swapped."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedTensor[_AnyShape, D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticTensor[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedTensor[tuple[A, C, B], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticTensor[_WithBatch, D], owner: Any = ..., /
    ) -> TypedTensor[_SomeShape, D]: ...

# ── Operators ─────────────────────────────────────────────────────────────────

_Number: TypeAlias = complex

class _ArithmeticRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(
        self: _ArithmeticRules[_UnknownShape, Any], other: Any, /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]], other: int, /
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _ArithmeticRules[Any, np.dtype[T]], other: float, /
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_UnknownShape, Any], /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: TypedTensor[tuple[()], np.dtype[T]],
        /,
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[()], Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, T: np.number](
        self: _ArithmeticRules[tuple[()], np.dtype[T]],
        other: TypedTensor[S, np.dtype[T]],
        /,
    ) -> TypedTensor[S, np.dtype[T]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _ArithmeticRules[tuple[()], Any], other: TypedTensor[S, Any], /
    ) -> TypedTensor[S, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: TypedTensor[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int], np.dtype[T]],
        other: TypedTensor[tuple[int], np.dtype[T]],
        /,
    ) -> TypedTensor[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int, int], np.dtype[T]],
        other: TypedTensor[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedTensor[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: TypedTensor[Any, np.dtype[T]],
        /,
    ) -> TypedTensor[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_ShapeT_co, Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int], Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int, int], Any],
        other: TypedTensor[tuple[int, int], Any],
        /,
    ) -> TypedTensor[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[Any, Any], /
    ) -> TypedTensor[_SomeShape, Any]: ...

class _Arithmetic:
    """The result has the dtype of both, if that is the same."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticTensor[S, D], owner: Any = ..., /
    ) -> _ArithmeticRules[S, D]: ...

class _DivisionRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(
        self: _DivisionRules[_UnknownShape, Any], other: Any, /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: float, /
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_UnknownShape, Any], /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]],
        other: TypedTensor[tuple[()], np.dtype[T]],
        /,
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[()], Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, T: np.inexact](
        self: _DivisionRules[tuple[()], np.dtype[T]],
        other: TypedTensor[S, np.dtype[T]],
        /,
    ) -> TypedTensor[S, np.dtype[T]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _DivisionRules[tuple[()], Any], other: TypedTensor[S, Any], /
    ) -> TypedTensor[S, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]],
        other: TypedTensor[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int], np.dtype[T]],
        other: TypedTensor[tuple[int], np.dtype[T]],
        /,
    ) -> TypedTensor[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int, int], np.dtype[T]],
        other: TypedTensor[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedTensor[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: TypedTensor[Any, np.dtype[T]], /
    ) -> TypedTensor[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_ShapeT_co, Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int], Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int, int], Any],
        other: TypedTensor[tuple[int, int], Any],
        /,
    ) -> TypedTensor[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[Any, Any], /
    ) -> TypedTensor[_SomeShape, Any]: ...

class _Division:
    """Like arithmetic, but the result of dividing integers is a float."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticTensor[S, D], owner: Any = ..., /
    ) -> _DivisionRules[S, D]: ...

class _ComparisonRules(Generic[_ShapeT_co]):
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(
        self: _ComparisonRules[_UnknownShape], other: Any, /
    ) -> TypedTensor[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: _Number, /
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_UnknownShape, Any], /
    ) -> TypedTensor[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[()], Any], /
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _ComparisonRules[tuple[()]], other: TypedTensor[S, Any], /
    ) -> TypedTensor[S, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_ShapeT_co, Any], /
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int]], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int, int]],
        other: TypedTensor[tuple[int, int], Any],
        /,
    ) -> TypedTensor[tuple[int, int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedTensor[Any, Any], /
    ) -> TypedTensor[_SomeShape, np.dtype[np.bool]]: ...

class _Comparison:
    """The result is an array of bools."""

    def __get__[S: _AnyShape](
        self, obj: StaticTensor[S, Any], owner: Any = ..., /
    ) -> _ComparisonRules[S]: ...

class _BitwiseRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> torch.Tensor: ...
    @overload
    def __call__(
        self: _BitwiseRules[_UnknownShape, Any], other: Any, /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__(self, other: bool, /) -> TypedTensor[_ShapeT_co, _DType]: ...
    @overload
    def __call__[T: np.integer](
        self: _BitwiseRules[Any, np.dtype[T]], other: int, /
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_UnknownShape, Any], /
    ) -> TypedTensor[_AnyShape, Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _BitwiseRules[Any, D], other: TypedTensor[tuple[()], D], /
    ) -> TypedTensor[_ShapeT_co, D]: ...
    @overload
    def __call__(
        self, other: TypedTensor[tuple[()], Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, D: np.dtype](
        self: _BitwiseRules[tuple[()], D], other: TypedTensor[S, D], /
    ) -> TypedTensor[S, D]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _BitwiseRules[tuple[()], Any], other: TypedTensor[S, Any], /
    ) -> TypedTensor[S, Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _BitwiseRules[Any, D], other: TypedTensor[_ShapeT_co, D], /
    ) -> TypedTensor[_ShapeT_co, D]: ...
    @overload
    def __call__(
        self, other: TypedTensor[_ShapeT_co, Any], /
    ) -> TypedTensor[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int], Any], other: TypedTensor[tuple[int], Any], /
    ) -> TypedTensor[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int, int], Any],
        other: TypedTensor[tuple[int, int], Any],
        /,
    ) -> TypedTensor[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedTensor[Any, Any], /
    ) -> TypedTensor[_SomeShape, Any]: ...

class _Bitwise:
    """The result has the dtype of both, if that is the same. Used to combine masks."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticTensor[S, D], owner: Any = ..., /
    ) -> _BitwiseRules[S, D]: ...

# ── Other methods ─────────────────────────────────────────────────────────────

class _ToFloat:
    """The shape stays, and the dtype too if it is a float."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticTensor[S, D], owner: Any = ..., /
    ) -> _ToFloatRules[S, D]: ...

class _ToFloatRules(Generic[_ShapeT_co, _DTypeT_co]):
    @overload
    def __call__[T: np.inexact](
        self: _ToFloatRules[Any, np.dtype[T]], dim: int = ...
    ) -> TypedTensor[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> TypedTensor[_ShapeT_co, Any]: ...

# Tensors have methods of these names, which hide the types in the class
_Int: TypeAlias = int
_Bool: TypeAlias = bool

class StaticTensor(torch.Tensor, Generic[_ShapeT_co, _DTypeT_co]):
    """The base of ``TypedTensor``, for type checkers."""

    __add__: _Arithmetic
    __radd__: _Arithmetic
    __sub__: _Arithmetic
    __rsub__: _Arithmetic
    __mul__: _Arithmetic
    __rmul__: _Arithmetic
    __floordiv__: _Arithmetic
    __rfloordiv__: _Arithmetic
    __mod__: _Arithmetic
    __rmod__: _Arithmetic
    __pow__: _Arithmetic
    __rpow__: _Arithmetic
    __truediv__: _Division
    __rtruediv__: _Division

    __matmul__: _MatMul
    __rmatmul__: _RMatMul

    __eq__: _Comparison
    __ne__: _Comparison
    __lt__: _Comparison
    __le__: _Comparison
    __gt__: _Comparison
    __ge__: _Comparison

    __and__: _Bitwise
    __rand__: _Bitwise
    __or__: _Bitwise
    __ror__: _Bitwise
    __xor__: _Bitwise
    __rxor__: _Bitwise

    def __neg__(self) -> Self: ...
    def __pos__(self) -> Self: ...
    def __invert__(self) -> Self: ...

    matmul: _MatMul
    mm: _MatMul
    bmm: _MatMul
    mv: _MatMul
    dot: _MatMul

    amax: _ReduceToSame
    amin: _ReduceToSame
    sum: _ReduceToFloat
    prod: _ReduceToFloat
    mean: _ReduceToFloat
    std: _ReduceToFloat
    var: _ReduceToFloat
    all: _ReduceToBool
    any: _ReduceToBool
    argmax: _ReduceToIndex
    argmin: _ReduceToIndex
    max: _Select
    min: _Select
    median: _Select

    T: _Transposed
    mT: _MatrixTransposed

    def t[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D],
    ) -> TypedTensor[tuple[B, A], D]: ...
    @overload
    def transpose[D: np.dtype](
        self: StaticTensor[_UnknownShape, D], dim0: _Int, dim1: _Int
    ) -> TypedTensor[_AnyShape, D]: ...
    @overload
    def transpose[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D],
        dim0: Literal[0, -2],
        dim1: Literal[1, -1],
    ) -> TypedTensor[tuple[B, A], D]: ...
    @overload
    def transpose[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D],
        dim0: Literal[1, -1],
        dim1: Literal[0, -2],
    ) -> TypedTensor[tuple[B, A], D]: ...
    @overload
    def transpose[A: _Int, B: _Int, C: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B, C], D],
        dim0: Literal[1, -2],
        dim1: Literal[2, -1],
    ) -> TypedTensor[tuple[A, C, B], D]: ...
    @overload
    def transpose[A: _Int, B: _Int, C: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B, C], D],
        dim0: Literal[2, -1],
        dim1: Literal[1, -2],
    ) -> TypedTensor[tuple[A, C, B], D]: ...
    @overload
    def transpose[A: _Int, B: _Int, C: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B, C], D],
        dim0: Literal[0, -3],
        dim1: Literal[1, -2],
    ) -> TypedTensor[tuple[B, A, C], D]: ...
    @overload
    def transpose(
        self, dim0: Any, dim1: Any
    ) -> TypedTensor[_SomeShape, _DTypeT_co]: ...

    # Only the number of dimensions is known, as a size of -1 stands for another one
    @overload
    def reshape(self, a: _Int, /) -> TypedTensor[tuple[_Int], _DTypeT_co]: ...
    @overload
    def reshape(
        self, a: _Int, b: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int], _DTypeT_co]: ...
    @overload
    def reshape(
        self, a: _Int, b: _Int, c: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int, _Int], _DTypeT_co]: ...
    @overload
    def reshape(
        self, a: _Int, b: _Int, c: _Int, d: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int, _Int, _Int], _DTypeT_co]: ...
    @overload
    def reshape(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...
    @overload
    def view(self, a: _Int, /) -> TypedTensor[tuple[_Int], _DTypeT_co]: ...
    @overload
    def view(
        self, a: _Int, b: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int], _DTypeT_co]: ...
    @overload
    def view(
        self, a: _Int, b: _Int, c: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int, _Int], _DTypeT_co]: ...
    @overload
    def view(
        self, a: _Int, b: _Int, c: _Int, d: _Int, /
    ) -> TypedTensor[tuple[_Int, _Int, _Int, _Int], _DTypeT_co]: ...
    @overload
    def view(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...
    @overload
    def unsqueeze[A: _Int, D: np.dtype](
        self: StaticTensor[tuple[A], D], dim: Literal[0, -2]
    ) -> TypedTensor[tuple[_One, A], D]: ...
    @overload
    def unsqueeze[A: _Int, D: np.dtype](
        self: StaticTensor[tuple[A], D], dim: Literal[1, -1]
    ) -> TypedTensor[tuple[A, _One], D]: ...
    @overload
    def unsqueeze[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D], dim: Literal[0, -3]
    ) -> TypedTensor[tuple[_One, A, B], D]: ...
    @overload
    def unsqueeze[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D], dim: Literal[1, -2]
    ) -> TypedTensor[tuple[A, _One, B], D]: ...
    @overload
    def unsqueeze[A: _Int, B: _Int, D: np.dtype](
        self: StaticTensor[tuple[A, B], D], dim: Literal[2, -1]
    ) -> TypedTensor[tuple[A, B, _One], D]: ...
    @overload
    def unsqueeze(self, dim: _Int) -> TypedTensor[_SomeShape, _DTypeT_co]: ...

    # Those that keep the shape and dtype
    def clone(self, *args: Any, **kwargs: Any) -> Self: ...
    def detach(self, *args: Any, **kwargs: Any) -> Self: ...
    def contiguous(self, *args: Any, **kwargs: Any) -> Self: ...
    def cpu(self, *args: Any, **kwargs: Any) -> Self: ...
    def cuda(self, *args: Any, **kwargs: Any) -> Self: ...
    def requires_grad_(self, *args: Any, **kwargs: Any) -> Self: ...
    def zero_(self, *args: Any, **kwargs: Any) -> Self: ...
    def fill_(self, *args: Any, **kwargs: Any) -> Self: ...
    def relu(self, *args: Any, **kwargs: Any) -> Self: ...
    def clamp(self, *args: Any, **kwargs: Any) -> Self: ...
    def round(self, *args: Any, **kwargs: Any) -> Self: ...
    def floor(self, *args: Any, **kwargs: Any) -> Self: ...
    def ceil(self, *args: Any, **kwargs: Any) -> Self: ...
    def trunc(self, *args: Any, **kwargs: Any) -> Self: ...
    def sign(self, *args: Any, **kwargs: Any) -> Self: ...
    def square(self, *args: Any, **kwargs: Any) -> Self: ...
    def tril(self, *args: Any, **kwargs: Any) -> Self: ...
    def triu(self, *args: Any, **kwargs: Any) -> Self: ...
    def flip(self, *args: Any, **kwargs: Any) -> Self: ...
    def roll(self, *args: Any, **kwargs: Any) -> Self: ...

    exp: _ToFloat
    exp2: _ToFloat
    expm1: _ToFloat
    log: _ToFloat
    log2: _ToFloat
    log10: _ToFloat
    log1p: _ToFloat
    sqrt: _ToFloat
    rsqrt: _ToFloat
    sin: _ToFloat
    cos: _ToFloat
    tan: _ToFloat
    sinh: _ToFloat
    cosh: _ToFloat
    tanh: _ToFloat
    sigmoid: _ToFloat
    softmax: _ToFloat
    log_softmax: _ToFloat

    def isnan(self) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    def isinf(self) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    def isfinite(self) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    def logical_not(self) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def to(
        self,
        device: str | torch.device,
        *,
        non_blocking: _Bool = ...,
        copy: _Bool = ...,
    ) -> Self: ...
    @overload
    def to(self, *args: Any, **kwargs: Any) -> TypedTensor[_ShapeT_co, Any]: ...
    def numpy(self, *, force: _Bool = ...) -> np.ndarray[_ShapeT_co, _DTypeT_co]: ...
    def half(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.float16]]: ...
    def float(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.float32]]: ...
    def double(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.float64]]: ...
    def short(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.int16]]: ...
    def int(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.int32]]: ...
    def long(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.int64]]: ...
    def bool(
        self, *args: Any, **kwargs: Any
    ) -> TypedTensor[_ShapeT_co, np.dtype[np.bool]]: ...

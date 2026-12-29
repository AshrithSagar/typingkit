"""
Static types
=======
What type checkers see for operations on a ``TypedNDArray``, where NumPy's own types lose
the shape or get it wrong. Only type checkers read this. At runtime, ``TypedNDArray``
extends ``np.ndarray`` itself.

Add a case to ``tests/arrays/test_static.py`` for each rule. It checks them both with type
checkers and against the arrays that NumPy returns.
"""
# src/typingkit/numpy/_typed/_static.pyi

# These differ from NumPy's types on purpose
# mypy: disable-error-code="assignment, misc, override"
# pyright: reportIncompatibleMethodOverride = false

from typing import Any, Generic, Literal, Never, Protocol, Self, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from typingkit.numpy._typed.ndarray import TypedNDArray

# The result when a shape that goes in is unknown
_AnyShape: TypeAlias = tuple[Any, ...]

# The result when the shapes that go in are known, but there is no rule for them. This
# can't be ``_AnyShape``: that fits any type, so for ``a + (b * c)`` mypy would choose it
# over a more exact rule, just to make ``b * c`` fit the shape of ``a``.
_SomeShape: TypeAlias = tuple[int, ...]
# Also those with a TypeVarTuple, which may be of anything to type checkers
_WithBatch: TypeAlias = tuple[object, ...]

# Matches only an array whose shape is ``Any``. As that matches every overload, and type
# checkers may pick the first, the first one takes this.
_UnknownShape: TypeAlias = tuple[Never, Never, Never, Never, Never]

_ShapeT_co = TypeVar("_ShapeT_co", bound=_AnyShape, default=_AnyShape, covariant=True)
_DTypeT_co = TypeVar("_DTypeT_co", bound=np.dtype, default=np.dtype, covariant=True)

# Not covariant, so that a rule for two arrays of one dtype isn't used for others. Type
# checkers would find a dtype that fits both, such as a union.
_DType = TypeVar("_DType", bound=np.dtype, default=np.dtype)

# ── Matrix multiplication ─────────────────────────────────────────────────────

# The sizes that are summed over, K, have to be equal. For two that are known, such as
# those of (2, 3) @ (2, 3), there is no rule if they differ, and type checkers report it.
#
# A size that is only known to be an ``int`` goes with any other. If it is on the left,
# the other one is an ``int`` too, so it fits. If it is on the right, it doesn't fit, and
# type checkers go on to ``__rmatmul__``. That is for a K of exactly ``int``, which is why
# K is invariant.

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
    def __call__(self, other: np.ndarray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: np.ndarray[tuple[_K], D], /
    ) -> TypedNDArray[tuple[_M_co], D]: ...
    @overload
    def __call__(
        self, other: np.ndarray[tuple[_K], Any], /
    ) -> TypedNDArray[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: np.ndarray[tuple[_K, N], D], /
    ) -> TypedNDArray[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: np.ndarray[tuple[_K, N], Any], /
    ) -> TypedNDArray[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: np.ndarray[tuple[B, _K, N], D], /
    ) -> TypedNDArray[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: np.ndarray[tuple[B, _K, N], Any], /
    ) -> TypedNDArray[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedNDArray[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedNDArray[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedNDArray[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedNDArray[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedNDArray[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ManyDims, Any] | _AnyDims | list[Any], /
    ) -> Any: ...

class _VectorMatMul(Generic[_K, _DType]):
    @overload
    def __call__(self, other: np.ndarray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[T: np.generic](
        self: _VectorMatMul[Any, np.dtype[T]],
        other: np.ndarray[tuple[_K], np.dtype[T]],
        /,
    ) -> T: ...
    @overload
    def __call__(self, other: np.ndarray[tuple[_K], Any], /) -> Any: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: np.ndarray[tuple[_K, N], D], /
    ) -> TypedNDArray[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: np.ndarray[tuple[_K, N], Any], /
    ) -> TypedNDArray[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: np.ndarray[tuple[B, _K, N], D], /
    ) -> TypedNDArray[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: np.ndarray[tuple[B, _K, N], Any], /
    ) -> TypedNDArray[tuple[B, N], Any]: ...
    @overload
    def __call__(self, other: _IntVector, /) -> Any: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntMatrix[N, D], /
    ) -> TypedNDArray[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedNDArray[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedNDArray[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedNDArray[tuple[B, N], Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ManyDims, Any] | _AnyDims | list[Any], /
    ) -> Any: ...

class _BatchMatMul(Generic[_B, _M_co, _K, _DType]):
    """A stack of matrices."""

    @overload
    def __call__(self, other: np.ndarray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: np.ndarray[tuple[_K], D], /
    ) -> TypedNDArray[tuple[_B, _M_co], D]: ...
    @overload
    def __call__(
        self, other: np.ndarray[tuple[_K], Any], /
    ) -> TypedNDArray[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: np.ndarray[tuple[_K, N], D], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: np.ndarray[tuple[_K, N], Any], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[_B, Any, Any, D], other: np.ndarray[tuple[_B, _K, N], D], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: np.ndarray[tuple[_B, _K, N], Any], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: np.ndarray[tuple[int, _K, N], D], /
    ) -> TypedNDArray[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: np.ndarray[tuple[int, _K, N], Any], /
    ) -> TypedNDArray[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedNDArray[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedNDArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedNDArray[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedNDArray[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ManyDims, Any] | _AnyDims | list[Any], /
    ) -> Any: ...

class _MatMul:
    @overload
    def __get__(
        self, obj: StaticNDArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[K], D], owner: Any = ..., /
    ) -> _VectorMatMul[K, D]: ...
    @overload
    def __get__[M: int, K: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[M, K], D], owner: Any = ..., /
    ) -> _MatrixMatMul[M, K, D]: ...
    @overload
    def __get__[B: int, M: int, K: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[B, M, K], D], owner: Any = ..., /
    ) -> _BatchMatMul[B, M, K, D]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

class _MatrixRMatMul(Generic[_K, _N_co, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: np.ndarray[tuple[M, int], D], /
    ) -> TypedNDArray[tuple[M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _MatrixRMatMul[int, Any, Any], other: np.ndarray[tuple[M, int], Any], /
    ) -> TypedNDArray[tuple[M, _N_co], Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: np.ndarray[tuple[int], D], /
    ) -> TypedNDArray[tuple[_N_co], D]: ...
    @overload
    def __call__(
        self: _MatrixRMatMul[int, Any, Any], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[_N_co], Any]: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: np.ndarray[tuple[B, M, int], D], /
    ) -> TypedNDArray[tuple[B, M, _N_co], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _MatrixRMatMul[int, Any, Any], other: np.ndarray[tuple[B, M, int], Any], /
    ) -> TypedNDArray[tuple[B, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: list[Any], /) -> Any: ...

class _VectorRMatMul(Generic[_K, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: np.ndarray[tuple[M, int], D], /
    ) -> TypedNDArray[tuple[M], D]: ...
    @overload
    def __call__[M: int](
        self: _VectorRMatMul[int, Any], other: np.ndarray[tuple[M, int], Any], /
    ) -> TypedNDArray[tuple[M], Any]: ...
    @overload
    def __call__(
        self: _VectorRMatMul[int, Any], other: np.ndarray[tuple[int], Any], /
    ) -> Any: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: np.ndarray[tuple[B, M, int], D], /
    ) -> TypedNDArray[tuple[B, M], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _VectorRMatMul[int, Any], other: np.ndarray[tuple[B, M, int], Any], /
    ) -> TypedNDArray[tuple[B, M], Any]: ...
    @overload
    def __call__(self, other: list[Any], /) -> Any: ...

class _BatchRMatMul(Generic[_B, _K, _N_co, _DType]):
    @overload
    def __call__[D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: np.ndarray[tuple[int], D], /
    ) -> TypedNDArray[tuple[_B, _N_co], D]: ...
    @overload
    def __call__(
        self: _BatchRMatMul[Any, int, Any, Any], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[_B, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: np.ndarray[tuple[M, int], D], /
    ) -> TypedNDArray[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: np.ndarray[tuple[M, int], Any],
        /,
    ) -> TypedNDArray[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[_B, int, Any, D], other: np.ndarray[tuple[_B, M, int], D], /
    ) -> TypedNDArray[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[_B, int, Any, Any],
        other: np.ndarray[tuple[_B, M, int], Any],
        /,
    ) -> TypedNDArray[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D],
        other: np.ndarray[tuple[int, M, int], D],
        /,
    ) -> TypedNDArray[tuple[int, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: np.ndarray[tuple[int, M, int], Any],
        /,
    ) -> TypedNDArray[tuple[int, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: list[Any], /) -> Any: ...

class _RMatMul:
    @overload
    def __get__(
        self, obj: StaticNDArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[K], D], owner: Any = ..., /
    ) -> _VectorRMatMul[K, D]: ...
    @overload
    def __get__[K: int, N: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[K, N], D], owner: Any = ..., /
    ) -> _MatrixRMatMul[K, N, D]: ...
    @overload
    def __get__[B: int, K: int, N: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[B, K, N], D], owner: Any = ..., /
    ) -> _BatchRMatMul[B, K, N, D]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

# ── Reductions ────────────────────────────────────────────────────────────────

# Those along one axis, such as ``a.sum(axis=0)``, remove that dimension, or make it 1 with
# ``keepdims=True``. Without an axis, they give a scalar. Other calls give ``Any``.

_A_co = TypeVar("_A_co", bound=int, covariant=True)
_B_co = TypeVar("_B_co", bound=int, covariant=True)
_C_co = TypeVar("_C_co", bound=int, covariant=True)
_One: TypeAlias = Literal[1]

class _ReduceUnknown(Generic[_DTypeT_co]):
    @overload
    def __call__[T: np.generic](
        self: _ReduceUnknown[np.dtype[T]],
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> T: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

class _Reduce1D(Generic[_DTypeT_co]):
    @overload
    def __call__[T: np.generic](
        self: _Reduce1D[np.dtype[T]],
        axis: Literal[0, -1] | None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> T: ...
    @overload
    def __call__(
        self, axis: Literal[0, -1] | None = ..., *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

class _Reduce2D(Generic[_A_co, _B_co, _DTypeT_co]):
    @overload
    def __call__[T: np.generic](
        self: _Reduce2D[Any, Any, np.dtype[T]],
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> T: ...
    @overload
    def __call__(
        self, axis: Literal[0, -2], *, keepdims: Literal[False] = ...
    ) -> TypedNDArray[tuple[_B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -2], *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_One, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -1], *, keepdims: Literal[False] = ...
    ) -> TypedNDArray[tuple[_A_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -1], *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_A_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

class _Reduce3D(Generic[_A_co, _B_co, _C_co, _DTypeT_co]):
    @overload
    def __call__[T: np.generic](
        self: _Reduce3D[Any, Any, Any, np.dtype[T]],
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> T: ...
    @overload
    def __call__(
        self, axis: Literal[0, -3], *, keepdims: Literal[False] = ...
    ) -> TypedNDArray[tuple[_B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -3], *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_One, _B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -2], *, keepdims: Literal[False] = ...
    ) -> TypedNDArray[tuple[_A_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -2], *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_A_co, _One, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[2, -1], *, keepdims: Literal[False] = ...
    ) -> TypedNDArray[tuple[_A_co, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[2, -1], *, keepdims: Literal[True]
    ) -> TypedNDArray[tuple[_A_co, _B_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

class _ReduceToSame:
    """The result has the dtype of the array."""

    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_UnknownShape, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A], D], owner: Any = ..., /
    ) -> _Reduce1D[D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B], D], owner: Any = ..., /
    ) -> _Reduce2D[A, B, D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_WithBatch, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...

class _ReduceToFloat:
    """Like ``_ReduceToSame``, but the dtype is only known for floats."""

    @overload
    def __get__[T: np.inexact](
        self, obj: StaticNDArray[_UnknownShape, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, T: np.inexact](
        self, obj: StaticNDArray[tuple[A], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[T]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticNDArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, T: np.inexact](
        self, obj: StaticNDArray[tuple[A, B], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticNDArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, C: int, T: np.inexact](
        self, obj: StaticNDArray[tuple[A, B, C], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticNDArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[Any]]: ...
    @overload
    def __get__[T: np.inexact](
        self, obj: StaticNDArray[_WithBatch, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...

class _ReduceToBool:
    """The result is a bool, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticNDArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticNDArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticNDArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticNDArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[np.bool]]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...

class _ReduceToIndex:
    """The result is an index, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticNDArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.intp]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticNDArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[np.intp]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticNDArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[np.intp]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticNDArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[np.intp]]: ...
    @overload
    def __get__(
        self, obj: StaticNDArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.intp]]: ...

# ── Transposing ───────────────────────────────────────────────────────────────

class _Transposed:
    """The dimensions in reverse."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedNDArray[_AnyShape, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[tuple[()], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[()], D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[A], D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[C, B, A], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_WithBatch, D], owner: Any = ..., /
    ) -> TypedNDArray[_SomeShape, D]: ...

class _MatrixTransposed:
    """The last two dimensions swapped."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedNDArray[_AnyShape, D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticNDArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedNDArray[tuple[A, C, B], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticNDArray[_WithBatch, D], owner: Any = ..., /
    ) -> TypedNDArray[_SomeShape, D]: ...

# ── Operators ─────────────────────────────────────────────────────────────────

# Operators of a kind share their rules. ``a + b`` looks up ``__add__``, a descriptor,
# which gives the rules for the shape and dtype of ``a``. Those are called with ``b``.
#
# The order of the rules matters, as the first that fits is used:
#
# 1. The shape of ``a`` is unknown, so that of the result is too.
# 2. ``b`` is a number: the shape stays.
# 3. The shape of ``b`` is unknown.
# 4. ``b`` has the same shape: it stays. Broadcasting two sizes that are of one type gives
#    a size of that type.
# 5. ``b`` has as many dimensions, so the result does. Broadcasting may change the sizes.
# 6. Anything else, such as a list, or broadcasting between other numbers of dimensions.
#    Say ``_SomeShape`` here, not ``_AnyShape``.
#
# For arithmetic, 4 to 6 come twice: first for arrays of one dtype, which the result then
# has too, and after that for others.

_Number: TypeAlias = complex | np.generic

class _ArithmeticRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(
        self: _ArithmeticRules[_UnknownShape, Any], other: Any, /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]], other: int, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _ArithmeticRules[Any, np.dtype[T]], other: float, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.integer](
        self: _ArithmeticRules[Any, np.dtype[T]], other: float, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[np.float64]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_UnknownShape, Any], /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: np.ndarray[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int], np.dtype[T]],
        other: np.ndarray[tuple[int], np.dtype[T]],
        /,
    ) -> TypedNDArray[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int, int], np.dtype[T]],
        other: np.ndarray[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedNDArray[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]], other: np.ndarray[Any, np.dtype[T]], /
    ) -> TypedNDArray[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ShapeT_co, Any], /
    ) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int], Any], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int, int], Any],
        other: np.ndarray[tuple[int, int], Any],
        /,
    ) -> TypedNDArray[tuple[int, int], Any]: ...
    @overload
    def __call__(self, other: Any, /) -> TypedNDArray[_SomeShape, Any]: ...

class _Arithmetic:
    """The result has the dtype of both, if that is the same."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticNDArray[S, D], owner: Any = ..., /
    ) -> _ArithmeticRules[S, D]: ...

class _DivisionRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(
        self: _DivisionRules[_UnknownShape, Any], other: Any, /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: float, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(
        self: _DivisionRules[Any, np.dtype[np.int64]], other: float, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[np.float64]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_UnknownShape, Any], /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]],
        other: np.ndarray[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int], np.dtype[T]],
        other: np.ndarray[tuple[int], np.dtype[T]],
        /,
    ) -> TypedNDArray[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int, int], np.dtype[T]],
        other: np.ndarray[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedNDArray[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: np.ndarray[Any, np.dtype[T]], /
    ) -> TypedNDArray[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ShapeT_co, Any], /
    ) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int], Any], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int, int], Any],
        other: np.ndarray[tuple[int, int], Any],
        /,
    ) -> TypedNDArray[tuple[int, int], Any]: ...
    @overload
    def __call__(self, other: Any, /) -> TypedNDArray[_SomeShape, Any]: ...

class _Division:
    """Like arithmetic, but the result of dividing integers is a float."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticNDArray[S, D], owner: Any = ..., /
    ) -> _DivisionRules[S, D]: ...

class _ComparisonRules(Generic[_ShapeT_co]):
    @overload
    def __call__(
        self: _ComparisonRules[_UnknownShape], other: Any, /
    ) -> TypedNDArray[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: _Number, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_UnknownShape, Any], /
    ) -> TypedNDArray[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ShapeT_co, Any], /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int]], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int, int]],
        other: np.ndarray[tuple[int, int], Any],
        /,
    ) -> TypedNDArray[tuple[int, int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: Any, /
    ) -> TypedNDArray[_SomeShape, np.dtype[np.bool]]: ...

class _Comparison:
    """The result is an array of bools."""

    def __get__[S: _AnyShape](
        self, obj: StaticNDArray[S, Any], owner: Any = ..., /
    ) -> _ComparisonRules[S]: ...

class _BitwiseRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(
        self: _BitwiseRules[_UnknownShape, Any], other: Any, /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__(self, other: bool, /) -> TypedNDArray[_ShapeT_co, _DType]: ...
    @overload
    def __call__[T: np.integer](
        self: _BitwiseRules[Any, np.dtype[T]], other: int, /
    ) -> TypedNDArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_UnknownShape, Any], /
    ) -> TypedNDArray[_AnyShape, Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _BitwiseRules[Any, D], other: np.ndarray[_ShapeT_co, D], /
    ) -> TypedNDArray[_ShapeT_co, D]: ...
    @overload
    def __call__(
        self, other: np.ndarray[_ShapeT_co, Any], /
    ) -> TypedNDArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int], Any], other: np.ndarray[tuple[int], Any], /
    ) -> TypedNDArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int, int], Any],
        other: np.ndarray[tuple[int, int], Any],
        /,
    ) -> TypedNDArray[tuple[int, int], Any]: ...
    @overload
    def __call__(self, other: Any, /) -> TypedNDArray[_SomeShape, Any]: ...

class _Bitwise:
    """The result has the dtype of both, if that is the same. Used to combine masks."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticNDArray[S, D], owner: Any = ..., /
    ) -> _BitwiseRules[S, D]: ...

class StaticNDArray(np.ndarray[_ShapeT_co, _DTypeT_co]):
    """The base of ``TypedNDArray``, for type checkers."""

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

    max: _ReduceToSame
    min: _ReduceToSame
    sum: _ReduceToFloat
    prod: _ReduceToFloat
    mean: _ReduceToFloat
    std: _ReduceToFloat
    var: _ReduceToFloat
    all: _ReduceToBool
    any: _ReduceToBool
    argmax: _ReduceToIndex
    argmin: _ReduceToIndex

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

    # NumPy's types say that the transposed array has the same shape
    T: _Transposed
    mT: _MatrixTransposed

    @overload
    def transpose[D: np.dtype](
        self: StaticNDArray[_UnknownShape, D], /
    ) -> TypedNDArray[_AnyShape, D]: ...
    @overload
    def transpose[A: int, D: np.dtype](
        self: StaticNDArray[tuple[A], D], /
    ) -> TypedNDArray[tuple[A], D]: ...
    @overload
    def transpose[A: int, B: int, D: np.dtype](
        self: StaticNDArray[tuple[A, B], D], /
    ) -> TypedNDArray[tuple[B, A], D]: ...
    @overload
    def transpose[A: int, B: int, C: int, D: np.dtype](
        self: StaticNDArray[tuple[A, B, C], D], /
    ) -> TypedNDArray[tuple[C, B, A], D]: ...
    @overload
    def transpose(self, /, *axes: Any) -> TypedNDArray[_SomeShape, _DTypeT_co]: ...

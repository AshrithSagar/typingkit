"""
Static types of JAX
=======
What type checkers see for operations on a ``TypedArray``. They have the same rules as
those on a ``TypedNDArray``, which ``_static.pyi`` explains. Python's type system can't
share them between libraries, as each has its own type for the results.

Where these have no rule, the result is the ``jax.Array`` that it would be otherwise.

Add a case to ``tests/other_libraries/test_jax_static.py`` for each rule.
"""
# src/typingkit/numpy/_typed/_static_jax.pyi

# These differ from the types of JAX on purpose
# mypy: disable-error-code="assignment, override, misc, unused-ignore, valid-type"
# mypy: disable-error-code="no-any-unimported, import-not-found"
# pyright: reportIncompatibleMethodOverride = false, reportMissingImports = false
# pyright: reportOverlappingOverload = false, reportImplicitOverride = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false
# pyright: reportIncompatibleVariableOverride = false, reportUntypedBaseClass = false

from collections.abc import Iterator
from typing import Any, Generic, Literal, Never, Protocol, Self, TypeAlias, overload

import jax
import numpy as np
from typing_extensions import TypeVar

from typingkit.jax import TypedArray

_AnyShape: TypeAlias = tuple[Any, ...]
_SomeShape: TypeAlias = tuple[int, ...]
# Also those with a TypeVarTuple, which may be of anything to type checkers
_WithBatch: TypeAlias = tuple[object, ...]
_UnknownShape: TypeAlias = tuple[Never, Never, Never, Never, Never]

# An array that isn't a ``TypedArray``, which has another type for the result of
# ``delete``. The rules can't take a ``jax.Array`` instead, as they would then take every
# ``TypedArray`` too, and no longer report sizes that differ.
class _PlainArray(Protocol):
    def delete(self) -> None: ...

_Plain: TypeAlias = _PlainArray | np.ndarray[Any, Any]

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
    def __call__(self, other: TypedArray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedArray[tuple[_K], D], /
    ) -> TypedArray[tuple[_M_co], D]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[_K], Any], /
    ) -> TypedArray[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedArray[tuple[_K, N], D], /
    ) -> TypedArray[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedArray[tuple[_K, N], Any], /
    ) -> TypedArray[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: TypedArray[tuple[B, _K, N], D], /
    ) -> TypedArray[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: TypedArray[tuple[B, _K, N], Any], /
    ) -> TypedArray[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedArray[tuple[_M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedArray[tuple[_M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedArray[tuple[_M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _MatrixMatMul[Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedArray[tuple[B, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedArray[tuple[B, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedArray[_ManyDims, Any], /) -> jax.Array: ...

class _VectorMatMul(Generic[_K, _DType]):
    @overload
    def __call__(self, other: TypedArray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[T: np.generic](
        self: _VectorMatMul[Any, np.dtype[T]],
        other: TypedArray[tuple[_K], np.dtype[T]],
        /,
    ) -> TypedArray[tuple[()], np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[_K], Any], /
    ) -> TypedArray[tuple[()], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: TypedArray[tuple[_K, N], D], /
    ) -> TypedArray[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedArray[tuple[_K, N], Any], /
    ) -> TypedArray[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: TypedArray[tuple[B, _K, N], D], /
    ) -> TypedArray[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: TypedArray[tuple[B, _K, N], Any], /
    ) -> TypedArray[tuple[B, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedArray[tuple[()], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntMatrix[N, D], /
    ) -> TypedArray[tuple[N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedArray[tuple[N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _VectorMatMul[Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedArray[tuple[B, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedArray[tuple[B, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedArray[_ManyDims, Any], /) -> jax.Array: ...

class _BatchMatMul(Generic[_B, _M_co, _K, _DType]):
    """A stack of matrices."""

    @overload
    def __call__(self, other: TypedArray[_UnknownShape, Any], /) -> Any: ...
    @overload
    def __call__[D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: TypedArray[tuple[_K], D], /
    ) -> TypedArray[tuple[_B, _M_co], D]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[_K], Any], /
    ) -> TypedArray[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: TypedArray[tuple[_K, N], D], /
    ) -> TypedArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedArray[tuple[_K, N], Any], /
    ) -> TypedArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[_B, Any, Any, D], other: TypedArray[tuple[_B, _K, N], D], /
    ) -> TypedArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedArray[tuple[_B, _K, N], Any], /
    ) -> TypedArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: TypedArray[tuple[int, _K, N], D], /
    ) -> TypedArray[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: TypedArray[tuple[int, _K, N], Any], /
    ) -> TypedArray[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(self, other: _IntVector, /) -> TypedArray[tuple[_B, _M_co], Any]: ...
    @overload
    def __call__[N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntMatrix[N, D], /
    ) -> TypedArray[tuple[_B, _M_co, N], D]: ...
    @overload
    def __call__[N: int](
        self, other: _IntMatrix[N, Any], /
    ) -> TypedArray[tuple[_B, _M_co, N], Any]: ...
    @overload
    def __call__[B: int, N: int, D: np.dtype](
        self: _BatchMatMul[Any, Any, Any, D], other: _IntBatch[B, N, D], /
    ) -> TypedArray[tuple[int, _M_co, N], D]: ...
    @overload
    def __call__[B: int, N: int](
        self, other: _IntBatch[B, N, Any], /
    ) -> TypedArray[tuple[int, _M_co, N], Any]: ...
    @overload
    def __call__(self, other: _AnyDims, /) -> Any: ...
    @overload
    def __call__(self, other: TypedArray[_ManyDims, Any], /) -> jax.Array: ...

class _MatMul:
    @overload
    def __get__(
        self, obj: StaticArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticArray[tuple[K], D], owner: Any = ..., /
    ) -> _VectorMatMul[K, D]: ...
    @overload
    def __get__[M: int, K: int, D: np.dtype](
        self, obj: StaticArray[tuple[M, K], D], owner: Any = ..., /
    ) -> _MatrixMatMul[M, K, D]: ...
    @overload
    def __get__[B: int, M: int, K: int, D: np.dtype](
        self, obj: StaticArray[tuple[B, M, K], D], owner: Any = ..., /
    ) -> _BatchMatMul[B, M, K, D]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

class _MatrixRMatMul(Generic[_K, _N_co, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedArray[tuple[M, int], D], /
    ) -> TypedArray[tuple[M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _MatrixRMatMul[int, Any, Any], other: TypedArray[tuple[M, int], Any], /
    ) -> TypedArray[tuple[M, _N_co], Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedArray[tuple[int], D], /
    ) -> TypedArray[tuple[_N_co], D]: ...
    @overload
    def __call__(
        self: _MatrixRMatMul[int, Any, Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[_N_co], Any]: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _MatrixRMatMul[int, Any, D], other: TypedArray[tuple[B, M, int], D], /
    ) -> TypedArray[tuple[B, M, _N_co], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _MatrixRMatMul[int, Any, Any], other: TypedArray[tuple[B, M, int], Any], /
    ) -> TypedArray[tuple[B, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...

class _VectorRMatMul(Generic[_K, _DType]):
    @overload
    def __call__[M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: TypedArray[tuple[M, int], D], /
    ) -> TypedArray[tuple[M], D]: ...
    @overload
    def __call__[M: int](
        self: _VectorRMatMul[int, Any], other: TypedArray[tuple[M, int], Any], /
    ) -> TypedArray[tuple[M], Any]: ...
    @overload
    def __call__(
        self: _VectorRMatMul[int, Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[()], Any]: ...
    @overload
    def __call__[B: int, M: int, D: np.dtype](
        self: _VectorRMatMul[int, D], other: TypedArray[tuple[B, M, int], D], /
    ) -> TypedArray[tuple[B, M], D]: ...
    @overload
    def __call__[B: int, M: int](
        self: _VectorRMatMul[int, Any], other: TypedArray[tuple[B, M, int], Any], /
    ) -> TypedArray[tuple[B, M], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...

class _BatchRMatMul(Generic[_B, _K, _N_co, _DType]):
    @overload
    def __call__[D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: TypedArray[tuple[int], D], /
    ) -> TypedArray[tuple[_B, _N_co], D]: ...
    @overload
    def __call__(
        self: _BatchRMatMul[Any, int, Any, Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[_B, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D], other: TypedArray[tuple[M, int], D], /
    ) -> TypedArray[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: TypedArray[tuple[M, int], Any],
        /,
    ) -> TypedArray[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[_B, int, Any, D], other: TypedArray[tuple[_B, M, int], D], /
    ) -> TypedArray[tuple[_B, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[_B, int, Any, Any],
        other: TypedArray[tuple[_B, M, int], Any],
        /,
    ) -> TypedArray[tuple[_B, M, _N_co], Any]: ...
    @overload
    def __call__[M: int, D: np.dtype](
        self: _BatchRMatMul[Any, int, Any, D],
        other: TypedArray[tuple[int, M, int], D],
        /,
    ) -> TypedArray[tuple[int, M, _N_co], D]: ...
    @overload
    def __call__[M: int](
        self: _BatchRMatMul[Any, int, Any, Any],
        other: TypedArray[tuple[int, M, int], Any],
        /,
    ) -> TypedArray[tuple[int, M, _N_co], Any]: ...
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...

class _RMatMul:
    @overload
    def __get__(
        self, obj: StaticArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...
    @overload
    def __get__[K: int, D: np.dtype](
        self, obj: StaticArray[tuple[K], D], owner: Any = ..., /
    ) -> _VectorRMatMul[K, D]: ...
    @overload
    def __get__[K: int, N: int, D: np.dtype](
        self, obj: StaticArray[tuple[K, N], D], owner: Any = ..., /
    ) -> _MatrixRMatMul[K, N, D]: ...
    @overload
    def __get__[B: int, K: int, N: int, D: np.dtype](
        self, obj: StaticArray[tuple[B, K, N], D], owner: Any = ..., /
    ) -> _BatchRMatMul[B, K, N, D]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _MatMulUnknown: ...

# ── Reductions ────────────────────────────────────────────────────────────────

# Without an ``axis``, they give a array with no dimensions.

_A_co = TypeVar("_A_co", bound=int, covariant=True)
_B_co = TypeVar("_B_co", bound=int, covariant=True)
_C_co = TypeVar("_C_co", bound=int, covariant=True)
_One: TypeAlias = Literal[1]

class _ReduceUnknown(Generic[_DTypeT_co]):
    @overload
    def __call__(
        self,
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> TypedArray[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> jax.Array: ...

class _Reduce1D(Generic[_DTypeT_co]):
    @overload
    def __call__(
        self,
        axis: Literal[0, -1] | None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> TypedArray[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -1] | None = ..., *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> jax.Array: ...

class _Reduce2D(Generic[_A_co, _B_co, _DTypeT_co]):
    @overload
    def __call__(
        self,
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> TypedArray[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -2], *, keepdims: Literal[False] = ...
    ) -> TypedArray[tuple[_B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -2], *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_One, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -1], *, keepdims: Literal[False] = ...
    ) -> TypedArray[tuple[_A_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -1], *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_A_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> jax.Array: ...

class _Reduce3D(Generic[_A_co, _B_co, _C_co, _DTypeT_co]):
    @overload
    def __call__(
        self,
        axis: None = ...,
        *,
        keepdims: Literal[False] = ...,
    ) -> TypedArray[tuple[()], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -3], *, keepdims: Literal[False] = ...
    ) -> TypedArray[tuple[_B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[0, -3], *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_One, _B_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -2], *, keepdims: Literal[False] = ...
    ) -> TypedArray[tuple[_A_co, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[1, -2], *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_A_co, _One, _C_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[2, -1], *, keepdims: Literal[False] = ...
    ) -> TypedArray[tuple[_A_co, _B_co], _DTypeT_co]: ...
    @overload
    def __call__(
        self, axis: Literal[2, -1], *, keepdims: Literal[True]
    ) -> TypedArray[tuple[_A_co, _B_co, _One], _DTypeT_co]: ...
    @overload
    def __call__(self, *args: Any, **kwargs: Any) -> jax.Array: ...

class _ReduceToSame:
    """The result has the dtype of the array."""

    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_UnknownShape, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticArray[tuple[A], D], owner: Any = ..., /
    ) -> _Reduce1D[D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B], D], owner: Any = ..., /
    ) -> _Reduce2D[A, B, D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_WithBatch, D], owner: Any = ..., /
    ) -> _ReduceUnknown[D]: ...

class _ReduceToFloat:
    """Like ``_ReduceToSame``, but the dtype is only known for floats."""

    @overload
    def __get__[T: np.inexact](
        self, obj: StaticArray[_UnknownShape, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, T: np.inexact](
        self, obj: StaticArray[tuple[A], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[T]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, T: np.inexact](
        self, obj: StaticArray[tuple[A, B], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, C: int, T: np.inexact](
        self, obj: StaticArray[tuple[A, B, C], np.dtype[T]], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[T]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[Any]]: ...
    @overload
    def __get__[T: np.inexact](
        self, obj: StaticArray[_WithBatch, np.dtype[T]], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[T]]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...

class _ReduceToBool:
    """The result is a bool, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[np.bool]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[np.bool]]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[np.bool]]: ...

class _ReduceToIndex:
    """The result is an index, or an array of them."""

    @overload
    def __get__(
        self, obj: StaticArray[_UnknownShape, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...
    @overload
    def __get__[A: int](
        self, obj: StaticArray[tuple[A], Any], owner: Any = ..., /
    ) -> _Reduce1D[np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int](
        self, obj: StaticArray[tuple[A, B], Any], owner: Any = ..., /
    ) -> _Reduce2D[A, B, np.dtype[Any]]: ...
    @overload
    def __get__[A: int, B: int, C: int](
        self, obj: StaticArray[tuple[A, B, C], Any], owner: Any = ..., /
    ) -> _Reduce3D[A, B, C, np.dtype[Any]]: ...
    @overload
    def __get__(
        self, obj: StaticArray[_WithBatch, Any], owner: Any = ..., /
    ) -> _ReduceUnknown[np.dtype[Any]]: ...

# ── Transposing ───────────────────────────────────────────────────────────────

class _Transposed:
    """The dimensions in reverse."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedArray[_AnyShape, D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[tuple[()], D], owner: Any = ..., /
    ) -> TypedArray[tuple[()], D]: ...
    @overload
    def __get__[A: int, D: np.dtype](
        self, obj: StaticArray[tuple[A], D], owner: Any = ..., /
    ) -> TypedArray[tuple[A], D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedArray[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedArray[tuple[C, B, A], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_WithBatch, D], owner: Any = ..., /
    ) -> TypedArray[_SomeShape, D]: ...

class _MatrixTransposed:
    """The last two dimensions swapped."""

    @overload
    def __get__(self, obj: None, owner: Any = ..., /) -> Self: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_UnknownShape, D], owner: Any = ..., /
    ) -> TypedArray[_AnyShape, D]: ...
    @overload
    def __get__[A: int, B: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B], D], owner: Any = ..., /
    ) -> TypedArray[tuple[B, A], D]: ...
    @overload
    def __get__[A: int, B: int, C: int, D: np.dtype](
        self, obj: StaticArray[tuple[A, B, C], D], owner: Any = ..., /
    ) -> TypedArray[tuple[A, C, B], D]: ...
    @overload
    def __get__[D: np.dtype](
        self, obj: StaticArray[_WithBatch, D], owner: Any = ..., /
    ) -> TypedArray[_SomeShape, D]: ...

# ── Operators ─────────────────────────────────────────────────────────────────

_Number: TypeAlias = complex | np.generic

class _ArithmeticRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(
        self: _ArithmeticRules[_UnknownShape, Any], other: Any, /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]], other: int, /
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _ArithmeticRules[Any, np.dtype[T]], other: float, /
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[_UnknownShape, Any], /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: TypedArray[tuple[()], np.dtype[T]],
        /,
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[()], Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, T: np.number](
        self: _ArithmeticRules[tuple[()], np.dtype[T]],
        other: TypedArray[S, np.dtype[T]],
        /,
    ) -> TypedArray[S, np.dtype[T]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _ArithmeticRules[tuple[()], Any], other: TypedArray[S, Any], /
    ) -> TypedArray[S, Any]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]],
        other: TypedArray[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int], np.dtype[T]],
        other: TypedArray[tuple[int], np.dtype[T]],
        /,
    ) -> TypedArray[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[tuple[int, int], np.dtype[T]],
        other: TypedArray[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedArray[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.number](
        self: _ArithmeticRules[Any, np.dtype[T]], other: TypedArray[Any, np.dtype[T]], /
    ) -> TypedArray[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedArray[_ShapeT_co, Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int], Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _ArithmeticRules[tuple[int, int], Any],
        other: TypedArray[tuple[int, int], Any],
        /,
    ) -> TypedArray[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[Any, Any], /
    ) -> TypedArray[_SomeShape, Any]: ...

class _Arithmetic:
    """The result has the dtype of both, if that is the same."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticArray[S, D], owner: Any = ..., /
    ) -> _ArithmeticRules[S, D]: ...

class _DivisionRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(
        self: _DivisionRules[_UnknownShape, Any], other: Any, /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: float, /
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[_UnknownShape, Any], /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]],
        other: TypedArray[tuple[()], np.dtype[T]],
        /,
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[()], Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, T: np.inexact](
        self: _DivisionRules[tuple[()], np.dtype[T]],
        other: TypedArray[S, np.dtype[T]],
        /,
    ) -> TypedArray[S, np.dtype[T]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _DivisionRules[tuple[()], Any], other: TypedArray[S, Any], /
    ) -> TypedArray[S, Any]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]],
        other: TypedArray[_ShapeT_co, np.dtype[T]],
        /,
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int], np.dtype[T]],
        other: TypedArray[tuple[int], np.dtype[T]],
        /,
    ) -> TypedArray[tuple[int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[tuple[int, int], np.dtype[T]],
        other: TypedArray[tuple[int, int], np.dtype[T]],
        /,
    ) -> TypedArray[tuple[int, int], np.dtype[T]]: ...
    @overload
    def __call__[T: np.inexact](
        self: _DivisionRules[Any, np.dtype[T]], other: TypedArray[Any, np.dtype[T]], /
    ) -> TypedArray[_SomeShape, np.dtype[T]]: ...
    @overload
    def __call__(
        self, other: TypedArray[_ShapeT_co, Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int], Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _DivisionRules[tuple[int, int], Any],
        other: TypedArray[tuple[int, int], Any],
        /,
    ) -> TypedArray[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[Any, Any], /
    ) -> TypedArray[_SomeShape, Any]: ...

class _Division:
    """Like arithmetic, but the result of dividing integers is a float."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticArray[S, D], owner: Any = ..., /
    ) -> _DivisionRules[S, D]: ...

class _ComparisonRules(Generic[_ShapeT_co]):
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(
        self: _ComparisonRules[_UnknownShape], other: Any, /
    ) -> TypedArray[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: _Number, /
    ) -> TypedArray[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedArray[_UnknownShape, Any], /
    ) -> TypedArray[_AnyShape, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[()], Any], /
    ) -> TypedArray[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _ComparisonRules[tuple[()]], other: TypedArray[S, Any], /
    ) -> TypedArray[S, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedArray[_ShapeT_co, Any], /
    ) -> TypedArray[_ShapeT_co, np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int]], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self: _ComparisonRules[tuple[int, int]],
        other: TypedArray[tuple[int, int], Any],
        /,
    ) -> TypedArray[tuple[int, int], np.dtype[np.bool]]: ...
    @overload
    def __call__(
        self, other: TypedArray[Any, Any], /
    ) -> TypedArray[_SomeShape, np.dtype[np.bool]]: ...

class _Comparison:
    """The result is an array of bools."""

    def __get__[S: _AnyShape](
        self, obj: StaticArray[S, Any], owner: Any = ..., /
    ) -> _ComparisonRules[S]: ...

class _BitwiseRules(Generic[_ShapeT_co, _DType]):
    @overload
    def __call__(self, other: _Plain, /) -> jax.Array: ...
    @overload
    def __call__(
        self: _BitwiseRules[_UnknownShape, Any], other: Any, /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__(self, other: bool, /) -> TypedArray[_ShapeT_co, _DType]: ...
    @overload
    def __call__[T: np.integer](
        self: _BitwiseRules[Any, np.dtype[T]], other: int, /
    ) -> TypedArray[_ShapeT_co, np.dtype[T]]: ...
    @overload
    def __call__(self, other: _Number, /) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[_UnknownShape, Any], /
    ) -> TypedArray[_AnyShape, Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _BitwiseRules[Any, D], other: TypedArray[tuple[()], D], /
    ) -> TypedArray[_ShapeT_co, D]: ...
    @overload
    def __call__(
        self, other: TypedArray[tuple[()], Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__[S: _WithBatch, D: np.dtype](
        self: _BitwiseRules[tuple[()], D], other: TypedArray[S, D], /
    ) -> TypedArray[S, D]: ...
    @overload
    def __call__[S: _WithBatch](
        self: _BitwiseRules[tuple[()], Any], other: TypedArray[S, Any], /
    ) -> TypedArray[S, Any]: ...
    @overload
    def __call__[D: np.dtype](
        self: _BitwiseRules[Any, D], other: TypedArray[_ShapeT_co, D], /
    ) -> TypedArray[_ShapeT_co, D]: ...
    @overload
    def __call__(
        self, other: TypedArray[_ShapeT_co, Any], /
    ) -> TypedArray[_ShapeT_co, Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int], Any], other: TypedArray[tuple[int], Any], /
    ) -> TypedArray[tuple[int], Any]: ...
    @overload
    def __call__(
        self: _BitwiseRules[tuple[int, int], Any],
        other: TypedArray[tuple[int, int], Any],
        /,
    ) -> TypedArray[tuple[int, int], Any]: ...
    @overload
    def __call__(
        self, other: TypedArray[Any, Any], /
    ) -> TypedArray[_SomeShape, Any]: ...

class _Bitwise:
    """The result has the dtype of both, if that is the same. Used to combine masks."""

    def __get__[S: _AnyShape, D: np.dtype](
        self, obj: StaticArray[S, D], owner: Any = ..., /
    ) -> _BitwiseRules[S, D]: ...

class StaticArray(jax.Array, Generic[_ShapeT_co, _DTypeT_co]):
    """The base of ``TypedArray``, for type checkers."""

    def delete(self) -> object: ...  # See ``_PlainArray``
    @property
    def shape(self) -> _ShapeT_co: ...
    @property
    def dtype(self) -> _DTypeT_co: ...

    # JAX's types say that these have the shape of the whole array
    def __getitem__(self, key: Any, /) -> jax.Array: ...
    def __iter__(self) -> Iterator[jax.Array]: ...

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

    # JAX's types say that all of these keep the shape
    T: _Transposed
    mT: _MatrixTransposed

    @overload
    def transpose[D: np.dtype](
        self: StaticArray[_UnknownShape, D], /
    ) -> TypedArray[_AnyShape, D]: ...
    @overload
    def transpose[A: int, D: np.dtype](
        self: StaticArray[tuple[A], D], /
    ) -> TypedArray[tuple[A], D]: ...
    @overload
    def transpose[A: int, B: int, D: np.dtype](
        self: StaticArray[tuple[A, B], D], /
    ) -> TypedArray[tuple[B, A], D]: ...
    @overload
    def transpose[A: int, B: int, C: int, D: np.dtype](
        self: StaticArray[tuple[A, B, C], D], /
    ) -> TypedArray[tuple[C, B, A], D]: ...
    @overload
    def transpose(self, *args: Any) -> TypedArray[_SomeShape, _DTypeT_co]: ...

    # Only the number of dimensions is known, as a size of -1 stands for another one
    @overload
    def reshape(self, a: int, /) -> TypedArray[tuple[int], _DTypeT_co]: ...
    @overload
    def reshape(self, a: int, b: int, /) -> TypedArray[tuple[int, int], _DTypeT_co]: ...
    @overload
    def reshape(
        self, a: int, b: int, c: int, /
    ) -> TypedArray[tuple[int, int, int], _DTypeT_co]: ...
    @overload
    def reshape(
        self, a: int, b: int, c: int, d: int, /
    ) -> TypedArray[tuple[int, int, int, int], _DTypeT_co]: ...
    @overload
    def reshape(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def flatten(self, order: str = ...) -> TypedArray[tuple[int], _DTypeT_co]: ...
    def ravel(
        self, *args: Any, **kwargs: Any
    ) -> TypedArray[tuple[int], _DTypeT_co]: ...
    def repeat(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def squeeze(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def swapaxes(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def take(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def view(self, *args: Any, **kwargs: Any) -> jax.Array: ...
    def addressable_data(self, index: int) -> jax.Array: ...
    @overload
    def astype[G: np.generic](
        self, dtype: type[G] | np.dtype[G], copy: bool = ..., device: Any = ...
    ) -> TypedArray[_ShapeT_co, np.dtype[G]]: ...
    @overload
    def astype(self, *args: Any, **kwargs: Any) -> TypedArray[_ShapeT_co, Any]: ...

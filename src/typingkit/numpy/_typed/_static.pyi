"""
Static types
=======
What type checkers see for operations on a ``TypedNDArray``, where NumPy's own types lose
the shape or get it wrong. Only type checkers read this. At runtime, ``TypedNDArray``
extends ``np.ndarray`` itself.

Add a case to ``tests/test_static_1.py`` for each rule. It checks them both with type
checkers and against the arrays that NumPy returns.
"""
# src/typingkit/numpy/_typed/_static.pyi

# These differ from NumPy's types on purpose
# pyright: reportIncompatibleMethodOverride = false

from typing import Any, Never, Protocol, Self, TypeAlias, overload

import numpy as np
from typing_extensions import TypeVar

from typingkit.numpy._typed.ndarray import TypedNDArray

_AnyShape: TypeAlias = tuple[Any, ...]

# Matches only an array whose shape is ``Any``. As that matches every overload, and type
# checkers may pick the first, the first one takes this.
_UnknownShape: TypeAlias = tuple[Never, Never, Never, Never, Never]

_ShapeT_co = TypeVar(
    "_ShapeT_co", bound=tuple[int, ...], default=_AnyShape, covariant=True
)
_DTypeT_co = TypeVar("_DTypeT_co", bound=np.dtype, default=np.dtype, covariant=True)

class _Transposed(Protocol):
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
        self, obj: StaticNDArray[_AnyShape, D], owner: Any = ..., /
    ) -> TypedNDArray[_AnyShape, D]: ...

class _MatrixTransposed(Protocol):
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
        self, obj: StaticNDArray[_AnyShape, D], owner: Any = ..., /
    ) -> TypedNDArray[_AnyShape, D]: ...

class StaticNDArray(np.ndarray[_ShapeT_co, _DTypeT_co]):
    """The base of ``TypedNDArray``, for type checkers."""

    # NumPy's types say that the transposed array has the same shape
    T: _Transposed  # type: ignore[assignment]
    mT: _MatrixTransposed  # type: ignore[assignment]

    @overload  # type: ignore[override]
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
    def transpose(self, /, *axes: Any) -> TypedNDArray[_AnyShape, _DTypeT_co]: ...

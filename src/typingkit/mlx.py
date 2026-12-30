"""
Typed MLX
=======
Needs the ``mlx`` extra: ``pip install "typingkit[mlx]"``. On Linux, MLX also needs either
``mlx[cpu]`` or ``mlx[cuda]``.

Checks the shapes and dtypes of MLX arrays:

    Points = TypedArray[tuple[N, Literal[2]], np.dtype[np.float32]]

    points = Points(mx.zeros((5, 2)))  # Passes, and is the same mx.array
    Points(mx.zeros((5, 3)))  # DimensionError

MLX has no types for its dtypes, so these are NumPy's: ``np.dtype[np.float32]`` stands for
``mx.float32``.
"""
# src/typingkit/mlx.py

# pyright: reportPrivateUsage = false
# Unknown to type checkers if it isn't installed
# pyright: reportMissingImports = false, reportMissingModuleSource = false
# pyright: reportInconsistentConstructor = false, reportUntypedBaseClass = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false

from typing import TYPE_CHECKING, Any, Generic, Self

try:
    import mlx.core as mx  # type: ignore[import-not-found, unused-ignore]
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[mlx]"')
    raise

from typingkit.numpy import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    ShapeError,
    enforce_types,
)
from typingkit.numpy._typed._arrays import ArrayCheck, _DTypeT_co, _ShapeT_co

__all__ = [
    "TypedArray",
    "enforce_types",
    "NDArrayOptions",
    "ShapeError",
    "RankError",
    "DimensionError",
    "DTypeError",
]

if TYPE_CHECKING:

    class TypedArray(mx.array, Generic[_ShapeT_co, _DTypeT_co]):  # type: ignore[misc, unused-ignore]
        """An ``mx.array`` with a shape and dtype."""

        def __new__(cls, array: mx.array, /) -> Self: ...

else:

    class TypedArray(ArrayCheck[_ShapeT_co, _DTypeT_co]):
        """
        Checks an ``mx.array``, and returns it:

            TypedArray[tuple[Literal[3]], np.dtype[np.float32]](mx.zeros(3))
        """

        array_type: Any = mx.array

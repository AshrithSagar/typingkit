"""
Arrays of any library
=======
Needs NumPy, from the ``numpy`` extra: ``pip install "typingkit[numpy]"``.

For arrays that typingkit has no module for, such as those of CuPy:

    from typingkit.arrays import ArrayCheck, DTypeT, ShapeT

    class TypedCuPyArray(ArrayCheck[ShapeT, DTypeT]):
        array_type = cupy.ndarray

    Points = TypedCuPyArray[tuple[N, Literal[2]], np.dtype[np.float32]]

That checks them as ``typingkit.torch`` does: calling ``Points(x)`` checks ``x`` and returns
it, and ``enforce_types`` knows the type too.
"""
# src/typingkit/arrays.py

# pyright: reportPrivateUsage = false

from typingkit.numpy import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    ShapeError,
    enforce_types,
)
from typingkit.numpy._typed._arrays import ArrayCheck
from typingkit.numpy._typed._arrays import _DTypeT_co as DTypeT
from typingkit.numpy._typed._arrays import _ShapeT_co as ShapeT

__all__ = [
    "ArrayCheck",
    "ShapeT",
    "DTypeT",
    "enforce_types",
    "NDArrayOptions",
    "ShapeError",
    "RankError",
    "DimensionError",
    "DTypeError",
]

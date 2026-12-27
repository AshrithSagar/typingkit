"""
Typed NumPy
=======
Needs NumPy, from the ``numpy`` extra: ``pip install "typingkit[numpy]"``.
"""
# src/typingkit/numpy/__init__.py

try:
    import numpy
except ModuleNotFoundError as error:
    error.add_note('Install NumPy with: pip install "typingkit[numpy]"')
    raise

from typingkit.numpy import dims
from typingkit.numpy._typed import TypedNDArray, enforce_shapes
from typingkit.numpy._typed.factory import Shaped
from typingkit.numpy._typed.ndarray import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    ShapeError,
)

__all__ = [
    "numpy",
    "TypedNDArray",
    "enforce_shapes",
    "Shaped",
    "dims",
    "NDArrayOptions",
    "ShapeError",
    "RankError",
    "DimensionError",
    "DTypeError",
]

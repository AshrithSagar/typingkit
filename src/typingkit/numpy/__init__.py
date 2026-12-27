"""
Typed NumPy
=======
"""
# src/typingkit/numpy/__init__.py

import numpy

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

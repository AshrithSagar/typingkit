"""
Typed NumPy core
=======
"""
# src/typingkit/numpy/_typed/__init__.py

from typingkit.numpy._typed import context as context  # Registers how to read arrays
from typingkit.numpy._typed.ndarray import TypedNDArray

__all__ = [
    "TypedNDArray",
]

"""
Typed JAX
=======
Needs the ``jax`` extra: ``pip install "typingkit[jax]"``.

Checks the shapes and dtypes of JAX arrays:

    Points = TypedArray[tuple[N, Literal[2]], np.dtype[np.float32]]

    points = Points(jnp.zeros((5, 2)))  # Passes, and is the same jax.Array
    Points(jnp.zeros((5, 3)))  # ShapeError

In a function under ``jax.jit``, this runs while JAX traces it, not on every call. Shapes
are known then, so they are checked all the same.
"""
# src/typingkit/jax.py

# pyright: reportPrivateUsage = false
# Unknown to type checkers if it isn't installed
# pyright: reportMissingImports = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false
# pyright: reportInconsistentConstructor = false

from typing import TYPE_CHECKING, Any, Self

try:
    import jax.numpy  # type: ignore[import-not-found, unused-ignore]  # pyright: ignore[reportUnusedImport]
    import numpy as np
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[jax]"')
    raise

from typingkit.numpy import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    ShapeError,
    enforce_types,
)
from typingkit.numpy._typed._arrays import (
    ArrayCheck,
    OtherDType,
    _DTypeT_co,
    _ShapeT_co,
)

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
    from typingkit.numpy._typed._static_jax import StaticArray  # pyright: ignore[reportMissingModuleSource]

    class TypedArray(StaticArray[_ShapeT_co, _DTypeT_co]):
        """A ``jax.Array`` with a shape and dtype."""

        def __new__(cls, array: jax.Array, /) -> Self: ...

else:
    # Kinds of the dtypes that JAX adds to those of NumPy, such as bfloat16 and int4
    _KINDS = (np.floating, np.signedinteger, np.unsignedinteger)
    _DTYPES: dict[Any, Any] = {}

    def _other_dtype(dtype: Any) -> Any:
        kind = next((k for k in _KINDS if jax.numpy.issubdtype(dtype, k)), np.generic)
        return OtherDType(dtype.name, type(dtype.name, (kind,), {}), dtype)

    class TypedArray(ArrayCheck[_ShapeT_co, _DTypeT_co]):
        """
        Checks a ``jax.Array``, and returns it:

            TypedArray[tuple[Literal[3]], np.dtype[np.float32]](jnp.zeros(3))
        """

        _array_type_: Any = jax.Array

        @classmethod
        def _is_array_class(cls, tp: type) -> bool:
            # Not those that JAX traces with, for which it depends on the object
            return tp.__module__.startswith("jaxlib.") and issubclass(tp, jax.Array)

        @classmethod
        def _numpy_dtype(cls, array: Any) -> Any:
            dtype = array.dtype
            if dtype.isbuiltin == 1:
                return dtype
            if dtype not in _DTYPES:
                _DTYPES[dtype] = _other_dtype(dtype)
            return _DTYPES[dtype]

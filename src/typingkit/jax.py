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

from typing import TYPE_CHECKING, Any, Literal, Self, TypeAlias, TypeVarTuple

try:
    import jax.numpy  # type: ignore[import-not-found, unused-ignore]  # pyright: ignore[reportUnusedImport]
    import numpy as np
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[jax]"')
    raise

from typing_extensions import TypeVar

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
    "Key",
    "AnyKey",
    "Scalar",
    "ScalarLike",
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
        if jax.numpy.issubdtype(dtype, jax.dtypes.prng_key):
            return OtherDType(str(dtype), jax.dtypes.prng_key)
        kind = next((k for k in _KINDS if jax.numpy.issubdtype(dtype, k)), np.generic)
        return OtherDType(dtype.name, type(dtype.name, (kind,), {}), dtype)

    class TypedArray(ArrayCheck[_ShapeT_co, _DTypeT_co]):
        """
        Checks a ``jax.Array``, and returns it:

            TypedArray[tuple[Literal[3]], np.dtype[np.float32]](jnp.zeros(3))
        """

        array_type: Any = jax.Array

        @classmethod
        def is_array_class(cls, tp: type) -> bool:
            # Not those that JAX traces with, for which it depends on the object
            is_known = tp.__module__.startswith("jaxlib.") or (
                tp.__name__ == "PRNGKeyArray" and tp.__module__.startswith("jax.")
            )
            return is_known and issubclass(tp, jax.Array)

        @classmethod
        def numpy_dtype(cls, array: Any) -> Any:
            dtype = array.dtype
            if isinstance(dtype, np.dtype) and dtype.isbuiltin == 1:
                return dtype
            if dtype not in _DTYPES:
                _DTYPES[dtype] = _other_dtype(dtype)
            return _DTYPES[dtype]


# These can be called to check an array, which those made with ``type`` can't
_Dims = TypeVarTuple("_Dims")
_ScalarDTypeT = TypeVar("_ScalarDTypeT", bound=np.dtype, default=np.dtype)

Key: TypeAlias = TypedArray[tuple[*_Dims], np.dtype[jax.dtypes.prng_key]]
"""
Random keys, as from ``jax.random.key``. ``Key[()]`` is a single one, and ``Key[N]`` what
``jax.random.split`` gives.
"""

type AnyKey[*Dims] = (
    Key[*Dims] | TypedArray[tuple[*Dims, Literal[2, 4]], np.dtype[np.uint32]]
)
"""
The same, or the numbers that ``jax.random.PRNGKey`` gives, which are 2 or 4 for each key.
"""

Scalar: TypeAlias = TypedArray[tuple[()], _ScalarDTypeT]
"""An array without dimensions, as in ``Scalar`` or ``Scalar[np.dtype[np.float32]]``."""

type ScalarLike = Scalar | np.ndarray[tuple[()]] | np.number | np.bool | complex
"""
A number, or an array without dimensions. Also what ``jax.jit`` traces a number with, so use
this instead of ``float`` there. For arrays too, there is ``jax.typing.ArrayLike``.
"""

"""
Typed TensorFlow
=======
Needs the ``tensorflow`` extra: ``pip install "typingkit[tensorflow]"``.

Checks the shapes and dtypes of TensorFlow's tensors:

    Points = TypedTensor[tuple[N, Literal[2]], np.dtype[np.float32]]

    points = Points(tf.zeros((5, 2)))  # Passes, and is the same tf.Tensor
    Points(tf.zeros((5, 3)))  # DimensionError

In a ``tf.function``, this runs while TensorFlow traces it. Sizes that aren't known then
aren't checked.
"""
# src/typingkit/tensorflow.py

# pyright: reportPrivateUsage = false
# Unknown to type checkers if it isn't installed
# pyright: reportMissingImports = false, reportMissingModuleSource = false
# pyright: reportInconsistentConstructor = false, reportUntypedBaseClass = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false

from typing import TYPE_CHECKING, Any, Generic, Self, override

try:
    import tensorflow as tf  # type: ignore[import-not-found, import-untyped, unused-ignore]
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[tensorflow]"')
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
    "TypedTensor",
    "enforce_types",
    "NDArrayOptions",
    "ShapeError",
    "RankError",
    "DimensionError",
    "DTypeError",
]

if TYPE_CHECKING:

    class TypedTensor(tf.Tensor, Generic[_ShapeT_co, _DTypeT_co]):  # type: ignore[misc, unused-ignore]
        """A ``tf.Tensor`` with a shape and dtype."""

        def __new__(cls, tensor: tf.Tensor, /) -> Self: ...

else:

    class TypedTensor(ArrayCheck[_ShapeT_co, _DTypeT_co]):
        """
        Checks a ``tf.Tensor``, and returns it:

            TypedTensor[tuple[Literal[3]], np.dtype[np.float32]](tf.zeros(3))
        """

        array_type: Any = tf.Tensor

        @override
        @classmethod
        def shape_of(cls, array: Any) -> tuple[int | None, ...] | None:
            return None if array.shape.rank is None else tuple(array.shape)

        @override
        @classmethod
        def is_array_class(cls, tp: type) -> bool:
            # Others are of a tf.function, whose shapes may not be known
            return tp.__name__ == "EagerTensor" and issubclass(tp, tf.Tensor)

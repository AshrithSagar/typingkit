"""
Batched
=======
A type of arrays with more dimensions in front.
"""
# src/typingkit/numpy/_typed/batched.py

# pyright: reportPrivateUsage = false

from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Never,
    Unpack,
    cast,
    get_args,
    get_origin,
)

import numpy as np

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._dims import flat_dims
from typingkit.core.generics import unwrap_annotation
from typingkit.numpy._typed._arrays import ArrayCheck

if TYPE_CHECKING:
    # They can't add to the type arguments of a type
    type Batched[Array, *Dims] = Any
else:

    class Batched:
        """
        The arrays of a type, with more dimensions in front:

            Image = TypedNDArray[tuple[Literal[28], Literal[28]], np.dtype[np.uint8]]

            Batched[Image, N]  # TypedNDArray[tuple[N, Literal[28], Literal[28]], ...]
            Batched[Image, *Batch]  # Any number of them

        Works for arrays of every library, and for each one in a union. Type checkers see
        ``Any``, so for a type of your own, better write one that takes the dimensions:
        ``type Image[*Batch] = TypedNDArray[tuple[*Batch, Literal[28], Literal[28]]]``.
        """

        def __new__(cls, *_: Any, **__: Any) -> Never:
            raise TypeError("Batched is only for annotations, as in Batched[Image, N]")

        def __class_getitem__(cls, item: Any) -> Any:
            if not isinstance(item, tuple) or len(item) < 2:
                raise TypeError(
                    "Batched takes a type of arrays and at least one dimension,"
                    + f" as in Batched[Image, N]. Got {item!r}"
                )
            array, *dims = item
            return _with_dims(array, tuple(dims))


def _with_dims(array: Any, dims: tuple[Any, ...]) -> Any:
    if get_origin(array) is Annotated:
        inside = _with_dims(array.__origin__, dims)
        return subscript_origin(Annotated, (inside, *array.__metadata__))
    array = unwrap_annotation(array)
    origin: Any = get_origin(array) or array
    if is_union_origin(origin):
        members = get_args(array)
        return subscript_origin(
            origin,
            tuple(m if m is type(None) else _with_dims(m, dims) for m in members),
        )
    if not isinstance(origin, type) or not issubclass(origin, (np.ndarray, ArrayCheck)):
        raise TypeError(
            f"Batched takes a type of arrays, such as TypedNDArray[tuple[N]]. Got {array!r}"
        )
    args = get_args(array)
    shape = unwrap_annotation(args[0]) if args else Any
    if get_origin(shape) is not tuple:  # Any shape
        shape = tuple[Any, ...]
    old = get_args(shape)
    if len(old) == 2 and old[1] is Ellipsis:
        old = (cast(Any, Unpack)[shape],)
    flat_dims((*dims, *old))  # Raises if several can vary in number
    return subscript_origin(origin, (subscript_origin(tuple, (*dims, *old)), *args[1:]))

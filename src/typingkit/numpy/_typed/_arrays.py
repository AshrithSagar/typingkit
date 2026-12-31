"""
Arrays of other libraries
=======
What ``typingkit.torch``, ``typingkit.jax`` and others share. ``typingkit.arrays`` has it for
more libraries.

Unlike ``TypedNDArray``, these don't have a class of arrays of their own. PyTorch calls a
subclass of its tensors through Python for every operation, which makes them slower, and
JAX has no arrays that can be extended. So calling one of these checks an array, and gives
back that same array.
"""
# src/typingkit/numpy/_typed/_arrays.py

# pyright: reportPrivateUsage = false

from collections.abc import Iterable
from types import GenericAlias
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast, override

import numpy as np
from typing_extensions import TypeVar

from typingkit.core._dims import Size, match_dims
from typingkit.core._matching import has_own_instances
from typingkit.core.generics import (
    RuntimeGeneric,
    _RuntimeGenericAlias,
    alias_info,
    check_bounds,
    get_runtime_args,
)
from typingkit.numpy._typed.ndarray import (
    NDArrayOptions,
    ShapeSpec,
    _dtype_spec,
    _shape_spec,
    shape_dims,
)

if TYPE_CHECKING:  # As for TypedNDArray
    _ShapeT_co = TypeVar(
        "_ShapeT_co", bound=tuple[Any, ...], default=tuple[Any, ...], covariant=True
    )
else:
    _ShapeT_co = TypeVar(
        "_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True
    )
_DTypeT_co = TypeVar("_DTypeT_co", bound=np.dtype, default=np.dtype, covariant=True)


class OtherDType:
    """
    A dtype that isn't NumPy's own, for checking it against an ``np.dtype[...]``.

    ``scalar`` is the type of its scalars, or one made up to say what kind it is.
    """

    def __init__(self, name: str, scalar: type, numpy: np.dtype | None = None) -> None:
        self.name: str = name
        self.type: type = scalar
        self.numpy: np.dtype | None = numpy

    @override
    def __eq__(self, other: object) -> bool:
        try:
            return self.numpy is not None and self.numpy == np.dtype(cast(Any, other))
        except TypeError:
            return False

    @override
    def __hash__(self) -> int:
        return hash(self.name)

    @override
    def __str__(self) -> str:
        return self.name


# Those that other libraries have too, by their usual names
_NAMES = frozenset(
    (
        "bool uint8 uint16 uint32 uint64 int8 int16 int32 int64"
        + " float16 float32 float64 complex64 complex128"
    ).split()
)
_KINDS = {  # Of others, such as bfloat16 and int4
    "bfloat": np.floating,
    "float": np.floating,
    "uint": np.unsignedinteger,
    "int": np.signedinteger,
    "complex": np.complexfloating,
}
_others: dict[Any, OtherDType] = {}


def dtype_by_name(dtype: Any) -> Any:
    """What NumPy has for ``dtype`` of another library, going by its name."""
    is_numpy = isinstance(dtype, np.dtype)
    if is_numpy and dtype.isbuiltin == 1:
        return dtype
    known = _others.get(dtype)
    if known is not None:
        return known
    # Such as "mlx.core.float32"
    name: Any = getattr(dtype, "name", None)
    if not isinstance(name, str):
        name = str(dtype).rpartition(".")[2]
    name = name.removesuffix("_")  # As in bool_
    if name in _NAMES:
        same = np.dtype(name)
        found = OtherDType(name, same.type, same)
    else:
        kinds = (kind for start, kind in _KINDS.items() if name.startswith(start))
        scalar: Any = type(name, (next(kinds, np.generic),), {})
        found = OtherDType(name, scalar, dtype if is_numpy else None)
    _others[dtype] = found
    return found


class ArrayCheck(  # type: ignore[type-var]
    RuntimeGeneric[_ShapeT_co, _DTypeT_co],
    options=NDArrayOptions(),
):
    """
    Base of the types that stand for the arrays of a library:

        class TypedArray(ArrayCheck[ShapeT, DTypeT]):
            array_type = library.Array

        TypedArray[tuple[Literal[3]], np.dtype[np.float32]](x)  # Checks x, and returns it

    There are no objects of these, other than to look at an array while checking it. An
    array needs a ``shape`` and a ``dtype``. Override a method if those are unusual.
    """

    array_type: ClassVar[Any]
    """The class of the arrays."""
    _runtime_checks_bare_calls_: bool = False  # ``__new__`` does

    _array: Any = None

    def __new__(cls, array: Any, /) -> Any:
        parameters = cast(Any, cls).__parameters__
        return cls.__runtime_generic_call__(
            _RuntimeGenericAlias(cls, parameters), array
        )

    @classmethod
    def numpy_dtype(cls, array: Any) -> Any:
        """The dtype of ``array``, as NumPy has it. Goes by its name if it isn't NumPy's."""
        return dtype_by_name(array.dtype)

    @classmethod
    def shape_of(cls, array: Any) -> tuple[int | None, ...] | None:
        """The shape of ``array``. None for a size that isn't known yet, or for all."""
        return tuple(array.shape)

    @classmethod
    def is_array_class(cls, tp: type) -> bool:
        """Whether every object of the class ``tp`` is such an array, for sure."""
        array: Any = cls.array_type
        return has_own_instances(array) and issubclass(tp, array)

    @override
    @classmethod
    def __runtime_generic_call__(cls, alias: Any, array: Any, /) -> Any:
        view = cls.__runtime_generic_view__(array)
        if cls.__runtime_generic_options__().validate:
            check_bounds(alias_info(alias))
            view.__runtime_generic_validate__(alias)
        return array

    @override
    @classmethod
    def __runtime_generic_stands_for__(cls, value: Any) -> bool:
        return isinstance(value, cls.array_type)

    @override
    @classmethod
    def __runtime_generic_plain_type__(cls) -> Any:
        return cls.array_type

    @override
    @classmethod
    def __runtime_generic_view__(cls, value: Any) -> Self:
        if not isinstance(value, cls.array_type):
            name = f"{cls.array_type.__module__}.{cls.array_type.__name__}"
            raise TypeError(f"expected a {name}, got {type(value).__name__!r}")
        view = object.__new__(cls)
        view._array = value
        return view

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        info = alias_info(alias)
        options: Any = self.__runtime_generic_options__()
        if getattr(options, "validate_shape", True):
            spec, shape = known_part(_shape_spec(info), self.shape_of(self._array))
            spec.validate(shape)
            spec.validate_in_context(shape)
        if getattr(options, "validate_dtype", True):
            dtype = _dtype_spec(info)
            if dtype.expected is not np.dtype:  # Which is any, so it may have none
                actual = self.numpy_dtype(self._array)
                dtype.validate(actual)
                dtype.validate_in_context(actual)

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, Size]]:
        dims = shape_dims(get_runtime_args(alias)[0])
        spec, shape = known_part(ShapeSpec(dims), self.shape_of(self._array))
        # Otherwise validation raises RankError
        for dim, size, _ in match_dims(spec.dims, shape) or ():
            yield dim, size


def known_part(
    spec: ShapeSpec, shape: tuple[int | None, ...] | None
) -> tuple[ShapeSpec, tuple[int, ...]]:
    """
    ``shape`` and what it has to be, without the sizes that aren't known. An array may have
    those while a library only looks at how it is used, as in ``tf.function``.
    """
    if shape is None:
        return ShapeSpec(()), ()
    sizes: Any = shape
    if None not in shape:
        return spec, sizes
    found = match_dims(spec.dims, sizes)
    if found is None:
        return spec, sizes  # Has another number of dimensions
    dims: list[Any] = []
    known: list[int] = []
    for dim, size, _ in found:
        if isinstance(size, tuple):
            if None not in cast(tuple[int | None, ...], size):
                dims.append(dim)
                known.extend(size)
        elif cast(int | None, size) is not None:
            dims.append(dim)
            known.append(size)
    return ShapeSpec(tuple(dims)), tuple(known)

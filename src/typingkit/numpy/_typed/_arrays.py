"""
Arrays of other libraries
=======
What ``typingkit.torch`` and ``typingkit.jax`` share.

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


class ArrayCheck(  # type: ignore[type-var]
    RuntimeGeneric[_ShapeT_co, _DTypeT_co],
    options=NDArrayOptions(),
):
    """
    Base of the types that stand for the arrays of a library. There are no objects of
    these, other than to look at an array while checking it.
    """

    # The class of the arrays
    _array_type_: ClassVar[Any]
    _runtime_checks_bare_calls_: bool = False  # ``__new__`` does

    _array: Any = None

    def __new__(cls, array: Any, /) -> Any:
        parameters = cast(Any, cls).__parameters__
        return cls.__runtime_generic_call__(
            _RuntimeGenericAlias(cls, parameters), array
        )

    @classmethod
    def _numpy_dtype(cls, array: Any) -> Any:
        """The dtype of ``array``, as NumPy has it."""
        return array.dtype

    @classmethod
    def _is_array_class(cls, tp: type) -> bool:
        """Whether every object of the class ``tp`` is such an array, for sure."""
        array: Any = cls._array_type_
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
        return isinstance(value, cls._array_type_)

    @override
    @classmethod
    def __runtime_generic_plain_type__(cls) -> Any:
        return cls._array_type_

    @override
    @classmethod
    def __runtime_generic_view__(cls, value: Any) -> Self:
        if not isinstance(value, cls._array_type_):
            name = f"{cls._array_type_.__module__}.{cls._array_type_.__name__}"
            raise TypeError(f"expected a {name}, got {type(value).__name__!r}")
        view = object.__new__(cls)
        view._array = value
        return view

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        info = alias_info(alias)
        options: Any = self.__runtime_generic_options__()
        if getattr(options, "validate_shape", True):
            spec, shape = _shape_spec(info), tuple(self._array.shape)
            spec.validate(shape)
            spec.validate_in_context(shape)
        if getattr(options, "validate_dtype", True):
            _dtype_spec(info).validate(self._numpy_dtype(self._array))

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, Size]]:
        dims = shape_dims(get_runtime_args(alias)[0])
        # Otherwise validation raises RankError
        for dim, size, _ in match_dims(dims, tuple(self._array.shape)) or ():
            yield dim, size

"""
Context binding
=======
Manages TypeVar binding contexts for shape validation. ``typingkit.core._binding`` does
most of it, and this adds what it needs to know about arrays.
"""
# src/typingkit/numpy/_typed/context.py

# pyright: reportPrivateUsage = false

from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar, ParamSpec, cast, get_args, get_origin, override

import numpy as np
from typing_extensions import TypeVar, deprecated

from typingkit.core._binding import Parsed, register_reader, with_checks
from typingkit.core._dimexpr import DimExpr, _resolve_dim
from typingkit.core._options import RuntimeOptions
from typingkit.core.generics import (
    RuntimeGeneric,
    _get_class_options,
    is_specialised,
    unwrap_annotation,
)
from typingkit.numpy._typed._arrays import ArrayCheck
from typingkit.numpy._typed.ndarray import (
    DimensionError,
    DTypeSpec,
    ShapeSpec,
    TypedNDArray,
    shape_dims,
)

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


def _extract_shape_dims(annotation: Any) -> tuple[Any, ...] | None:
    """Return shape dimension spec tuple[...] from TypedNDArray annotation."""

    origin = get_origin(annotation)
    if origin is None:
        return None

    args = get_args(annotation)
    if not args:
        return None

    # Other generic classes may have a shape too, but only if it is written as one
    is_array = isinstance(origin, type) and issubclass(origin, (np.ndarray, ArrayCheck))
    if not is_array and get_origin(unwrap_annotation(args[0])) is not tuple:
        return None

    return tuple(_evaluate_dimexpr(dim) for dim in shape_dims(args[0]))


def _evaluate_dimexpr(dim: Any) -> Any:
    """Evaluate ``dim`` if it is a ``DimExpr``; other dimensions are left as they are."""
    dim = unwrap_annotation(dim)
    origin = get_origin(dim)
    if isinstance(origin, type) and issubclass(origin, DimExpr):
        return _resolve_dim(dim)
    return dim


_ARRAYS: frozenset[type] = frozenset({np.ndarray, TypedNDArray})


class _Array(Parsed):
    """An array, of NumPy or another library, or something else with a shape."""

    size_error: ClassVar[type[Exception]] = DimensionError

    def __init__(self, annotation: Any, dims: tuple[Any, ...]) -> None:
        super().__init__(annotation)
        # Not for np.ndarray
        self.has_options: bool = is_specialised(annotation, RuntimeGeneric)
        self.is_array_check: bool = is_specialised(annotation, ArrayCheck)
        self.is_certain: bool = is_specialised(annotation, (np.ndarray, ArrayCheck))
        self.shape: ShapeSpec = ShapeSpec(dims)
        # The sizes to compare with those of other values, and their indices
        self.sizes: list[tuple[int, Any]] = [*self.shape.typevars, *self.shape.computed]
        args = get_args(annotation)
        self.dtype: DTypeSpec | None = DTypeSpec(args[1]) if len(args) > 1 else None
        self.typevars: Sequence[tuple[int, TypeVar]] = self.shape.typevars
        # Whether nothing else has to be known to accept an array of NumPy
        self.is_quick: bool = (
            self.is_certain
            and not self.is_array_check
            and self.shape.is_simple
            and not self.shape.computed
            and (not self.has_options or self._checks_everything())
        )

    def _checks_everything(self) -> bool:
        options = _get_class_options(self.origin)
        return (
            options.validate
            and getattr(options, "validate_shape", True)
            and getattr(options, "validate_dtype", True)
        )

    @override
    def shape_if_right(self, value: Any) -> tuple[int, ...] | None:
        if (
            not self.is_quick
            # Others may have a shape that is something else
            or type(value) not in _ARRAYS
            or RuntimeOptions.is_overridden()
            # The dtype is mostly the same one
            or (self.dtype is not None and value.dtype is not self.dtype.accepted)
        ):
            return None
        shape: tuple[int, ...] = value.shape
        return shape if self.shape.accepts(shape) else None

    @property
    @override
    def dims(self) -> tuple[Any, ...]:
        return self.shape.dims

    @override
    def check(self, value: Any) -> Iterable[tuple[Any, int, int | None]]:
        try:
            shape = value.shape
        except AttributeError:
            return ()
        check_shape = check_dtype = True
        if self.has_options:
            options = self.origin.__runtime_generic_options__()
            check_shape = options.validate and getattr(options, "validate_shape", True)
            check_dtype = options.validate and getattr(options, "validate_dtype", True)
        if check_dtype and self.dtype is not None:
            if isinstance(value, (np.ndarray, np.generic)):
                self.dtype.validate(cast(np.ndarray, value).dtype)
            elif self.is_array_check and self.accepts(value):
                self.dtype.validate(self.origin._numpy_dtype(value))
        if not check_shape:
            return ()
        self.shape.validate(shape)
        rank = len(shape)  # 0 has none of the sizes in tuple[N, ...]
        return [(dim, shape[i], i) for i, dim in self.sizes if i < rank]


def read_array(annotation: Any) -> _Array | None:
    """Read the annotation of something with a shape."""
    dims = _extract_shape_dims(annotation)
    return None if dims is None else _Array(annotation, dims)


register_reader(read_array)


# In one string, as Mypy doesn't read others
@deprecated(
    "enforce_shapes will be removed in 0.6.0. Use enforce_types instead, or enforce_types(checker=None) for the closest behaviour."
)
def enforce_shapes(func: Callable[P, R]) -> Callable[P, R]:
    """
    Deprecated: use ``enforce_types``, which checks every annotation. With
    ``checker=None``, it is the closest to this one.

    Decorator to automatically validate TypeVar shape bindings.

    - Works on methods and on plain functions
    - Checks arrays, ``Sized`` containers and dataclasses, which may share sizes
    - Class-level TypeVars (from Generic[T]) are bound per-instance, persist across calls
    - Method-level TypeVars are validated per-call only, local to single invocation
    - Validates both parameter and return types, dtypes included
    - Checks nothing while ``RuntimeOptions`` has ``validate=False``
    """

    return with_checks(func)

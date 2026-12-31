"""
Context binding
=======
Reads annotations with arrays, for ``typingkit.core._binding`` to bind the sizes in them.
"""
# src/typingkit/numpy/_typed/context.py

# pyright: reportPrivateUsage = false

from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any, ClassVar, cast, get_args, get_origin, override

import numpy as np

from typingkit.core._dimexpr import DimExpr, _resolve_dim, is_computed
from typingkit.core._dims import DTypeOf, Found, exact_dims, map_dims, quick_dims
from typingkit.core._options import RuntimeOptions
from typingkit.core._parsed import Parsed, QuickShape, Scalars, register_reader
from typingkit.core.generics import (
    RuntimeGeneric,
    _get_class_options,
    is_specialised,
    unwrap_annotation,
)
from typingkit.numpy._typed._arrays import ArrayCheck, known_part
from typingkit.numpy._typed.ndarray import (
    DimensionError,
    DTypeError,
    DTypeSpec,
    ShapeSpec,
    TypedNDArray,
    _scalars,
    scalar_of,
    shape_dims,
)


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

    return map_dims(_evaluate_dimexpr, shape_dims(args[0]))


def _evaluate_dimexpr(dim: Any) -> Any:
    """Evaluate ``dim`` if it is a ``DimExpr``; other dimensions are left as they are."""
    dim = unwrap_annotation(dim)
    origin = get_origin(dim)
    if isinstance(origin, type) and issubclass(origin, DimExpr):
        return _resolve_dim(dim)
    return dim


def _function(method: Any) -> Any:
    return method.__func__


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
        args = get_args(annotation)
        self.dtype: DTypeSpec | None = DTypeSpec(args[1]) if len(args) > 1 else None
        self.dtype_of: DTypeOf | None = (
            None if self.dtype is None else self.dtype.variable
        )
        self.typevars: Sequence[tuple[Any, Any]] = self.shape.typevars
        # Whether nothing else has to be known to accept an array of NumPy
        self.is_quick: bool = (
            self.is_certain
            and not self.is_array_check
            and self.shape.is_simple
            and not self.shape.computed
            and self.dtype_of is None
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
    def quick_shape(self) -> QuickShape | None:
        # What is computed is checked apart
        flat = exact_dims(self.shape.dims)
        others = tuple(Any if is_computed(dim) else dim for dim in flat)
        if not ShapeSpec(others).is_simple or not self.is_certain:
            return None
        if self.has_options and not self._checks_everything():
            return None
        dims = quick_dims(self.shape.dims)
        if self.is_array_check:
            origin = self.origin
            if self.dtype is not None and not hasattr(origin.array_type, "dtype"):
                return None  # It may call that something else
            is_usual = _function(origin.shape_of) is _function(ArrayCheck.shape_of)
            shape_of = None if is_usual else origin.shape_of
            return QuickShape(
                None,
                self.dtype,
                dims,
                origin.is_array_class,
                shape_of,
                self.dtype_of,
                _scalars_for(origin),
            )
        scalars = _scalars, scalar_of
        return QuickShape(_ARRAYS, self.dtype, dims, None, None, self.dtype_of, scalars)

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
    def check(self, value: Any) -> Iterable[Found]:
        shape: Any
        is_array_check = self.is_array_check and self.accepts(value)
        if is_array_check:
            shape = self.origin.shape_of(value)
        else:
            try:
                shape = value.shape
            except AttributeError:
                return ()
        check_shape = check_dtype = True
        if self.has_options:
            options = self.origin.__runtime_generic_options__()
            check_shape = options.validate and getattr(options, "validate_shape", True)
            check_dtype = options.validate and getattr(options, "validate_dtype", True)
        found: list[Found] = []
        if check_dtype and self.dtype is not None:
            dtype: Any = None
            if isinstance(value, (np.ndarray, np.generic)):
                dtype = cast(np.ndarray, value).dtype
                self.dtype.validate(dtype)
            elif is_array_check:
                dtype = self.origin.numpy_dtype(value)
                self.dtype.validate(dtype)
                self.dtype.saw(getattr(value, "dtype", None))
            if self.dtype_of is not None and dtype is not None:
                found.append((self.dtype_of, scalar_of(dtype), None))
        if not check_shape:
            return found
        spec = self.shape
        if is_array_check:
            spec, shape = known_part(spec, shape)
        spec.validate(shape)
        return [*spec.sizes_in(shape), *found]

    @override
    def error_for(self, dim: Any) -> type[Exception]:
        return DTypeError if isinstance(dim, DTypeOf) else self.size_error


@lru_cache(maxsize=128)
def _scalars_for(cls: Any) -> Scalars:
    """The same for the dtypes that the arrays of ``cls`` have."""
    known: dict[Any, Any] = {}

    class _WithDType:
        """All of an array that ``numpy_dtype`` needs."""

        def __init__(self, dtype: Any) -> None:
            self.dtype: Any = dtype

    def scalar(dtype: Any) -> Any:
        try:
            found = known[dtype] = scalar_of(cls.numpy_dtype(_WithDType(dtype)))
        except Exception:  # Any, if it needs more of the array
            return None
        return found

    return known, scalar


def read_array(annotation: Any) -> _Array | None:
    """Read the annotation of something with a shape."""
    dims = _extract_shape_dims(annotation)
    return None if dims is None else _Array(annotation, dims)


register_reader(read_array)

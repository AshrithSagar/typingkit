"""
Context binding
=======
Manages TypeVar binding contexts for shape validation.
"""
# src/typingkit/numpy/_typed/context.py

# pyright: reportPrivateUsage = false

import inspect
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import (
    Any,
    Callable,
    ParamSpec,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
from typing_extensions import TypeVar

from typingkit.core._options import RuntimeOptions
from typingkit.core.generics import RuntimeGeneric
from typingkit.numpy._typed.dimexpr import DimExpr, _resolve_dim
from typingkit.numpy._typed.ndarray import (
    DimensionError,
    _validate_dtype,
    _validate_shape,
)

# Class-level bindings by ``id`` of the instance, since instances may be unhashable
_instance_bindings: dict[int, tuple[weakref.ref[Any], dict[TypeVar, int]]] = {}

# Context variables

_method_typevar_context = ContextVar[dict[TypeVar, int]](
    "_method_typevar_context", default=dict[TypeVar, int]()
)
_active_class_context = ContextVar[dict[TypeVar, int]](
    "_active_class_context", default=dict[TypeVar, int]()
)

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


_BASE_OPTIONS = RuntimeOptions()


def _enabled_checks(annotation: Any) -> tuple[bool, bool]:
    """
    Whether to check the shape, and the dtype, by the options in effect for the
    annotated class.
    """
    origin = get_origin(annotation)
    if not (isinstance(origin, type) and issubclass(origin, RuntimeGeneric)):
        return True, True  # Such as np.ndarray, which has no options
    options = origin.__runtime_generic_options__()
    return (
        options.validate and getattr(options, "validate_shape", True),
        options.validate and getattr(options, "validate_dtype", True),
    )


def _extract_shape_dims(annotation: Any) -> tuple[Any, ...] | None:
    """Return shape dimension spec tuple[...] from TypedNDArray annotation."""

    origin = get_origin(annotation)
    if origin is None:
        return None

    args = get_args(annotation)
    if not args:
        return None

    shape_spec = args[0]
    if get_origin(shape_spec) is not tuple:
        return None

    return tuple(_evaluate_dimexpr(dim) for dim in get_args(shape_spec))


def _check_array_dtype(annotation: Any, value: Any) -> None:
    """Check the dtype of an array against its annotation, if that has one."""
    args = get_args(annotation)
    if len(args) > 1 and isinstance(value, np.ndarray):
        _validate_dtype(args[1], cast(np.ndarray, value).dtype)


@contextmanager
def _noting(note: str) -> Iterator[None]:
    """Add ``note`` to an error raised in the block."""
    try:
        yield
    except Exception as error:
        error.add_note(note)
        raise


def _evaluate_dimexpr(dim: Any) -> Any:
    """Evaluate ``dim`` if it is a ``DimExpr``; other dimensions are left as they are."""
    origin = get_origin(dim)
    if isinstance(origin, type) and issubclass(origin, DimExpr):
        return _resolve_dim(dim)
    return dim


def _validate_and_bind(
    *,
    shape_dims: tuple[Any, ...],
    actual_shape: tuple[int, ...],
    owner_cls: type,
    func_name: str,
    param_name: str | None,
    class_context: dict[TypeVar, int],
    method_context: dict[TypeVar, int],
) -> None:
    """
    Performs:
    1. Structural validation (_validate_shape)
    2. TypeVar binding + consistency checks
    """

    # Structural validation (Literal, int, rank, repeated TypeVar)
    _validate_shape(shape_dims, actual_shape)

    for dim_idx, dim in enumerate(shape_dims):
        if not isinstance(dim, TypeVar):
            continue
        if dim_idx >= len(actual_shape):
            continue

        actual_dim = actual_shape[dim_idx]
        is_class_level = _is_class_level_typevar(dim, owner_cls)
        context = class_context if is_class_level else method_context

        if dim in context:
            expected_dim = context[dim]
            if actual_dim != expected_dim:
                level = "class" if is_class_level else "method"
                location = (
                    f"parameter `{param_name}`"
                    if param_name is not None
                    else "return value"
                )
                raise DimensionError(
                    f"In {func_name}(...), {location} "
                    + f"dimension {dim_idx} [{dim}] "
                    + f"expected {expected_dim} ({level}-level binding), "
                    + f"got {actual_dim}"
                )
        else:
            context[dim] = actual_dim


def _is_class_level_typevar(typevar: TypeVar, owner_cls: type) -> bool:
    """Check if a TypeVar is bound at class level vs method level."""
    cls_params = getattr(owner_cls, "__parameters__", ())
    return typevar in cls_params


def _get_instance_class_context(instance: Any) -> dict[TypeVar, int]:
    """
    Get or create the class-level TypeVar bindings of an instance.

    They are dropped when the instance is, so a new object that reuses its ``id``
    starts afresh. Without weak reference support (``__slots__`` classes that don't
    list ``__weakref__``), bindings can't be tracked and last for one call only.
    """
    if not getattr(type(instance), "__parameters__", ()):
        return {}  # Not generic, so nothing binds at class level

    key = id(instance)
    if (entry := _instance_bindings.get(key)) is not None:
        return entry[1]

    def release(ref: weakref.ref[Any]) -> None:
        if (entry := _instance_bindings.get(key)) is not None and entry[0] is ref:
            _instance_bindings.pop(key)

    bindings = dict[TypeVar, int]()
    try:
        ref = weakref.ref(instance, release)
    except TypeError:
        return bindings
    return _instance_bindings.setdefault(key, (ref, bindings))[1]


def enforce_shapes(func: Callable[P, R]) -> Callable[P, R]:
    """
    Decorator to automatically validate TypeVar shape bindings.
    - Works on methods and on plain functions
    - Class-level TypeVars (from Generic[T]) are bound per-instance, persist across calls
    - Method-level TypeVars are validated per-call only, local to single invocation
    - Validates both parameter and return types, dtypes included
    - Checks nothing while ``RuntimeOptions`` has ``validate=False``
    """

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not RuntimeOptions.resolve(_BASE_OPTIONS).validate:
            return func(*args, **kwargs)

        hints = get_type_hints(func, include_extras=True)
        sig = inspect.signature(func)
        bound_args = sig.bind(*args, **kwargs)
        bound_args.apply_defaults()

        # The instance for a method. For a plain function it is just an argument,
        # whose class rarely declares the function's TypeVars, so none bind to it.
        owner: Any = next(iter(bound_args.arguments.values()), None)
        owner_cls: type[Any] = type(owner)
        class_context = _get_instance_class_context(owner)
        method_context = dict[TypeVar, int]()

        # Validate arguments
        for param_name, param_value in bound_args.arguments.items():
            if param_name == "self":
                continue
            if param_name not in hints:
                continue
            if not hasattr(param_value, "shape"):
                continue

            annotation = hints[param_name]
            shape_dims = _extract_shape_dims(annotation)
            if shape_dims is None:
                continue

            check_shape, check_dtype = _enabled_checks(annotation)
            if check_dtype:
                with _noting(f"In {func.__name__}(...), parameter `{param_name}`"):
                    _check_array_dtype(annotation, param_value)
            if not check_shape:
                continue

            _validate_and_bind(
                shape_dims=shape_dims,
                actual_shape=param_value.shape,
                owner_cls=owner_cls,
                func_name=func.__name__,
                param_name=param_name,
                class_context=class_context,
                method_context=method_context,
            )

        # Execute function with active contexts
        method_token = _method_typevar_context.set(method_context)
        class_token = _active_class_context.set(class_context)
        try:
            result = func(*args, **kwargs)
        finally:
            _method_typevar_context.reset(method_token)
            _active_class_context.reset(class_token)

        # Validate return
        if "return" in hints and result is not None and hasattr(result, "shape"):
            annotation = hints["return"]
            shape_dims = _extract_shape_dims(annotation)
            actual_shape = getattr(result, "shape")
            check_shape, check_dtype = _enabled_checks(annotation)
            if shape_dims is not None and check_dtype:
                with _noting(f"In {func.__name__}(...), return value"):
                    _check_array_dtype(annotation, result)
            if shape_dims is not None and check_shape:
                _validate_and_bind(
                    shape_dims=shape_dims,
                    actual_shape=actual_shape,
                    owner_cls=owner_cls,
                    func_name=func.__name__,
                    param_name=None,
                    class_context=class_context,
                    method_context=method_context,
                )

        return result

    return wrapper

"""
Context binding
=======
Manages TypeVar binding contexts for shape validation.
"""
# src/typingkit/numpy/_typed/context.py

# pyright: reportPrivateUsage = false

import inspect
import weakref
from collections.abc import Iterable, Iterator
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

from typingkit._compat import is_union_origin
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    SizeError,
    describe_lengths,
    is_length_allowed,
)
from typingkit.core.dataclass import SizedDataclass
from typingkit.core.generics import RuntimeGeneric, generic_member
from typingkit.numpy._typed.dimexpr import (
    DimExpr,
    _resolve_dim,
    computed_constraint,
    is_computed,
)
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


def _is_container(annotation: Any) -> bool:
    """Whether ``annotation`` is a ``Sized`` container or dataclass."""
    origin = get_origin(annotation)
    return (
        isinstance(origin, type)
        and issubclass(origin, RuntimeGeneric)
        and (origin._runtime_view_of_ is not None or issubclass(origin, SizedDataclass))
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


class _Call:
    """One call of a function under ``enforce_shapes``, and the sizes bound in it."""

    __slots__: tuple[str, ...] = (
        "func_name",
        "owner_cls",
        "class_context",
        "method_context",
        "computed",
    )

    def __init__(self, func_name: str, owner: Any) -> None:
        self.func_name: str = func_name
        self.owner_cls: type = type(owner)
        self.class_context: dict[TypeVar, int] = _get_instance_class_context(owner)
        self.method_context: dict[TypeVar, int] = {}
        # Sizes to check when every TypeVar is bound: what they are of, the annotated
        # size, the actual one, and the error to raise
        self.computed: list[tuple[str, Any, int, type[DimensionError | SizeError]]] = []

    @contextmanager
    def checks(self) -> Iterator[None]:
        """
        Check the computed sizes at the end of the block. If a check fails, undo what
        the block bound to the instance.
        """
        before = self.class_context.copy()
        try:
            yield
            self._check_computed()
        except BaseException:
            self.class_context.clear()
            self.class_context.update(before)
            raise

    def check(self, value: Any, annotation: Any, where: str) -> None:
        """Check ``value`` against its annotation, and bind the TypeVars in that."""
        if is_union_origin(get_origin(annotation)):
            annotation = generic_member(annotation, value, (np.ndarray, RuntimeGeneric))
        if _is_container(annotation):
            self._check_container(value, annotation, where)
        elif hasattr(value, "shape"):
            self._check_array(value, annotation, where)

    def _check_array(self, value: Any, annotation: Any, where: str) -> None:
        shape_dims = _extract_shape_dims(annotation)
        if shape_dims is None:
            return
        check_shape, check_dtype = _enabled_checks(annotation)
        with _noting(f"In {self.func_name}(...), {where}"):
            if check_dtype:
                _check_array_dtype(annotation, value)
            if check_shape:
                # Literal, int, rank, repeated TypeVar
                _validate_shape(shape_dims, value.shape)
        if check_shape:
            self._bind(zip(shape_dims, value.shape), where, DimensionError)

    def _check_container(self, value: Any, annotation: Any, where: str) -> None:
        try:
            view = get_origin(annotation).__runtime_generic_view__(value)
        except TypeError:
            return  # Something else, which is up to type checkers
        options = view.__runtime_generic_options__()
        if not options.validate:
            return
        with _noting(f"In {self.func_name}(...), {where}"):
            view.__runtime_generic_validate__(annotation)
        if getattr(options, "validate_length", True):
            self._bind(view.__runtime_generic_sizes__(annotation), where, SizeError)

    def _bind(
        self,
        sizes: Iterable[tuple[Any, int]],
        where: str,
        error: type[DimensionError | SizeError],
    ) -> None:
        """Bind each TypeVar to its size, or compare it to the size it has already."""
        for index, (dim, actual) in enumerate(sizes):
            what = f"{where} dimension {index}" if error is DimensionError else where
            if is_computed(dim):
                self.computed.append((what, dim, actual, error))
            if not isinstance(dim, TypeVar):
                continue
            is_class_level = _is_class_level_typevar(dim, self.owner_cls)
            context = self.class_context if is_class_level else self.method_context
            expected = context.setdefault(dim, actual)
            if actual != expected:
                level = "class" if is_class_level else "method"
                raise error(
                    f"In {self.func_name}(...), {what} [{dim}] "
                    + f"expected {expected} ({level}-level binding), "
                    + f"got {actual}"
                )

    def _check_computed(self) -> None:
        for what, dim, actual, error in self.computed:
            sizes = self.class_context | self.method_context
            constraint = computed_constraint(dim, sizes)
            if constraint is not None and not is_length_allowed(actual, constraint):
                raise error(
                    f"In {self.func_name}(...), {what} "
                    + f"expected {describe_lengths(constraint)}, got {actual}"
                )
        self.computed.clear()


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
    - Checks arrays, ``Sized`` containers and dataclasses, which may share sizes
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

        # The instance, if this is a method: the first argument, not annotated
        first, owner = next(iter(bound_args.arguments.items()), ("", None))
        if first != "self" and first in hints:
            owner = None
        call = _Call(func.__name__, owner)

        with call.checks():
            for name, value in bound_args.arguments.items():
                if name in hints:
                    call.check(value, hints[name], f"parameter `{name}`")

        # Execute function with active contexts
        method_token = _method_typevar_context.set(call.method_context)
        class_token = _active_class_context.set(call.class_context)
        try:
            result = func(*args, **kwargs)
        finally:
            _method_typevar_context.reset(method_token)
            _active_class_context.reset(class_token)

        if "return" in hints:
            with call.checks():
                call.check(result, hints["return"], "return value")

        return result

    return wrapper

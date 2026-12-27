"""
Context binding
=======
Manages TypeVar binding contexts for shape validation.
"""
# src/typingkit/numpy/_typed/context.py

# pyright: reportPrivateUsage = false

import inspect
import weakref
from contextvars import Token
from functools import wraps
from threading import RLock
from typing import (
    Any,
    Callable,
    ParamSpec,
    cast,
    get_args,
    get_origin,
)

import numpy as np
from typing_extensions import TypeVar

from typingkit._compat import is_union_origin
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    LengthError,
    SizeError,
    describe_lengths,
    is_length_allowed,
)
from typingkit.core.dataclass import SizedDataclass
from typingkit.core.generics import (
    RuntimeGeneric,
    describes,
    is_specialised,
    is_unpacked,
    read_annotations,
    union_members,
    unwrap_annotation,
)
from typingkit.numpy._typed._arrays import ArrayCheck
from typingkit.numpy._typed._sizes import class_sizes, method_sizes
from typingkit.numpy._typed.dimexpr import (
    DimExpr,
    _resolve_dim,
    computed_constraint,
    is_computed,
)
from typingkit.numpy._typed.ndarray import (
    DimensionError,
    DTypeSpec,
    ShapeSpec,
    shape_dims,
)

# Class-level bindings by ``id`` of the instance, since instances may be unhashable
_instance_bindings: dict[int, tuple[weakref.ref[Any], dict[TypeVar, int], RLock]] = {}

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


_BASE_OPTIONS = RuntimeOptions()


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


class _Checked:
    """A parameter or return value to check, with what its annotation says."""

    __slots__: tuple[str, ...] = (
        "annotation",
        "union",
        "origin",
        "has_options",
        "is_container",
        "is_array_check",
        "shape",
        "dtype",
        "items",
        "is_homogeneous",
    )

    def __init__(self, annotation: Any) -> None:
        annotation = unwrap_annotation(annotation)
        members: list[Any] = []
        if is_union_origin(get_origin(annotation)):
            members = union_members(annotation)
            if len(members) == 1:  # X | None is like X, as None is never checked
                annotation = members[0]
        self.annotation: Any = annotation
        self.origin: Any = get_origin(annotation)
        # Not for np.ndarray
        self.has_options: bool = is_specialised(annotation, RuntimeGeneric)
        self.is_container: bool = _is_container(annotation)
        self.is_array_check: bool = is_specialised(annotation, ArrayCheck)
        # Of an array
        self.shape: ShapeSpec | None = None
        self.dtype: DTypeSpec | None = None
        # Those of a tuple, if any can be checked. One for all of them if homogeneous
        self.items: tuple[_Checked, ...] = ()
        self.is_homogeneous: bool = False
        if self.origin is tuple and not is_unpacked(annotation):
            self._set_items(get_args(annotation))
        elif not (self.is_container or is_unpacked(annotation)):
            dims = _extract_shape_dims(annotation)
            if dims is not None:
                self.shape = ShapeSpec(dims)
                args = get_args(annotation)
                self.dtype = DTypeSpec(args[1]) if len(args) > 1 else None
        # The types in a union that can be checked
        self.union: tuple[_Checked, ...] | None = None
        if len(members) > 1:
            checked = [_Checked(member) for member in members]
            self.union = tuple(member for member in checked if member.is_checkable)

    def _set_items(self, args: tuple[Any, ...]) -> None:
        if any(is_unpacked(arg) for arg in args):
            return  # Of varying length, such as tuple[int, *tuple[str, ...]]
        self.is_homogeneous = len(args) == 2 and args[1] is Ellipsis
        items = tuple(
            _Checked(arg) for arg in (args[:1] if self.is_homogeneous else args)
        )
        if any(item.is_checkable for item in items):
            self.items = items

    @property
    def is_checkable(self) -> bool:
        return (
            self.shape is not None
            or self.is_container
            or bool(self.items)
            or bool(self.union)
        )

    def member_for(self, value: Any) -> "_Checked | None":
        """What to check ``value`` against: the one type in a union that it is of."""
        if self.union is None:
            return self
        fitting = [m for m in self.union if describes(m.origin, value)]
        return fitting[0] if len(fitting) == 1 else None


class _Function:
    """What to check in the calls of a function, read from its annotations once."""

    __slots__: tuple[str, ...] = (
        "name",
        "is_method",
        "positional",
        "keywords",
        "parameters",
        "extra_args",
        "extra_kwargs",
        "result",
    )

    def __init__(self, func: Callable[..., Any]) -> None:
        self.name: str = cast(Any, func).__name__
        hints = read_annotations(func, include_extras=True)
        parameters = inspect.signature(func).parameters.values()
        self.positional: tuple[str, ...] = tuple(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        # The first argument is the instance if it isn't annotated
        first = self.positional[0] if self.positional else None
        self.is_method: bool = first == "self" or (
            first is not None and first not in hints
        )
        self.keywords: frozenset[str] = frozenset(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
        # By name, with the default, and what to call it in errors. The default of a required one is None: the call itself
        # raises the usual error if it is missing.
        self.parameters: dict[str, tuple[_Checked, Any, str]] = {}
        # Those of *args and **kwargs describe each of them
        self.extra_args: tuple[str, _Checked] | None = None
        self.extra_kwargs: _Checked | None = None
        for p in parameters:
            if p.name not in hints:
                continue
            checked = _Checked(hints[p.name])
            if not checked.is_checkable:
                continue
            if p.kind is p.VAR_POSITIONAL:
                self.extra_args = p.name, checked
            elif p.kind is p.VAR_KEYWORD:
                self.extra_kwargs = checked
            else:
                default = None if p.default is p.empty else p.default
                self.parameters[p.name] = checked, default, f"parameter `{p.name}`"
        self.result: _Checked | None = (
            _Checked(hints["return"]) if "return" in hints else None
        )

    def check_arguments(
        self, call: "_Call", args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        arguments = dict(zip(self.positional, args))
        extra_kwargs = kwargs.keys() - self.keywords if kwargs else ()
        for name, value in kwargs.items():
            if name not in extra_kwargs:
                arguments[name] = value
        for name, (checked, default, where) in self.parameters.items():
            call.check(arguments.get(name, default), checked, where)
        if self.extra_args is not None:
            name, checked = self.extra_args
            for index, value in enumerate(args[len(self.positional) :]):
                call.check(value, checked, f"parameter `*{name}` item {index}")
        if self.extra_kwargs is not None:
            for name, value in kwargs.items():
                if name in extra_kwargs:
                    call.check(value, self.extra_kwargs, f"parameter `{name}`")


class _Call:
    """One call of a function under ``enforce_shapes``, and the sizes bound in it."""

    __slots__: tuple[str, ...] = (
        "func_name",
        "class_typevars",
        "class_context",
        "lock",
        "method_context",
        "computed",
        "tokens",
    )

    def __init__(self, func_name: str, owner: Any) -> None:
        self.func_name: str = func_name
        self.class_typevars: tuple[Any, ...] = getattr(
            cast(Any, type(owner)), "__parameters__", ()
        )
        self.class_context: dict[TypeVar, int]
        self.lock: RLock | None
        self.class_context, self.lock = _get_instance_class_context(owner)
        self.method_context: dict[TypeVar, int] = {}
        # Sizes to check when every TypeVar is bound: what they are of, the annotated
        # size, the actual one, and the error to raise
        self.computed: list[tuple[str, Any, int, type[DimensionError | SizeError]]] = []
        self.tokens: tuple[Token[Any], Token[Any]] | None = None

    def __enter__(self) -> None:
        """Put the sizes into effect, for arrays made while the function runs."""
        self.tokens = (
            method_sizes.set(self.method_context),
            class_sizes.set(self.class_context),
        )

    def __exit__(self, *_: object) -> None:
        if self.tokens is not None:
            method_sizes.reset(self.tokens[0])
            class_sizes.reset(self.tokens[1])

    def check_result(self, result: Any, checks: _Function) -> None:
        if checks.result is not None:
            self.run(self.check, result, checks.result, "return value")

    def run(self, check: Callable[..., None], *args: Any) -> None:
        """
        Run ``check``, then the checks of computed sizes. If one fails, undo what they
        bound to the instance.
        """
        if self.lock is None:
            check(*args)
            self._check_computed()
            return
        # Another thread that uses the instance must not see sizes that are undone, nor
        # lose its own by that
        with self.lock:
            before = self.class_context.copy()
            try:
                check(*args)
                self._check_computed()
            except BaseException:
                self.class_context.clear()
                self.class_context.update(before)
                raise

    def check(self, value: Any, checked: _Checked, where: str) -> None:
        """Check ``value`` against its annotation, and bind the TypeVars in that."""
        member = checked.member_for(value)
        if member is None:
            return
        if member.is_container:
            self._check_container(value, member, where)
        elif member.shape is not None and hasattr(value, "shape"):
            self._check_array(value, member, member.shape, where)
        elif member.items and isinstance(value, tuple):
            items: tuple[Any, ...] = cast(Any, value)
            self._check_tuple(items, member, where)

    def _check_tuple(
        self, value: tuple[Any, ...], checked: _Checked, where: str
    ) -> None:
        if checked.is_homogeneous:
            for index, item in enumerate(value):
                self.check(item, checked.items[0], f"{where} item {index}")
            return
        if len(value) != len(checked.items):
            raise LengthError(
                f"In {self.func_name}(...), {where}: "
                + f"expected {len(checked.items)} items, got {len(value)}"
            )
        for index, (item, checked_item) in enumerate(zip(value, checked.items)):
            if checked_item.is_checkable:
                self.check(item, checked_item, f"{where} item {index}")

    def _check_array(
        self, value: Any, checked: _Checked, spec: ShapeSpec, where: str
    ) -> None:
        check_shape = check_dtype = True
        if checked.has_options:
            options = checked.origin.__runtime_generic_options__()
            check_shape = options.validate and getattr(options, "validate_shape", True)
            check_dtype = options.validate and getattr(options, "validate_dtype", True)
        shape = value.shape
        try:
            if check_dtype and checked.dtype:
                if isinstance(value, (np.ndarray, np.generic)):
                    checked.dtype.validate(cast(np.ndarray, value).dtype)
                elif checked.is_array_check and describes(checked.origin, value):
                    checked.dtype.validate(checked.origin._numpy_dtype(value))
            if check_shape:
                spec.validate(shape)
        except Exception as error:
            self._add_note(error, where)
            raise
        if not check_shape:
            return
        for index, typevar in spec.typevars:
            if index < len(shape):  # Not for a 0D array as tuple[N, ...]
                self._bind(typevar, shape[index], where, index)
        for index, dim in spec.computed:
            if index < len(shape):
                what = f"{where} dimension {index}"
                self.computed.append((what, dim, shape[index], DimensionError))

    def _check_container(self, value: Any, checked: _Checked, where: str) -> None:
        annotation = checked.annotation
        try:
            view = get_origin(annotation).__runtime_generic_view__(value)
        except TypeError:
            return  # Something else, which is up to type checkers
        options = view.__runtime_generic_options__()
        if not options.validate:
            return
        try:
            view.__runtime_generic_validate__(annotation)
        except Exception as error:
            self._add_note(error, where)
            raise
        if getattr(options, "validate_length", True):
            for dim, size in view.__runtime_generic_sizes__(annotation):
                if isinstance(dim, TypeVar):
                    self._bind(dim, size, where)
                elif is_computed(dim):
                    self.computed.append((where, dim, size, SizeError))

    def _add_note(self, error: Exception, where: str) -> None:
        error.add_note(f"In {self.func_name}(...), {where}")

    def _bind(
        self, typevar: TypeVar, actual: int, where: str, index: int | None = None
    ) -> None:
        """
        Bind ``typevar`` to a size, or compare that to the size it has already. The
        ``index`` is that of the dimension, for an array.
        """
        is_class_level = typevar in self.class_typevars
        context = self.class_context if is_class_level else self.method_context
        expected = context.setdefault(typevar, actual)
        if actual != expected:
            level = "class" if is_class_level else "method"
            error = SizeError if index is None else DimensionError
            dimension = "" if index is None else f" dimension {index}"
            raise error(
                f"In {self.func_name}(...), {where}{dimension} [{typevar}] "
                + f"expected {expected} ({level}-level binding), got {actual}"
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


def _get_instance_class_context(
    instance: Any,
) -> "tuple[dict[TypeVar, int], RLock | None]":
    """
    Get or create the class-level TypeVar bindings of an instance, and their lock.

    They are dropped when the instance is, so a new object that reuses its ``id``
    starts afresh. Without weak reference support (``__slots__`` classes that don't
    list ``__weakref__``), bindings can't be tracked and last for one call only. That
    needs no lock.
    """
    if not getattr(cast(Any, type(instance)), "__parameters__", ()):
        return {}, None  # Not generic, so nothing binds at class level

    key = id(instance)
    if (entry := _instance_bindings.get(key)) is not None:
        return entry[1:]

    def release(ref: weakref.ref[Any]) -> None:
        if (entry := _instance_bindings.get(key)) is not None and entry[0] is ref:
            _instance_bindings.pop(key)

    bindings = dict[TypeVar, int]()
    try:
        ref = weakref.ref(instance, release)
    except TypeError:
        return bindings, None
    return _instance_bindings.setdefault(key, (ref, bindings, RLock()))[1:]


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

    checks: _Function | None = None

    def start(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[_Call, _Function]:
        """Check the arguments of a call."""
        # Read on the first call, as annotations may refer to names defined later
        nonlocal checks
        if checks is None:
            checks = _Function(func)
        call = _Call(checks.name, args[0] if checks.is_method and args else None)
        call.run(checks.check_arguments, call, args, kwargs)
        return call, checks

    if inspect.iscoroutinefunction(func):
        # Its body runs, and returns, only when awaited. So check it all then.
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if not RuntimeOptions.resolve(_BASE_OPTIONS).validate:
                return await func(*args, **kwargs)
            call, checks = start(args, kwargs)
            with call:
                result = await func(*args, **kwargs)
            call.check_result(result, checks)
            return result

        return cast(Callable[P, R], async_wrapper)

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not RuntimeOptions.resolve(_BASE_OPTIONS).validate:
            return func(*args, **kwargs)
        call, checks = start(args, kwargs)
        with call:
            result = func(*args, **kwargs)
        call.check_result(result, checks)
        return result

    return wrapper

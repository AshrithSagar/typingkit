"""
Generics
========

Public API
----------
RuntimeGeneric               – base class for runtime-inspectable generic types
get_runtime_args             – like typing.get_args, but walks the inheritance graph
get_runtime_mapping          – TypeVar -> concrete-type dict for a specialised type
get_runtime_origin           – like typing.get_origin, but never returns None
is_runtime_specialised       – True when every TypeVar in the type is concretely bound
resolve_runtime_annotation   – substitute TypeVars in an arbitrary annotation
propagate_runtime            – push a resolved alias into a RuntimeGeneric instance
clear_runtime_caches         – invalidate all alias-keyed LRU caches

Construction lifecycle
----------------------
::

    _RuntimeGenericAlias.__call__
        resolves effective RuntimeOptions (class-level merged with scoped)
        if not options.validate -> skip post_init entirely (pure Generic path)
        else:
            sets _runtime_typevar_ctx   (TypeVar -> type mapping)
            sets _runtime_alias_ctx     (full alias, for exotic constructors)
            -> __new__ / __init__
                -> __runtime_generic_post_init__   (guard + validate + propagate)
                    -> __runtime_generic_validate__ (subclass override point)
                    -> __runtime_generic_propagate_children__ (if options.propagate)
            resets both ContextVars
"""
# src/typingkit/core/generics.py

import sys
from collections import deque
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from functools import lru_cache, wraps
from itertools import chain
from threading import RLock
from types import (
    BuiltinMethodType,
    GenericAlias,
    MethodType,
    NoneType,
    get_original_bases,
)
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Generic,
    Literal,
    NewType,
    Self,
    TypeAliasType,
    TypeVar,
    TypeVarTuple,
    Union,  # pyright: ignore[reportDeprecated]
    Unpack,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
    override,
)

import typing_extensions
from typing_extensions import NoDefault, TypeForm

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._options import RuntimeOptions, global_default_runtime_options

__all__ = [
    "RuntimeGeneric",
    "get_runtime_args",
    "get_runtime_mapping",
    "get_runtime_origin",
    "is_runtime_specialised",
    "resolve_runtime_annotation",
    "propagate_runtime",
    "clear_runtime_caches",
]

Ts = TypeVarTuple("Ts")

# ── ContextVars ───────────────────────────────────────────────────────────────

_runtime_typevar_ctx: ContextVar[dict[Any, Any]] = ContextVar("_runtime_typevar_ctx")
_runtime_alias_ctx: ContextVar[GenericAlias | None] = ContextVar(
    "_runtime_alias_ctx", default=None
)

# The class that an alias is constructing, if that checks bare calls itself too
_constructing_ctx: ContextVar[type | None] = ContextVar(
    "_constructing_ctx", default=None
)

# The class that a classmethod of an alias is called on, as in ``X[int].make()``
_calling_ctx: ContextVar[type | None] = ContextVar("_calling_ctx", default=None)

_get_typevar_ctx = _runtime_typevar_ctx.get
_set_alias_ctx = _runtime_alias_ctx.set

_EMPTY_CTX: dict[Any, Any] = {}
_SENTINEL: object = object()

# Called with each new instance and its alias, by what needs to know of them
made_with_alias: list[Callable[[Any, Any], None]] = []
_TV_TYPES: frozenset[type] = frozenset({TypeVar, TypeVarTuple})

# Sentinel used by _RuntimeValidatedDescriptor to distinguish "not set" from False.
_NOT_SET: object = object()


# ── _runtime_validated descriptor ────────────────────────────────────────────


class _RuntimeValidatedDescriptor:
    """
    One-shot guard flag stored in the instance's ``__dict__`` under a mangled key.

    Using ``__dict__`` directly avoids slot conflicts with ``dict`` and
    ``np.ndarray`` base classes. Reads return ``False`` until the flag is set.
    """

    __slots__: tuple[str, ...] = ()
    KEY: str = "__runtime_validated__"

    def __get__(self, obj: Any, objtype: type | None = None) -> bool:
        if obj is None:
            return cast(bool, cast(Any, self))  # The descriptor, for the class itself
        val = obj.__dict__.get(self.KEY, _NOT_SET)
        return val is not _NOT_SET and bool(val)

    def __set__(self, obj: Any, value: bool) -> None:
        obj.__dict__[self.KEY] = value


# ── Mapping construction ──────────────────────────────────────────────────────


def _build_mapping(
    params: tuple[Any, ...], args: tuple[Any, ...]
) -> tuple[dict[Any, Any], bool]:
    """
    Zip type parameters -> type arguments, handling TypeVarTuple (greedy).

    Returns ``(mapping, has_tvt_value)``; the flag enables the fast
    ``tuple(vals)`` flatten path when no TypeVarTuple is present.
    TypeVar defaults (PEP 696) are filled when args run out.
    """
    mapping: dict[Any, Any] = {}
    has_tvt_value = False
    it = iter(args)

    for idx, param in enumerate(params):
        if isinstance(param, TypeVarTuple):
            remaining_params = len(params) - idx - 1
            remaining_args = tuple(it)
            size = len(remaining_args) - remaining_params
            if size < 0:
                raise TypeError("Not enough type arguments")
            mapping[param] = remaining_args[:size]
            it = iter(remaining_args[size:])
            has_tvt_value = True
        else:
            val = next(it, _SENTINEL)
            if val is _SENTINEL:
                default = getattr(param, "__default__", NoDefault)
                if default is not NoDefault:
                    mapping[param] = default
                else:
                    raise TypeError(f"Missing type argument for {param!r}")
            else:
                mapping[param] = val

    if next(it, _SENTINEL) is not _SENTINEL:
        raise TypeError("Too many type arguments")

    return mapping, has_tvt_value


def _flatten_mapping_values(
    mapping: dict[Any, Any], has_tvt_value: bool
) -> tuple[Any, ...]:
    """Flatten mapping values, expanding TypeVarTuple tuples inline."""
    if not has_tvt_value:
        return tuple(mapping.values())
    return tuple(
        chain.from_iterable(
            v if isinstance(v, tuple) else (v,)
            for v in mapping.values()  # pyright: ignore[reportUnknownArgumentType]
        )
    )


@lru_cache(maxsize=256)
def _collect_inherited_bindings(
    cls: type, known_key: tuple[tuple[Any, Any], ...]
) -> tuple[tuple[Any, Any], ...]:
    """
    Walk the full MRO collecting TypeVar bindings from specialised generic bases
    not already in ``known_key``. Cached by ``(cls, known_key)``.
    """
    known: dict[Any, Any] = dict(known_key)
    extra: dict[Any, Any] = {}

    for klass in cls.__mro__:
        orig_bases = vars(klass).get(
            "__runtime_generic_bases__", getattr(klass, "__orig_bases__", None)
        )
        if orig_bases is None:
            continue
        for base in orig_bases:
            base_origin = get_origin(base)
            if base_origin is None:
                continue
            base_params = getattr(base_origin, "__parameters__", ())
            base_args = get_args(base)
            if not base_params or not base_args:
                continue
            merged = known | extra
            resolved_args = tuple(_substitute(arg, merged) for arg in base_args)
            try:
                inherited, _ = _build_mapping(base_params, resolved_args)
            except TypeError:
                continue
            for k, v in inherited.items():
                if k not in known and k not in extra:
                    extra[k] = v

    return tuple(extra.items())


def _augment_with_inherited(cls: type, mapping: dict[Any, Any]) -> None:
    """Mutate ``mapping`` in-place with inherited bindings (more-derived wins)."""
    known_key = tuple(mapping.items())
    try:
        inherited = _collect_inherited_bindings(cls, known_key)
    except TypeError:  # Not hashable, such as Annotated[int, []]
        inherited = _collect_inherited_bindings.__wrapped__(cls, known_key)
    for k, v in inherited:
        mapping.setdefault(k, v)


# ── Substitution ──────────────────────────────────────────────────────────────


def _substitute(tp: Any, mapping: dict[Any, Any]) -> Any:
    """Recursively substitute TypeVars in ``tp`` using ``mapping``."""
    if not mapping:
        return tp

    if type(tp) in _TV_TYPES:
        return mapping.get(tp, tp)

    origin = get_origin(tp)
    if origin is None:
        return tp

    args = get_args(tp)

    if origin is Unpack:
        inner = _substitute(args[0], mapping)
        return inner if isinstance(inner, tuple) else Unpack[inner]  # pyright: ignore[reportUnknownVariableType]

    resolved: list[Any] = []
    changed = False
    for arg in args:
        val = _substitute(arg, mapping)
        if val is not arg:
            changed = True
        if isinstance(val, tuple):
            resolved.extend(val)  # pyright: ignore[reportUnknownArgumentType]
        else:
            resolved.append(val)

    if not changed:
        return tp

    return _with_args(tp, tuple(resolved))


def _with_args(tp: Any, args: tuple[Any, ...]) -> Any:
    """``tp`` with other type arguments. As it is if it doesn't allow them."""
    try:
        changed: Any = subscript_origin(get_origin(tp), args)
    except TypeError:
        return tp
    return cast(Any, Unpack)[changed] if is_unpacked(tp) else changed


# typing_extensions has its own TypeAliasType on some Python versions
_ALIAS_TYPES: tuple[type, ...] = (TypeAliasType, typing_extensions.TypeAliasType)


def unwrap_annotation(tp: Any, is_kept: Callable[[Any], bool] | None = None) -> Any:
    """
    What ``tp`` stands for: the type in ``Annotated[...]``, the value of a type alias
    made by a ``type`` statement, or the type under a ``NewType``.

    Only the outermost type is unwrapped, as aliases may refer to themselves. Stops at an
    ``Annotated[...]`` for which ``is_kept`` is true.
    """
    while True:
        origin = get_origin(tp)
        if origin is Annotated:
            if is_kept is not None and is_kept(tp):
                return tp
            tp = tp.__origin__
        elif isinstance(origin, _ALIAS_TYPES):
            alias: Any = origin
            mapping, _ = _build_mapping(alias.__type_params__, get_args(tp))
            tp = _substitute(alias.__value__, mapping)
        elif isinstance(tp, _ALIAS_TYPES):
            alias = tp
            tp = alias.__value__
        elif isinstance(tp, NewType):
            tp = tp.__supertype__
        else:
            return tp


def read_annotations(
    obj: Any,
    *,
    resolve: bool = True,
    include_extras: bool = False,
    names: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    The annotations of a class or function. With ``resolve``, as ``get_type_hints`` does.
    ``names`` are for those that are strings, before the names of the module.

    Python may only evaluate them here, and keeps the result. So this must not happen while
    an object is made, as ``X[T]`` would then have the type argument of that one for ``T``.
    """
    token = _runtime_typevar_ctx.set({})
    try:
        if resolve:
            return get_type_hints(
                obj, localns=names or None, include_extras=include_extras
            )
        return getattr(obj, "__annotations__", {})
    finally:
        _runtime_typevar_ctx.reset(token)


def readable_annotations(
    func: Any, names: dict[str, Any]
) -> tuple[dict[str, Any], set[str]]:
    """
    ``read_annotations`` of a function, without those that raise an error, and the names
    of the parameters that have these.
    """
    annotations: dict[str, Any]
    if sys.version_info >= (3, 14):
        from annotationlib import Format, get_annotations

        # Has a ForwardRef for each name that doesn't exist
        annotations = get_annotations(func, format=Format.FORWARDREF)
    else:
        annotations = func.__annotations__  # pyright: ignore[reportUnreachable]
    found: dict[str, Any] = {}
    for name, annotation in annotations.items():

        def holder() -> None: ...

        holder.__annotations__ = {name: annotation}
        try:
            found |= get_type_hints(
                holder, func.__globals__, names or None, include_extras=True
            )
        except Exception:  # Any, as the text of an annotation can be any code
            continue
    return found, annotations.keys() - found.keys()


def _resolve_runtime_ctx(tp: Any) -> Any:
    """Resolve ``tp`` against the active construction-time ContextVar mapping."""
    ctx = _get_typevar_ctx(_EMPTY_CTX)
    if not ctx:
        return tp

    if isinstance(tp, TypeVar):
        return ctx.get(tp, tp)

    if isinstance(tp, tuple):
        resolved = _resolve_each(tp, ctx)  # pyright: ignore[reportUnknownArgumentType]
        return resolved if resolved != tp else tp  # pyright: ignore[reportUnknownVariableType]

    origin = get_origin(tp)
    if origin is None:
        return tp

    args = get_args(tp)
    resolved_args = _resolve_each(args, ctx)

    if resolved_args == args:
        return tp

    return _with_args(tp, resolved_args)


def _resolve_each(args: tuple[Any, ...], ctx: dict[Any, Any]) -> tuple[Any, ...]:
    """``args`` for ``_resolve_runtime_ctx``, with those of a TypeVarTuple one by one."""
    resolved: list[Any] = []
    for arg in args:
        types: Any = ctx.get(get_args(arg)[0]) if get_origin(arg) is Unpack else None
        if isinstance(types, tuple):
            resolved.extend(cast(Any, types))
        else:
            resolved.append(_resolve_runtime_ctx(arg))
    return tuple(resolved)


# ── Graph traversal ───────────────────────────────────────────────────────────


def _declared_bases(cls: type) -> tuple[Any, ...]:
    """
    ``get_original_bases``, but of a class that has changed its ``__orig_bases__`` for
    another library, those it was declared with. Its subclasses have their own.
    """
    return vars(cls).get("__runtime_generic_bases__") or get_original_bases(cls)


def _bfs_upto(
    origin: Any, mapping: dict[Any, Any], upto: type
) -> tuple[Any, ...] | None:
    """BFS the inheritance graph from ``origin``; return args at ``upto``, or None."""
    queue: deque[tuple[Any, dict[Any, Any]]] = deque([(origin, mapping)])
    visited: set[Any] = set()

    while queue:
        current, cur_mapping = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        if getattr(current, "__orig_bases__", None) is None:
            continue

        for base in _declared_bases(current):
            base_origin = get_origin(base) or base
            resolved = _substitute(base, cur_mapping)
            resolved_origin = get_origin(resolved) or resolved

            if resolved_origin is upto:
                return get_args(resolved)

            parent_params = getattr(base_origin, "__parameters__", ())
            parent_args = get_args(resolved)

            if not parent_params and not parent_args:
                queue.append((base_origin, cur_mapping))
            elif not parent_params:
                queue.append((base_origin, {}))
            else:
                try:
                    child_mapping, _ = _build_mapping(parent_params, parent_args)
                except TypeError:
                    continue
                queue.append((base_origin, child_mapping))

    return None


def _walk_to_generic_anchor(
    origin: Any, mapping: dict[Any, Any], has_tvt_value: bool
) -> tuple[Any, ...]:
    """Walk up to the bare Generic[...] anchor and return the flattened args tuple."""
    current = origin
    while True:
        if getattr(current, "__orig_bases__", None) is None:
            break
        for base in _declared_bases(current):
            base_origin = get_origin(base) or base
            resolved = _substitute(base, mapping)

            if base_origin is Generic:
                return _flatten_mapping_values(mapping, has_tvt_value)

            parent_params = getattr(base_origin, "__parameters__", ())
            if not parent_params:
                if not hasattr(base_origin, "__orig_bases__"):
                    continue  # Not generic, such as a mixin
                # Has all of its type arguments, from the classes it extends
                mapping, has_tvt_value = {}, False
                current = base_origin
                break

            mapping, has_tvt_value = _build_mapping(parent_params, get_args(resolved))
            current = base_origin
            break
        else:
            break

    return _flatten_mapping_values(mapping, has_tvt_value)


# ── Alias-keyed caches ────────────────────────────────────────────────────────


class AliasInfo:
    """
    What an alias resolves to. Shared between equal aliases, so not to be changed, except
    that the class may keep what it needs for its checks in ``prepared``.
    """

    __slots__: tuple[str, ...] = (
        "origin",
        "args",
        "mapping",
        "prepared",
        "checks_bare_calls",
        "is_within_bounds",
        "call",
        "quick_call",
        "quick_make",
    )

    def __init__(
        self, origin: Any, args: tuple[Any, ...], mapping: dict[Any, Any]
    ) -> None:
        self.origin: Any = origin
        self.args: tuple[Any, ...] = args
        self.mapping: dict[Any, Any] = mapping
        self.prepared: dict[str, Any] = {}
        # What calling the alias does instead of making an object, if anything
        self.call: Any = getattr(origin, "__runtime_generic_call__", None)
        # A quicker way to make one, for this class only, as others may do more
        self.quick_call: Any = cast(Any, vars(origin)).get(
            "__runtime_generic_quick_call__"
        )
        # The same with any arguments, once the class says how. See ``TypedDataclass``
        self.quick_make: Any = None
        self.is_within_bounds: bool = False  # Until that is checked
        self.checks_bare_calls: bool = "_runtime_checked_bare_" in vars(origin)


@lru_cache(maxsize=1024)
def _cached_alias_info(tp: Any) -> AliasInfo:
    """Walk the MRO to resolve ``tp``."""
    origin = get_origin(tp) or tp
    parameters: tuple[Any, ...] = getattr(origin, "__parameters__", ())
    mapping, has_tvt_value = _build_mapping(parameters, get_args(tp))
    _augment_with_inherited(origin, mapping)
    args = _walk_to_generic_anchor(origin, mapping, has_tvt_value)
    return AliasInfo(origin, args, mapping)


def alias_info(tp: Any) -> AliasInfo:
    """
    Resolve ``tp``, once per alias. Aliases of a ``RuntimeGeneric`` keep the result, as
    looking it up means to hash them, which is slow with a ``Literal`` inside.
    """
    if type(tp) is not _RuntimeGenericAlias:
        return _find_alias_info(tp)
    info: AliasInfo | None = _get_info(tp)
    if info is None:
        info = _find_alias_info(tp)
        _set_info(tp, info)
    return info


def _find_alias_info(tp: Any) -> AliasInfo:
    try:
        return _cached_alias_info(tp)
    except TypeError:  # Not hashable, or it has the wrong arguments and raises again
        return _cached_alias_info.__wrapped__(tp)


def mapping_from_alias(alias: Any, cls: Any) -> dict[Any, Any]:
    """
    Build a TypeVar -> type mapping from ``alias``, augmented with inherited
    bindings for ``cls``. Always returns a fresh dict (safe to mutate).
    """
    info = alias_info(alias)
    origin = info.origin
    if origin is cls:
        return info.mapping.copy()

    parameters: tuple[Any, ...] = getattr(origin, "__parameters__", ())
    mapping, _ = _build_mapping(parameters, get_args(alias))
    _augment_with_inherited(cls, mapping)
    return mapping


def generic_member(annotation: Any, value: Any) -> Any | None:
    """
    The part of ``annotation`` to check ``value`` against: ``annotation`` itself if it
    is a specialised ``RuntimeGeneric``, or the one in a union that ``value`` is of.
    None if there isn't one, or several fit.
    """
    annotation = unwrap_annotation(annotation)
    if not is_union_origin(get_origin(annotation)):
        return annotation if is_specialised(annotation, RuntimeGeneric) else None
    if value is None:
        return None
    members = union_members(annotation)
    found = [arg for arg in members if is_specialised(arg, RuntimeGeneric)]
    if len(members) > 1:
        found = [arg for arg in found if describes(get_origin(arg), value)]
    return found[0] if len(found) == 1 else None


def describes_generic(annotation: Any) -> bool:
    """Whether ``generic_member`` can find anything in ``annotation``."""
    if type(annotation) is type:  # The common case: an item type such as int
        return False
    annotation = unwrap_annotation(annotation)
    if is_union_origin(get_origin(annotation)):
        return any(map(describes_generic, union_members(annotation)))
    return is_specialised(annotation, RuntimeGeneric)


def union_members(union: Any) -> list[Any]:
    """The types in a union, without None."""
    return [unwrap_annotation(arg) for arg in get_args(union) if arg is not NoneType]


def is_unpacked(tp: Any) -> bool:
    """Whether ``tp`` stands for several types: ``*Ts`` or ``*tuple[int, ...]``."""
    return get_origin(tp) is Unpack or getattr(tp, "__unpacked__", False) is True


def packed(tp: Any) -> Any:
    """What is unpacked in ``*tuple[int, ...]`` or ``Unpack[...]``."""
    origin, args = get_origin(tp), get_args(tp)
    return args[0] if origin is Unpack else subscript_origin(origin, args)


def is_specialised(annotation: Any, base: type | tuple[type, ...]) -> bool:
    """Whether ``annotation`` is ``X[...]``, for an ``X`` that extends ``base``."""
    origin = get_origin(annotation)
    return isinstance(origin, type) and issubclass(origin, base)


def describes(cls: type, value: Any) -> bool:
    """Whether ``value`` is a ``cls``, or the builtin or plain array that it extends."""
    if isinstance(value, cls) or issubclass(cls, type(value)):
        return True
    return issubclass(cls, RuntimeGeneric) and cls.__runtime_generic_stands_for__(value)


# ── Bounds ────────────────────────────────────────────────────────────────────

# Type checkers allow the types on the right where the one on the left is expected
_PROMOTIONS: dict[Any, tuple[type, ...]] = {
    float: (float, int),
    complex: (complex, float, int),
}


def satisfies_bound(arg: Any, bound: Any) -> bool:
    """
    Whether the type ``arg`` is within ``bound``. True as well if that can't be told, so
    that nothing correct is rejected.
    """
    arg, bound = unwrap_annotation(arg), unwrap_annotation(bound)
    if arg is Any or bound is Any or isinstance(arg, (TypeVar, str, ForwardRef)):
        return True
    arg_origin, bound_origin = get_origin(arg), get_origin(bound)
    if is_union_origin(arg_origin):
        return all(satisfies_bound(member, bound) for member in get_args(arg))
    if is_union_origin(bound_origin):
        return any(satisfies_bound(arg, member) for member in get_args(bound))
    if arg_origin is Literal:
        return all(satisfies_bound(type(value), bound) for value in get_args(arg))
    if isinstance(arg, int):  # A size, though not written as a type
        return satisfies_bound(int, bound)

    arg_class = NoneType if arg is None else arg_origin or arg
    bound_class = NoneType if bound is None else bound_origin or bound
    if not (isinstance(arg_class, type) and isinstance(bound_class, type)):
        return True
    try:
        if not issubclass(arg_class, _PROMOTIONS.get(bound_class, bound_class)):
            return False
    except TypeError:  # Such as a Protocol that isn't for use at runtime
        return True
    # The dimensions in a shape
    bound_args = get_args(bound)
    if arg_origin is tuple and len(bound_args) == 2 and bound_args[1] is Ellipsis:
        return all(
            item is Ellipsis
            or is_unpacked(item)
            or satisfies_bound(item, bound_args[0])
            for item in get_args(arg)
        )
    return True


# Classes that type checkers have for the bound of a TypeVar, and what they stand for.
# Adapters add theirs, see ``_adapters.py``
replaced_bounds: dict[type, Any] = {}


def typevar_bound(typevar: Any) -> Any:
    """The types that a TypeVar can be, as one annotation. ``Any`` if it has no limit."""
    if typevar.__constraints__:
        return cast(Any, Union)[typevar.__constraints__]  # pyright: ignore[reportDeprecated]
    bound = typevar.__bound__
    if bound is None:
        return Any
    return replaced_bounds.get(bound, bound) if isinstance(bound, type) else bound


def check_bounds(info: AliasInfo) -> None:
    """Raise ``TypeError`` for a type argument that its TypeVar doesn't allow."""
    if info.is_within_bounds:
        return
    for typevar, arg in info.mapping.items():
        if not isinstance(typevar, TypeVar):
            continue
        if satisfies_bound(arg, typevar_bound(typevar)):
            continue
        limits = typevar.__constraints__ or (typevar.__bound__,)
        names = ", ".join(map(_type_name, limits))
        what = "one of" if typevar.__constraints__ else "within"
        raise TypeError(
            f"{_type_name(info.origin)}: {typevar.__name__!r} has to be"
            + f" {what} {names}, got {_type_name(arg)}"
        )
    info.is_within_bounds = True


def _type_name(tp: Any) -> str:
    return tp.__name__ if type(tp) is type or isinstance(tp, type) else str(tp)


# ── Options resolution helper ─────────────────────────────────────────────────


@lru_cache(maxsize=256)
def _find_class_options(cls: type) -> RuntimeOptions | None:
    """Walk the MRO and return the first ``_runtime_options_`` found."""
    for klass in cls.__mro__:
        opts: RuntimeOptions | None = klass.__dict__.get("_runtime_options_")
        if opts is not None:
            return opts
    return None


def _get_class_options(cls: type) -> RuntimeOptions:
    return _find_class_options(cls) or global_default_runtime_options


# ── Bare calls ────────────────────────────────────────────────────────────────


def _binds_type_arguments(cls: Any) -> bool:
    """Whether ``cls`` extends a class with type arguments that aren't just TypeVars."""
    if any(isinstance(param, TypeVarTuple) for param in cls.__parameters__):
        return False  # Has no alias for an unknown number of arguments

    def is_bound(arg: Any) -> bool:
        if isinstance(arg, tuple):  # Of a TypeVarTuple
            members: tuple[Any, ...] = cast(Any, arg)
            return any(is_bound(member) for member in members)
        return type(arg) not in _TV_TYPES and not is_unpacked(arg)

    return any(is_bound(arg) for _, arg in _collect_inherited_bindings(cls, ()))


_IS_FIRST_NEW = "_runtime_is_first_new_"
_first_new_lock = RLock()


def _object_new(cls: Any, /, *args: Any, **kwargs: Any) -> Any:
    """The ``__new__`` of ``object``, which leaves arguments to the constructor."""
    return object.__new__(cls)


def _check_bare_calls(cls: Any) -> None:
    """
    Make ``cls(...)`` check the object against the type arguments that ``cls`` gives to
    the classes it extends, as ``X[...](...)`` does for an alias.

    This wraps the constructor. A metaclass could do the same, but would conflict with
    those of other classes to extend. So classes that don't need it are left as they are.

    The class isn't finished here: a decorator such as ``dataclass`` may add a
    constructor, but only if there is none. So wait until the first object is made.
    """
    own_new = cls.__dict__.get("__new__")
    if hasattr(getattr(own_new, "__func__", None), _IS_FIRST_NEW):
        own_new = None  # From the class that dataclass(slots=True) made this a copy of
    is_done = False

    def first_new(klass: Any, /, *args: Any, **kwargs: Any) -> Any:
        nonlocal is_done
        with _first_new_lock:
            if not is_done:
                # First, as other threads don't wait here once ``__new__`` is replaced
                _wrap_constructor(cls)
                if own_new is not None:
                    cls.__new__ = own_new
                elif cast(Any, super(cls, cls)).__new__ in (
                    object.__new__,
                    _object_new,
                ):
                    # Not deleted, as Python would then no longer let the constructor
                    # alone take arguments
                    cls.__new__ = staticmethod(_object_new)
                else:
                    del cls.__new__
                is_done = True
        return klass.__new__(klass, *args, **kwargs)

    vars(first_new)[_IS_FIRST_NEW] = True
    cls._runtime_checked_bare_ = True
    if own_new is None:
        cls.__new__ = staticmethod(first_new)
    else:
        cls.__new__ = staticmethod(wraps(own_new.__func__)(first_new))


def _wrap_constructor(cls: Any) -> None:
    # Its own TypeVars stay, as nothing is known about them
    alias = _RuntimeGenericAlias(cls, cls.__parameters__)
    own_init = cls.__dict__.get("__init__")

    def init(self: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if own_init is not None:
            own_init(self, *args, **kwargs)
            return
        inherited: Any = cast(Any, super(cls, self)).__init__
        # That of object takes no arguments, unless only ``__new__`` is overridden.
        # Defining an ``__init__`` here must not change that.
        is_object_init = getattr(inherited, "__objclass__", None) is object
        if not is_object_init or type(self).__new__ is _object_new:
            inherited(*args, **kwargs)

    @wraps(own_init or cls.__init__)
    def __init__(self: Any, /, *args: Any, **kwargs: Any) -> None:
        if type(self) is not cls:  # The constructor of a subclass checks it
            init(self, args, kwargs)
            return
        if _constructing_ctx.get() is cls:  # An alias checks it, with its arguments
            token = _constructing_ctx.set(None)
            try:
                init(self, args, kwargs)
            finally:
                _constructing_ctx.reset(token)
            return
        if not RuntimeOptions.resolve(_get_class_options(cls)).validate:
            init(self, args, kwargs)
            return
        info = alias_info(alias)
        if not info.is_within_bounds:
            check_bounds(info)
        typevars = _runtime_typevar_ctx.set(info.mapping)
        try:
            init(self, args, kwargs)
            self.__runtime_generic_post_init__(alias)
        finally:
            _runtime_typevar_ctx.reset(typevars)

    __init__.__qualname__ = f"{cls.__qualname__}.__init__"
    cls.__init__ = __init__


# ── RuntimeGeneric ────────────────────────────────────────────────────────────


class RuntimeGeneric(Generic[Unpack[Ts]]):
    """
    Base class for generic types needing runtime type-argument introspection.

    Subclass instead of ``Generic`` to gain full TypeVar resolution through the
    inheritance graph, automatic child propagation, and a validation hook.

    Usage:

        T = TypeVar("T")

        class Box(RuntimeGeneric[T]):
            def __init__(self, value: T) -> None:
                self.value = value

            def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
                (t,) = get_runtime_args(alias)
                if not isinstance(self.value, t):
                    raise TypeError(f"Expected {t}, got {type(self.value)}")

        box = Box[int](42)

    Per-class options:

        class Box(RuntimeGeneric[T], options=RuntimeOptions(propagate=False)):
            ...
    """

    _runtime_validated: _RuntimeValidatedDescriptor = _RuntimeValidatedDescriptor()
    _runtime_options_: RuntimeOptions = global_default_runtime_options
    # False for a class that does this by itself
    _runtime_checks_bare_calls_: bool = True

    def __init_subclass__(
        cls,
        options: RuntimeOptions | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if options is not None:
            cls._runtime_options_ = options
        if cls._runtime_checks_bare_calls_ and _binds_type_arguments(cls):
            _check_bare_calls(cls)

    @classmethod
    def __class_getitem__(cls, item: Any, /) -> GenericAlias:
        # [HACK] Misuses __class_getitem__
        # See https://docs.python.org/3/reference/datamodel.html#the-purpose-of-class-getitem

        item = _resolve_runtime_ctx(item)
        try:
            return _made_alias(cast(Any, cls), item)
        except TypeError:  # Not hashable, or wrong arguments, which raise again
            return _RuntimeGenericAlias(cls, item)

    @classmethod
    def __runtime_generic_pending_alias__(cls) -> GenericAlias | None:
        """
        Consume and return the alias stashed during construction, or ``None``
        if absent or belonging to a different class. Reset-on-read.

        Use in exotic construction hooks (e.g. ``__array_finalize__``):

            def __array_finalize__(self, obj, /):
                if obj is None:
                    return
                alias = self.__runtime_generic_pending_alias__()
                if alias is not None:
                    self.__runtime_generic_post_init__(alias)
        """
        alias = _runtime_alias_ctx.get()
        if alias is None:
            return None
        origin = alias_info(alias).origin
        if not (origin is cls or issubclass(origin, cls)):
            return None
        _set_alias_ctx(None)
        return alias

    @classmethod
    def __runtime_generic_options__(cls) -> RuntimeOptions:
        """The options in effect for this class, including any ``scoped()`` ones."""
        return RuntimeOptions.resolve(_get_class_options(cls))

    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        """Subclass validation hook. Override this, not ``__runtime_generic_post_init__``."""
        pass

    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        """
        Yield ``(value, resolved_annotation)`` pairs for child propagation.

        Default inspects ``__dict__`` (or dataclass fields). Override for
        containers storing children outside ``__dict__`` (e.g. a C buffer).
        """
        if is_dataclass(self):
            hints = read_annotations(type(self))
            for f in fields(self):
                ann = hints.get(f.name)
                if ann:
                    yield getattr(self, f.name), _substitute(ann, mapping)
        else:
            anns = read_annotations(type(self), resolve=False)
            for name, val in vars(self).items():
                if name in anns:
                    yield val, _substitute(anns[name], mapping)

    # The builtin a container extends. Its instances can be checked as the container.
    _runtime_view_of_: type | None = None

    @classmethod
    def __runtime_generic_view__(cls, value: Any) -> Self:
        """
        ``value`` as an instance of this class, only to check it. May share its data.

        Raises ``TypeError`` if it isn't one, nor something that can be seen as one.
        """
        if isinstance(value, cls):
            return value
        if cls._runtime_view_of_ and isinstance(value, cls._runtime_view_of_):
            view: Self = cast(Any, cls)(value)
            return view
        raise TypeError(f"expected {cls.__name__!r}, got {type(value).__name__!r}")

    @classmethod
    def __runtime_generic_plain_type__(cls) -> Any:
        """
        The type of the values that annotations with this class are for, for a checker
        that doesn't know it.
        """
        return cls._runtime_view_of_ or cls

    # Called with the alias and the arguments, instead of making an object
    __runtime_generic_call__: Any = None

    @classmethod
    def __runtime_generic_stands_for__(cls, value: Any) -> bool:
        """Whether annotations with this class are for ``value``, of another class."""
        return False

    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, int | tuple[int, ...]]]:
        """
        Yield ``(annotation, size)`` pairs: each size in the type arguments of
        ``alias``, with the actual one. For a TypeVarTuple, a tuple of them. Used by
        dataclasses.
        """
        if self._runtime_view_of_:
            yield unwrap_annotation(get_runtime_args(alias)[0]), len(cast(Any, self))

    def __runtime_generic_post_init__(self, alias: GenericAlias) -> None:
        """
        Called after construction with the specialised alias.

        Owns the ``_runtime_validated`` guard, ``RuntimeOptions`` checks,
        ``__runtime_generic_validate__`` dispatch, and child propagation.
        Only override this for exotic construction paths; normal subclasses
        should override ``__runtime_generic_validate__`` instead.
        """
        flags = vars(self)  # Frozen dataclasses don't allow setting attributes
        if flags.get(_RuntimeValidatedDescriptor.KEY):
            return
        flags[_RuntimeValidatedDescriptor.KEY] = True

        try:
            opts = self.__runtime_generic_options__()

            if not opts.validate:
                return

            self.__runtime_generic_validate__(alias)
            for hook in made_with_alias:
                hook(self, alias)

            if opts.propagate:
                self.__runtime_generic_propagate_children__(
                    mapping_from_alias(alias, type(self))
                )
        except BaseException:
            # So that it is checked again next time
            flags[_RuntimeValidatedDescriptor.KEY] = False
            raise

    def __runtime_generic_propagate_children__(self, mapping: dict[Any, Any]) -> None:
        """
        Push ``__runtime_generic_post_init__`` into child ``RuntimeGeneric``
        instances from ``__runtime_generic_iter_children__``.

        Pass a pre-built mapping to avoid rebuilding it when calling from a
        custom ``__runtime_generic_post_init__`` override.
        """
        for val, resolved in self.__runtime_generic_iter_children__(mapping):
            propagate_runtime(val, resolved)


_alias_getattribute = GenericAlias.__getattribute__
_METHOD_TYPES = (MethodType, BuiltinMethodType)  # The latter for dict.fromkeys


class _RuntimeGenericAlias(GenericAlias):
    """
    Deferred constructor returned by ``__class_getitem__``.

    Each ``[]`` application binds more TypeVars; ``()`` constructs the instance.
    On call: resolves ``RuntimeOptions``, sets ContextVars, constructs, fires
    ``post_init``, then resets. Skips all machinery when ``opts.validate`` is False.
    """

    __slots__: tuple[str, ...] = ("_info",)  # pyright: ignore[reportUnannotatedClassAttribute, reportUninitializedInstanceVariable]

    def __new__(cls, origin: type, args: Any, /) -> Self:
        inst = super().__new__(cls, origin, args)
        _set_info(inst, None)

        params = getattr(origin, "__parameters__", ())
        args_tuple: tuple[Any, ...] = args if isinstance(args, tuple) else (args,)  # pyright: ignore[reportUnknownVariableType]
        has_tvt = any(isinstance(p, TypeVarTuple) for p in params)
        if not has_tvt and len(args_tuple) > len(params):
            raise TypeError(
                f"Too many arguments for {origin.__name__}: "
                + f"got {len(args_tuple)}, expected {len(params)}"
            )
        return inst

    @classmethod
    def from_generic_alias(cls, alias: GenericAlias) -> Self:
        return cls(get_origin(alias), get_args(alias))

    @override
    def __getitem__(self, typeargs: Any) -> Self:
        """Support progressive binding: ``MyClass[T][int]`` -> ``MyClass[int]``."""
        typeargs = _resolve_runtime_ctx(typeargs)
        subscripted: Self
        try:
            subscripted = _subscripted_alias(self, typeargs)
        except TypeError:  # As for ``__class_getitem__``
            subscripted = _subscripted_alias.__wrapped__(self, typeargs)
        return subscripted

    @override
    def __getattribute__(self, name: str, /) -> Any:
        """
        Validate instances made by classmethods, so ``MyList[int].full(...)`` is
        checked like ``MyList[int](...)``. ``GenericAlias`` forwards attributes to
        the origin class, which knows nothing about the alias.
        """
        # On the hot path of every construction, so keep the common exit cheap
        attr = _alias_getattribute(self, name)
        if type(attr) not in _METHOD_TYPES or name.startswith("_"):
            return attr

        if attr.__self__ is not get_origin(self):
            return attr
        origin: Any = attr.__self__

        @wraps(attr)
        def classmethod_through_alias(*args: Any, **kwargs: Any) -> Any:
            token = _calling_ctx.set(origin)
            try:
                obj = attr(*args, **kwargs)
            finally:
                _calling_ctx.reset(token)
            if (
                isinstance(obj, origin)
                and RuntimeOptions.resolve(_get_class_options(origin)).validate
            ):
                remember_alias(obj, self)
                obj.__runtime_generic_post_init__(self)
            return obj

        return classmethod_through_alias

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        info = alias_info(self)
        origin = info.origin

        if info.call is not None:
            return info.call(self, *args, **kwargs)

        if (
            info.quick_call is not None
            and info.is_within_bounds
            and len(args) == 1
            and not kwargs
            and not RuntimeOptions.is_overridden()
            and _runtime_alias_ctx.get() is None  # Else another one is being made
        ):
            obj = info.quick_call(self, info, args[0])
            if obj is not None:
                return obj

        if (
            info.quick_make is not None
            and not RuntimeOptions.is_overridden()
            and _runtime_alias_ctx.get() is None
        ):
            return info.quick_make(self, args, kwargs)

        opts = RuntimeOptions.resolve(_get_class_options(origin))
        if not opts.validate:
            return cast(Any, super()).__call__(*args, **kwargs)

        if not info.is_within_bounds:
            check_bounds(info)
        # So that the constructor leaves the checks to this, see ``_check_bare_calls``
        constructing_token = (
            _constructing_ctx.set(origin) if info.checks_bare_calls else None
        )
        typevar_token = _runtime_typevar_ctx.set(info.mapping)
        alias_token = _runtime_alias_ctx.set(self)  # type: ignore[arg-type]
        try:
            obj = cast(Any, super()).__call__(*args, **kwargs)
            remember_alias(obj, self)  # Python can't for frozen dataclasses
            obj.__runtime_generic_post_init__(self)
        finally:
            _runtime_typevar_ctx.reset(typevar_token)
            _runtime_alias_ctx.reset(alias_token)
            if constructing_token is not None:
                _constructing_ctx.reset(constructing_token)

        return obj


# ``typed``, as sizes such as 1 and True are equal
@lru_cache(maxsize=1024, typed=True)
def _made_alias(cls: type, item: Any) -> GenericAlias:
    return _RuntimeGenericAlias(cls, item)


@lru_cache(maxsize=1024, typed=True)
def _subscripted_alias(alias: Any, typeargs: Any) -> Any:
    subscripted = GenericAlias.__getitem__(alias, typeargs)
    return cast(Any, type(alias)).from_generic_alias(subscripted)


# ``GenericAlias`` looks up other attributes on the class it is of, so go around that
_info_slot: Any = _RuntimeGenericAlias.__dict__["_info"]
_get_info = _info_slot.__get__
_set_info = _info_slot.__set__


# ── Public API ────────────────────────────────────────────────────────────────


def remember_alias(obj: Any, alias: Any) -> None:
    """Keep ``alias`` where Python does when one is called to make an object."""
    cast(Any, vars(obj)).setdefault("__orig_class__", alias)


def remember_checked(obj: Any, alias: Any) -> None:
    """Keep that ``obj``, which is new, was made by ``alias`` and is right."""
    attributes: dict[str, Any] = cast(Any, vars(obj))
    attributes["__orig_class__"] = alias
    attributes[_RuntimeValidatedDescriptor.KEY] = True


def is_being_made(cls: type) -> bool:
    """
    Whether an alias of ``cls`` is making an object now. The one that is made only knows
    its type arguments after that.
    """
    alias = _runtime_alias_ctx.get()
    return _calling_ctx.get() is cls or (alias is not None and get_origin(alias) is cls)


def propagate_runtime(obj: Any, resolved_type: Any) -> None:
    """
    Fire ``__runtime_generic_post_init__`` on a RuntimeGeneric instance, with the part of
    ``resolved_type`` that describes it. No-op if there is none, such as for ``Any``.
    """
    if not isinstance(obj, RuntimeGeneric):
        return
    member = generic_member(resolved_type, obj)
    if member is not None and isinstance(obj, get_origin(member)):
        remember_alias(obj, member)
        obj.__runtime_generic_post_init__(member)


def get_runtime_origin(tp: Any) -> Any:
    """Like ``typing.get_origin`` but returns ``tp`` itself when there is no origin."""
    return get_origin(tp) or tp


@overload
def get_runtime_args(
    tp: TypeForm[RuntimeGeneric[Unpack[Ts]]],  # type: ignore[valid-type]
    upto: None = None,
) -> tuple[Unpack[Ts]]: ...
@overload
def get_runtime_args(
    tp: TypeForm[Any] | GenericAlias | TypeAliasType,  # type: ignore[valid-type]
    upto: type | None = None,
) -> tuple[Any, ...]: ...
def get_runtime_args(
    tp: TypeForm[Any] | GenericAlias | TypeAliasType,  # type: ignore[valid-type]
    upto: type | None = None,
) -> tuple[Any, ...]:
    """
    Return resolved type arguments, walking the full inheritance graph.

    Unlike ``typing.get_args``:

    - Bindings set in parent classes are visible.
    - Always returns a full-length tuple, filling PEP 696 TypeVar defaults:

            length, key, value = get_runtime_args(SizedDict[Literal[2]])
            # -> (Literal[2], Any, Any)

    - TypeVarTuple expands inline:

            a, *ts, b = get_runtime_args(MyClass[int, str, float, bool])

    Pass ``upto`` to stop the walk at a specific ancestor.
    The common case (``upto=None``, specialised alias) is LRU-cached.
    """
    if type(tp) is _RuntimeGenericAlias and upto is None:
        return alias_info(tp).args

    origin = get_runtime_origin(tp)

    if not hasattr(origin, "__orig_bases__"):
        return get_args(tp)

    info = alias_info(tp)
    if upto is not None:
        return _bfs_upto(origin, info.mapping, upto) or get_args(tp)
    return info.args


def get_runtime_mapping(
    tp: TypeForm[Any] | GenericAlias | TypeAliasType,  # type: ignore[valid-type]
) -> dict[Any, Any]:
    """
    Return the full TypeVar -> type mapping for a specialised generic.

    Unbound TypeVars map to themselves. Returns a fresh dict each call.
    Results are LRU-cached per alias.
    """
    origin = get_runtime_origin(tp)

    if not hasattr(origin, "__orig_bases__"):
        return {}

    return alias_info(tp).mapping.copy()


def is_runtime_specialised(
    tp: TypeForm[Any] | GenericAlias | TypeAliasType,  # type: ignore[valid-type]
) -> bool:
    """
    Return True when every TypeVar in ``tp``'s mapping is concretely bound:

        assert is_runtime_specialised(MyList[int])
    """
    origin = get_runtime_origin(tp)
    if not hasattr(origin, "__orig_bases__"):
        return True

    return not any(type(v) in _TV_TYPES for v in alias_info(tp).mapping.values())


def resolve_runtime_annotation(
    annotation: Any,
    tp: TypeForm[Any] | GenericAlias | TypeAliasType | RuntimeGeneric[Unpack[Ts]],  # type: ignore[valid-type]
) -> Any:
    """
    Substitute TypeVars in ``annotation`` using the bindings of ``tp``.

    ``tp`` may be a specialised alias, a fully-bound subclass, or a
    ``RuntimeGeneric`` instance:

        resolve_runtime_annotation(list[T], Box[int])   # list[int]
        resolve_runtime_annotation(T, Box[int]())        # int
    """
    if isinstance(tp, RuntimeGeneric):
        tp = type(tp)  # type: ignore[assignment]  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
    return _substitute(annotation, get_runtime_mapping(tp))  # pyright: ignore[reportUnknownArgumentType]


def clear_runtime_caches() -> None:
    """
    Invalidate all alias-keyed LRU caches.

    Not needed in normal usage — useful for test isolation when many distinct
    specialisations are constructed and you want to reclaim memory between runs.
    """
    _made_alias.cache_clear()
    _subscripted_alias.cache_clear()
    _cached_alias_info.cache_clear()
    _collect_inherited_bindings.cache_clear()

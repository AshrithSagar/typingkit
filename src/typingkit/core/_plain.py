"""
Plain types
=======
What a checker gets for annotations with typingkit's own types, which it doesn't know.
"""
# src/typingkit/core/_plain.py

# pyright: reportPrivateUsage = false

import sys
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Literal,
    NewType,
    ParamSpec,
    ParamSpecArgs,
    ParamSpecKwargs,
    Self,
    TypeGuard,
    Unpack,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import typing_extensions
from typing_extensions import TypeVar

import typingkit.core._callables as _callables
from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._dimexpr import DimExpr
from typingkit.core._parsed import (
    Parsed,
    _is_numpy_array,
    _parse,
)
from typingkit.core._tree import PyTree
from typingkit.core.generics import (
    _ALIAS_TYPES,
    RuntimeGeneric,
    _build_mapping,
    _substitute,
    is_unpacked,
    packed,
    typevar_bound,
)
from typingkit.core.mapping import SizedMapping
from typingkit.core.sequence import SizedSequence
from typingkit.core.sizes import SizeRange

__all__ = [
    "PlainTypes",
    "Scope",
    "by_name",
    "is_fixed_tuple",
    "resolved_bound",
    "unwrap_quoted",
]

_BOOLEANS: tuple[Any, ...] = (
    TypeGuard,
    typing_extensions.TypeGuard,
    typing_extensions.TypeIs,
)

# An alias that contains itself with ever longer type arguments never repeats. So stop
# after this many of the same one inside each other.
_MAX_DEPTH = 5


_PYTREE: Any = PyTree  # To type checkers, it isn't a class


@dataclass(frozen=True)
class Scope:
    """Where types that are strings are looked up: the names around a function."""

    module: Mapping[str, Any] = field(default_factory=dict[str, Any])
    type_params: Mapping[str, Any] = field(default_factory=dict[str, Any])
    # For the type parameters of the aliases that were met, which may be from elsewhere
    of_typevars: "dict[Any, Scope]" = field(default_factory=dict)


@dataclass(slots=True)
class _Alias:
    """What a type alias stands for, and the other aliases that this leads to."""

    value: Any
    is_replaced: bool
    reached: set[Any]


def _key(tp: Any) -> Any:
    """``tp``, or something that is the same for an equal one if it can't be hashed."""
    try:
        hash(tp)
    except TypeError:
        return repr(tp)
    return tp


class PlainTypes:
    """
    Replaces typingkit's own types in annotations, and collects what it comes across.
    """

    def __init__(self, scope: Scope) -> None:
        self.scope: Scope = scope
        # What typingkit checks itself
        self.parsed: list[Parsed] = []
        # The TypeVars that stand for a single int, which may be a size
        self.numbers: set[TypeVar] = set()
        # The TypeVars and aliases being replaced, which may contain themselves
        self._typevars: list[TypeVar] = []
        self._active: list[Any] = []
        # What is known about aliases, and those met while finding that out
        self._aliases: dict[Any, _Alias] = {}
        self._met: list[Any] | None = None
        # The results, by the alias and what they depend on
        self._replaced: dict[Any, Any] = {}
        # Whether this is in the type arguments of a Callable. A TypeVar can be anything
        # there, as only the function that is given may limit it
        self._in_callable: bool = False

    def replace_in_callable(self, tp: Any) -> Any:
        """``replace`` for what a function takes or returns that is given to another."""
        before, self._in_callable = self._in_callable, True
        try:
            return self.replace(tp)
        finally:
            self._in_callable = before

    def replace(self, tp: Any, is_single: bool = False) -> Any:
        """
        ``tp`` for a checker that only knows ordinary types. The same object if there is
        nothing to replace. ``is_single`` says that it is for one value, not for any
        number of them.
        """
        if isinstance(tp, TypeVar):
            if is_single:
                self.numbers.add(tp)
            return self._replace_typevar(tp)
        if tp is Self or isinstance(tp, (ParamSpecArgs, ParamSpecKwargs)):
            return Any
        if isinstance(tp, NewType):
            plain = self.replace(tp.__supertype__)
            return tp if plain is tp.__supertype__ else plain
        origin = get_origin(tp)
        if origin is Annotated:
            plain = self.replace(tp.__origin__, is_single)
            if plain is tp.__origin__:
                return tp
            return subscript_origin(Annotated, (plain, *tp.__metadata__))
        if isinstance(tp, _ALIAS_TYPES) or isinstance(origin, _ALIAS_TYPES):
            return self._replace_alias(tp, is_single)
        if origin is Literal:
            return tp
        if any(origin is boolean for boolean in _BOOLEANS):
            return bool
        if is_unpacked(tp):
            inner = packed(tp)
            plain = self.replace(inner)
            return tp if plain is inner else subscript_origin(Unpack, (plain,))
        cls = tp if origin is None else origin
        if isinstance(cls, type):
            if cls is _PYTREE:
                # Its leaves are checked one by one
                if origin is not None:
                    self._replace_own(tp, cls)
                return Any
            if cls is SizedSequence or cls is SizedMapping:
                return Any  # Can't be checked at runtime
            if issubclass(cls, (DimExpr, SizeRange)):
                return int
            if issubclass(cls, RuntimeGeneric) or _is_numpy_array(tp):
                return self._replace_own(tp, cls)
            if origin is not None and not _is_in_standard_library(cls):
                self._parse(tp)  # May have a shape too
        return self._replace_arguments(tp, origin, is_single)

    def _parse(self, tp: Any) -> None:
        parsed = _parse(tp)
        if parsed is not None:
            self.parsed.append(parsed)

    def _replace_own(self, tp: Any, cls: Any) -> Any:
        self._parse(tp)
        for arg in get_args(tp):
            self.replace(arg)  # Only for the sizes in it
        if not issubclass(cls, RuntimeGeneric):
            return cls
        plain = cls.__runtime_generic_plain_type__()
        if self._in_callable and is_union_origin(get_origin(plain)):
            return get_args(plain)[0]  # Others only stand in for it
        return plain

    def _replace_typevar(self, typevar: TypeVar) -> Any:
        if typevar in self._typevars or self._in_callable:
            return Any
        self._typevars.append(typevar)
        plain = self.replace(resolved_bound(typevar, self.scope))
        self._typevars.pop()
        return plain

    def _replace_alias(self, tp: Any, is_single: bool) -> Any:
        if self._met is not None:
            self._met.append(tp)
            return tp
        key = _key(tp)
        if key not in self._aliases:
            if self._active:
                return Any  # Too deep
            self._explore(tp)
        alias = self._aliases[key]
        if not alias.is_replaced:
            return tp
        if key in self._active:
            # The alias would bring back what was replaced, so nothing is known here
            return Any
        around = frozenset(alias.reached.intersection(self._active))
        typevars = frozenset(self._typevars)
        result = key, around, typevars, is_single, self._in_callable
        if result not in self._replaced:
            self._active.append(key)
            self._replaced[result] = self.replace(alias.value, is_single)
            self._active.pop()
        return self._replaced[result]

    def _explore(self, tp: Any) -> None:
        """
        Find out which aliases that ``tp`` leads to have something to replace, going over
        each of them once, as there are many ways through those that contain each other.
        """
        typevars, self._typevars = self._typevars, []
        todo: deque[tuple[Any, tuple[Any, ...]]] = deque([(tp, ())])
        while todo:
            tp, path = todo.popleft()
            key = _key(tp)
            if key in self._aliases:
                continue
            value, is_quoted = _alias_value(tp, self.scope)
            met: list[Any] = []
            self._met = met
            is_replaced = self.replace(value) is not value or is_quoted
            self._aliases[key] = _Alias(value, is_replaced, set(map(_key, met)))
            path = (*path, get_origin(tp) or tp)
            todo.extend(
                (other, path)
                for other in met
                if path.count(get_origin(other) or other) < _MAX_DEPTH
            )
        self._met = None
        self._typevars = typevars

        is_done = False
        while not is_done:
            is_done = True
            for alias in reversed(self._aliases.values()):
                count = len(alias.reached)
                for key in tuple(alias.reached):
                    other = self._aliases.get(key)
                    if other is not None:
                        alias.reached |= other.reached
                        if other.is_replaced and not alias.is_replaced:
                            alias.is_replaced, is_done = True, False
                if len(alias.reached) != count:
                    is_done = False

    def _replace_arguments(self, tp: Any, origin: Any, is_single: bool) -> Any:
        args = get_args(tp)
        is_single = is_single and (
            is_union_origin(origin) or (origin is tuple and is_fixed_tuple(args))
        )
        if origin is Callable:
            plain = tuple(map(self._replace_in_callable, args))
        else:
            plain = tuple(self._replace_argument(arg, is_single) for arg in args)
        if all(new is old for new, old in zip(plain, args)):
            return tp
        try:
            return subscript_origin(origin, plain)
        except TypeError:  # It only allows some type arguments
            return origin

    def _replace_argument(self, arg: Any, is_single: bool) -> Any:
        if not isinstance(arg, (list, tuple)):
            return self.replace(arg, is_single)
        types: Iterable[Any] = cast(Any, arg)
        plain = [self.replace(tp) for tp in types]
        if all(new is old for new, old in zip(plain, types)):
            return cast(Any, arg)
        return type(cast(Any, arg))(plain)

    def _replace_in_callable(self, arg: Any) -> Any:
        """For the result in ``Callable[[int, str], None]``, or the list before that."""
        if isinstance(arg, ParamSpec):
            return arg
        before, self._in_callable = self._in_callable, True
        try:
            return self._replace_argument(arg, False)
        finally:
            self._in_callable = before


def is_fixed_tuple(args: tuple[Any, ...]) -> bool:
    """Whether a ``tuple`` with these type arguments has a fixed number of items."""
    return not any(arg is Ellipsis or is_unpacked(arg) for arg in args)


def _is_in_standard_library(cls: Any) -> bool:
    return cls.__module__.partition(".")[0] in sys.stdlib_module_names


def _is_quoted(tp: Any) -> bool:
    """Whether there is a type in ``tp`` that is a string, as in ``list["int"]``."""
    if isinstance(tp, (str, ForwardRef)):
        return True
    if isinstance(tp, (list, tuple)):  # In Callable[[...], None], or constraints
        return any(map(_is_quoted, cast(Iterable[Any], tp)))
    origin = get_origin(tp)
    if origin is Annotated:
        return _is_quoted(tp.__origin__)
    return origin is not Literal and any(map(_is_quoted, get_args(tp)))


def _evaluate(tp: Any, scope: Scope) -> Any:
    """``tp`` with the types in it that are strings, as if it were an annotation."""
    holder: Any = SimpleNamespace(__annotations__={"tp": tp})
    module, type_params = dict(scope.module), dict(scope.type_params)
    return get_type_hints(holder, module, type_params, include_extras=True)["tp"]


def _module_of(obj: Any) -> Mapping[str, Any]:
    return getattr(sys.modules.get(obj.__module__), "__dict__", {})


def by_name(typevars: Iterable[Any]) -> dict[str, Any]:
    return {typevar.__name__: typevar for typevar in typevars}


def resolved_bound(typevar: TypeVar, scope: Scope) -> Any:
    """The types that a TypeVar can be."""
    bound = typevar_bound(typevar)
    if not _is_quoted(bound):
        return bound
    scope = scope.of_typevars.get(typevar, scope)
    # Those in def f[T: "..."] don't say what module they are from
    module = scope.module if typevar.__module__ == "typing" else _module_of(typevar)
    type_params = {**scope.type_params, typevar.__name__: typevar}
    return _evaluate(bound, Scope(module, type_params))


def _alias_value(tp: Any, scope: Scope) -> tuple[Any, bool]:
    """
    What a type alias stands for, with its type arguments, and whether that was quoted.
    Unwraps only that one.
    """
    alias = get_origin(tp) or tp
    own_scope = Scope(_module_of(alias), by_name(alias.__type_params__))
    scope.of_typevars.update(dict.fromkeys(alias.__type_params__, own_scope))
    value = alias.__value__
    is_quoted = _is_quoted(value)
    if is_quoted:
        value = _evaluate(value, own_scope)
    if alias is not tp:
        mapping, _ = _build_mapping(alias.__type_params__, get_args(tp))
        value = _substitute(value, mapping)
    return value, is_quoted


def unwrap_quoted(tp: Any, scope: Scope) -> Any:
    """Like ``unwrap_annotation``, but evaluates types that are strings in aliases."""
    while True:
        if isinstance(tp, _ALIAS_TYPES) or isinstance(get_origin(tp), _ALIAS_TYPES):
            tp, _ = _alias_value(tp, scope)
        elif get_origin(tp) is Annotated:
            tp = tp.__origin__
        elif isinstance(tp, NewType):
            tp = tp.__supertype__
        else:
            return tp


def _types_in_callable(tp: Any, func: Any) -> Any:
    scope = Scope()
    if func is not None:
        scope = Scope(func.__globals__, by_name(func.__type_params__))
    return PlainTypes(scope).replace_in_callable(tp)


_callables.replace_types = _types_in_callable

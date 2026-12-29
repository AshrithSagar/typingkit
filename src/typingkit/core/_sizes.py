"""
Sizes in effect
=======
The sizes that TypeVars are bound to while a function under ``enforce_types`` runs, and
which TypeVars of a class are the same size as those of the classes it extends.
"""
# src/typingkit/core/_sizes.py

# pyright: reportPrivateUsage = false

from collections import deque
from collections.abc import Iterator, Mapping, MutableMapping
from contextvars import ContextVar
from functools import lru_cache
from types import MappingProxyType
from typing import Any, NamedTuple, get_args, get_origin, override

from typing_extensions import NoDefault, TypeVar

from typingkit.core._validators import LengthConstraint, LengthError, length_constraint
from typingkit.core.generics import (
    _build_mapping,
    _declared_bases,
    alias_info,
    unwrap_annotation,
)

_NONE: Mapping[TypeVar, int] = MappingProxyType({})

method_sizes = ContextVar[Mapping[TypeVar, int]]("method_sizes", default=_NONE)
"""Those of the function's own TypeVars."""

class_sizes = ContextVar[Mapping[TypeVar, int]]("class_sizes", default=_NONE)
"""Those of the TypeVars of the class it is a method of."""


# ── Classes that extend others ────────────────────────────────────────────────


class ClassSizes(NamedTuple):
    """
    Where the instances of a class keep the sizes of TypeVars, as the classes that it
    extends may have others for the same size, or the same one for another size.
    """

    keys: Mapping[type, Mapping[TypeVar, Any]]
    """
    For each generic class in it, the key of each of its TypeVars. That is the TypeVar of
    the class itself if it was passed on, as in ``class Child(Parent[N])``.
    """

    given: Mapping[Any, LengthConstraint]
    """The sizes that all instances may have, as in ``Parent[Literal[3]]``."""


@lru_cache(maxsize=1024)
def sizes_of_class(cls: type) -> ClassSizes:
    """Follow the TypeVars of ``cls`` through the classes that it extends."""
    own: dict[TypeVar, Any] = {
        p: p for p in getattr(cls, "__parameters__", ()) if isinstance(p, TypeVar)
    }
    keys: dict[type, Mapping[TypeVar, Any]] = {cls: own}
    given: dict[Any, LengthConstraint] = {}
    todo = deque([cls])
    while todo:
        current = todo.popleft()
        known = keys[current]
        for base in _declared_bases(current):
            origin: Any = get_origin(base) or base
            if origin in keys:
                continue
            keys[origin] = found = dict[TypeVar, Any]()
            todo.append(origin)
            parameters: tuple[Any, ...] = getattr(origin, "__parameters__", ())
            try:
                arguments, _ = _build_mapping(parameters, get_args(base))
            except TypeError:  # Not given all of them
                arguments = dict.fromkeys(parameters)
            for typevar, argument in arguments.items():
                if not isinstance(typevar, TypeVar):
                    continue
                argument = unwrap_annotation(argument)
                key = found[typevar] = (
                    known.get(argument) if isinstance(argument, TypeVar) else None
                ) or (origin, typevar)
                allowed = _allowed_sizes(argument)
                if allowed is not None:
                    given[key] = allowed
    return ClassSizes(keys, given)


def _allowed_sizes(argument: Any) -> LengthConstraint:
    """The sizes that a type argument allows. None if any, or if it isn't about sizes."""
    argument = unwrap_annotation(argument)
    if isinstance(argument, TypeVar):
        return None
    try:
        return length_constraint(argument)
    except (LengthError, TypeError):
        return None


def sizes_given_by(alias: Any, cls: type) -> Mapping[Any, LengthConstraint]:
    """
    The sizes that an instance of ``cls`` may have if it was made with ``alias``, such as
    ``Model[Literal[3]]``, by the same keys as those of ``cls``.
    """
    try:
        info = alias_info(alias)
        name = f"sizes of {id(cls)}"  # An alias of a class may be for a child of it
        known = info.prepared.get(name)
        if known is not None and known[0] is cls:
            found: Mapping[Any, LengthConstraint] = known[1]
            return found
        keys = sizes_of_class(cls).keys.get(info.origin, {})
        given = {
            key: allowed
            for typevar, key in keys.items()
            if (allowed := _allowed_sizes(info.mapping.get(typevar))) is not None
        }
    except (TypeError, NameError):  # Not an alias, or with names that aren't defined
        return {}
    info.prepared[name] = cls, given
    return given


@lru_cache(maxsize=1024)
def default_sizes(cls: type) -> Mapping[Any, LengthConstraint]:
    """The sizes that an instance may have if it was made without type arguments."""
    given: dict[Any, LengthConstraint] = {}
    for typevar in sizes_of_class(cls).keys[cls]:
        default = getattr(typevar, "__default__", NoDefault)
        if default is not NoDefault:
            allowed = _allowed_sizes(default)
            if allowed is not None:
                given[typevar] = allowed
    return given


class SizesOfBase(MutableMapping[TypeVar, int]):
    """The sizes of an instance, by the TypeVars of a class that its own one extends."""

    __slots__: tuple[str, ...] = ("_sizes", "_keys")

    def __init__(self, sizes: dict[Any, int], keys: Mapping[TypeVar, Any]) -> None:
        self._sizes: dict[Any, int] = sizes
        self._keys: Mapping[TypeVar, Any] = keys

    @override
    def __getitem__(self, typevar: TypeVar) -> int:
        return self._sizes[self._keys[typevar]]

    @override
    def __setitem__(self, typevar: TypeVar, size: int) -> None:
        self._sizes[self._keys[typevar]] = size

    @override
    def __delitem__(self, typevar: TypeVar) -> None:
        del self._sizes[self._keys[typevar]]

    @override
    def __iter__(self) -> Iterator[TypeVar]:
        return (t for t, key in self._keys.items() if key in self._sizes)

    @override
    def __len__(self) -> int:
        return sum(1 for _ in self)

"""
Sizes of instances
=======
The sizes that each instance keeps for the TypeVars of its class, between the calls of its
methods.
"""
# src/typingkit/core/_instances.py

# pyright: reportPrivateUsage = false

import weakref
from collections.abc import Mapping
from functools import lru_cache
from threading import RLock
from typing import Any, cast

from typingkit.core._dims import Size
from typingkit.core._sizes import (
    SizeConstraint,
    SizesOfBase,
    default_sizes,
    describe_sizes,
    is_size_allowed,
    only_size,
    sizes_given_by,
    sizes_of_class,
)
from typingkit.core._validators import SizeError
from typingkit.core.generics import RuntimeGeneric, is_being_made, made_with_alias

# By ``id`` of the instance, since instances may be unhashable
_instance_sizes: "dict[int, InstanceSizes]" = {}


@lru_cache(maxsize=1024)
def keys_of_class(cls: type, defined_in: tuple[str, str]) -> Mapping[Any, Any]:
    """
    The TypeVars of the class that a method is defined in, with their keys in the sizes of
    an instance of ``cls``. Those of ``cls`` if it isn't known, as for a function that was
    made into a method later.
    """
    keys = sizes_of_class(cls).keys
    for base in cls.__mro__:
        if (base.__module__, base.__qualname__) == defined_in:
            return keys.get(base, {})
    return keys[cls]


class InstanceSizes:
    """The sizes of an instance by the keys of ``sizes_of_class``."""

    __slots__: tuple[str, ...] = (
        "ref",
        "sizes",
        "limits",
        "lock",
        "source",
        "may_have_defaults",
        "_given",
    )

    def __init__(self) -> None:
        self.ref: weakref.ref[Any] | None = None
        self.sizes: dict[Any, Size] = {}
        # Those that aren't known yet, but can't be anything
        self.limits: dict[Any, SizeConstraint] = {}
        self.lock: RLock | None = None
        # What the instance was made with, and what that says
        self.source: Any = None
        self.may_have_defaults: bool = False
        self._given: Mapping[Any, SizeConstraint] = {}

    def read(self, instance: Any) -> None:
        """
        Find out what sizes the instance was made with. Python only says so once its
        ``__init__`` is done, which may have called methods before.
        """
        cls = cast(Any, type(instance))
        source = _alias_of(instance)
        # Without type arguments, only this may still be found out
        self.may_have_defaults = source is None and bool(default_sizes(cls))
        if source is None:
            source = cls if _has_defaults(cls) else _UNKNOWN
        if source is self.source:
            return
        given = dict(sizes_of_class(cls).given)
        if source is cls:
            given.update(default_sizes(cls))
        elif source is not _UNKNOWN:
            given.update(sizes_given_by(source, cls))
        for key in self._given.keys() - given.keys():
            self.sizes.pop(key, None)  # From a default that doesn't count after all
        self.limits = given
        for key, allowed in given.items():
            size = only_size(allowed)
            if size is not None:
                self.sizes[key] = size
            elif key in self.sizes and not is_size_allowed(self.sizes[key], allowed):
                del self.sizes[key]
        self.source, self._given = source, given


_UNKNOWN: Any = object()


def _has_defaults(cls: Any) -> bool:
    """Whether an instance that says no type arguments has the defaults, for sure."""
    return (
        bool(default_sizes(cls))
        and not is_being_made(cls)
        and issubclass(cls, RuntimeGeneric)  # Last, as type checkers narrow it
    )


def _alias_of(instance: Any) -> Any:
    """The alias that made ``instance``, such as ``Model[int]``. None if there is none."""
    try:
        # Not with getattr, as the class may have a ``__getattr__`` of its own
        attributes = object.__getattribute__(instance, "__dict__")
    except AttributeError:
        return None
    return attributes.get("__orig_class__")


def sizes_of_instance(instance: Any) -> InstanceSizes:
    """
    Get or create the class-level TypeVar bindings of an instance, and their lock.

    They are dropped when the instance is, so a new object that reuses its ``id``
    starts afresh. Without weak reference support (``__slots__`` classes that don't
    list ``__weakref__``), bindings can't be tracked and last for one call only. That
    needs no lock.
    """
    key = id(instance)
    known = _instance_sizes.get(key)
    if known is None:

        def release(ref: weakref.ref[Any]) -> None:
            entry = _instance_sizes.get(key)
            if entry is not None and entry.ref is ref:
                _instance_sizes.pop(key)

        known = InstanceSizes()
        try:
            known.ref = weakref.ref(instance, release)
        except TypeError:
            known.read(instance)
            return known
        known.lock = RLock()
        known = _instance_sizes.setdefault(key, known)
    source = _alias_of(instance) or _UNKNOWN
    if known.source is source and not known.may_have_defaults:
        return known  # Nothing new, as in most calls
    if known.lock is not None:
        with known.lock:
            known.read(instance)
    return known


type _Known = tuple[Mapping[Any, Any], Mapping[Any, Size], Mapping[Any, Size]]


def known_sizes(instance: Any, defined_in: tuple[str, str]) -> _Known | None:
    """
    For a method from ``defined_in``: the keys of the TypeVars of its class, the sizes that
    ``instance`` has by those keys, and by the TypeVars. None if there may be news.
    """
    cls = cast(Any, type(instance))
    keys = keys_of_class(cls, defined_in)
    if not keys:
        return keys, keys, keys
    known = _instance_sizes.get(id(instance))
    if (
        known is None
        or known.may_have_defaults
        or known.source is not (_alias_of(instance) or _UNKNOWN)
    ):
        return None
    sizes = known.sizes
    if keys is sizes_of_class(cls).keys[cls]:
        return keys, sizes, sizes
    return keys, sizes, SizesOfBase(sizes, keys)


def _check_made(instance: Any, alias: Any) -> None:
    """Compare the sizes that ``__init__`` has set to those that ``alias`` says."""
    known = _instance_sizes.get(id(instance))
    if known is None or known.ref is None or known.ref() is not instance:
        return
    for key, allowed in sizes_given_by(alias, cast(Any, type(instance))).items():
        size = known.sizes.get(key)
        if size is not None and not is_size_allowed(size, allowed):
            typevar = cast(Any, key)[1] if isinstance(key, tuple) else key
            assert allowed is not None
            raise SizeError(
                f"In {alias}(...), [{typevar}] "
                + f"expected {describe_sizes(allowed)}, got {size}"
            )


made_with_alias.append(_check_made)

"""
Protocols
=======
Whether a value has what a ``Protocol`` says, also without ``@runtime_checkable``.
"""
# src/typingkit/core/_protocols.py

from collections.abc import Mapping
from functools import lru_cache
from inspect import getattr_static
from types import FunctionType
from typing import Any, cast

__all__ = ["is_protocol", "what_is_missing"]


def is_protocol(cls: Any) -> bool:
    return getattr(cls, "_is_protocol", False) is True


def what_is_missing(value: Any, cls: Any) -> str | None:
    """
    What the protocol ``cls`` has that ``value`` doesn't, for an error message. None if it
    has everything. Doesn't look at the types of attributes, or of what a method takes.
    """
    value_type: Any = cast(Any, type(value))
    if cls in value_type.__mro__:
        return None
    for name, is_method in _members(cls).items():
        what = f"{'method' if is_method else 'attribute'} `{name}`"
        try:
            # Without running code of the value, such as that of a property
            found = getattr_static(value, name)
        except AttributeError:
            if not _has(value, name):
                return f"has no {what}"
            continue
        is_descriptor = hasattr(cast(Any, type(found)), "__get__")
        if is_method and not callable(found) and not is_descriptor:
            return f"has a `{name}` that isn't a method"
    if getattr(cls, "_is_runtime_protocol", False) and not isinstance(value, cls):
        return "doesn't have what it needs"
    return None


def _has(value: Any, name: str) -> bool:
    """Whether there is one after all, from a ``__getattr__``."""
    try:
        return hasattr(value, name)
    except Exception:  # Any, as this is code of the value
        return True


@lru_cache(maxsize=256)
def _members(cls: Any) -> Mapping[str, bool]:
    """The attributes of a protocol, and whether each is a method."""
    kinds = FunctionType, classmethod, staticmethod
    names = sorted(getattr(cls, "__protocol_attrs__", ()))
    return {name: isinstance(getattr_static(cls, name, None), kinds) for name in names}

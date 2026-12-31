"""
Self
=======
What ``Self`` stands for in a method, which depends on the class of the instance.
"""
# src/typingkit/core/_self.py

# pyright: reportPrivateUsage = false

from collections.abc import Iterable
from typing import Any, Literal, Self, cast, get_args, get_origin

from typingkit.core.generics import _with_args

_SELF: Any = Self


def mentions_self(tp: Any) -> bool:
    if tp is _SELF:
        return True
    inside: Iterable[Any] = cast(Any, tp) if isinstance(tp, list) else get_args(tp)
    return get_origin(tp) is not Literal and any(map(mentions_self, inside))


def replace_self(tp: Any, by: Any) -> Any:
    """``tp`` with ``by`` in place of each ``Self``."""
    if tp is _SELF:
        return by
    if not mentions_self(tp):
        return tp
    if isinstance(tp, list):  # The parameters in Callable[[Self], None]
        return [replace_self(arg, by) for arg in cast(Iterable[Any], tp)]
    return _with_args(tp, tuple(replace_self(arg, by) for arg in get_args(tp)))


def replace_in_method(
    hints: dict[str, Any], first: str, owner: Any, defined_in: tuple[str, str]
) -> dict[str, Any] | None:
    """
    The annotations of a method without ``Self``. ``first`` is its first parameter, and
    ``owner`` what that was given: an instance, or the class for a class method. None if
    it isn't one of the class that the function was defined in.

    To type checkers, ``Self`` is what the variable was declared as, which may be any class
    between that one and the one of the instance. So another argument can be of the former,
    and a method that takes one may return it.
    """
    cls: Any = cast(Any, type(owner))
    base = _class_in(cls, defined_in)
    if base is None and isinstance(owner, type):
        cls = cast(Any, owner)
        base = _class_in(cls, defined_in)
    if base is None:
        return None
    widest: Any = Any if getattr(base, "_is_protocol", False) else base
    others = [hint for name, hint in hints.items() if name not in (first, "return")]
    of_result: Any = widest if any(map(mentions_self, others)) else cls
    return {
        name: replace_self(
            hint, Any if name == first else of_result if name == "return" else widest
        )
        for name, hint in hints.items()
    }


def _class_in(cls: type, defined_in: tuple[str, str]) -> type | None:
    for base in cls.__mro__:
        if (base.__module__, base.__qualname__) == defined_in:
            return base
    return None

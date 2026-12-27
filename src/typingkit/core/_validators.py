"""
Runtime validators
=======
"""
# src/typingkit/core/_validators.py

import numbers
from collections.abc import Iterable, Sized
from types import NoneType
from typing import Any, Literal, TypeVar, get_args, get_origin

from typing_extensions import NoDefault

from typingkit._compat import is_union_origin

__all__ = [
    "ItemError",
    "validate_items",
    "LengthError",
    "validate_length",
]


class LengthError(Exception):
    """Raised when an object's length doesn't match the expected length."""


# Sentinel returned by _coerce_length when a length constraint is trivially satisfied.
_UNCONSTRAINED = object()


def _coerce_length(length: Any) -> Any:
    """
    Normalise a length annotation into one of:
      - ``_UNCONSTRAINED``  — no check needed (TypeVar with no default, Any, bare int type)
      - ``int``             — exact required length
      - ``frozenset[int]``  — one of several allowed lengths (from Literal / Union)

    Raises ``LengthError`` for explicitly invalid annotations (e.g. ``NoneType``).
    """
    # Unbound TypeVar — fall back to its default, or treat as unconstrained
    if isinstance(length, TypeVar):
        default = getattr(length, "__default__", None)
        if default is None or default is length:
            return _UNCONSTRAINED
        return _coerce_length(default)

    # Any / bare int supertype — unconstrained
    if length is Any:
        return _UNCONSTRAINED
    if isinstance(length, type):
        if length is NoneType:
            raise LengthError(f"Invalid length annotation: {length!r}")
        if issubclass(length, int):
            return _UNCONSTRAINED  # e.g. Length=int means "any integer length"

    origin = get_origin(length)

    # Literal[a, b, ...] -> frozenset of ints
    if origin is Literal:
        return _coerce_union_args(get_args(length))

    # X | Y | Z  ->  union of coerced results
    if is_union_origin(origin):
        return _coerce_union_args(get_args(length))

    # Concrete int (e.g. Literal[3] already resolved, or bare 3)
    if isinstance(length, int):
        return length

    return _UNCONSTRAINED  # Unknown annotation shape — Skip


def _coerce_union_args(args: tuple[Any, ...]) -> Any:
    """Collapse a sequence of length annotations into a single ``frozenset`` or scalar."""
    collected = set[int]()
    for arg in args:
        coerced = _coerce_length(arg)
        if coerced is _UNCONSTRAINED:
            return _UNCONSTRAINED  # Any branch being unconstrained -> whole union is
        if isinstance(coerced, frozenset):
            collected |= coerced
        else:
            collected.add(coerced)
    return frozenset(collected) if len(collected) != 1 else next(iter(collected))  # type: ignore[arg-type]


def validate_length(obj: Sized, length: Any) -> None:
    """
    Assert that ``len(obj)`` satisfies the ``length`` annotation.

    ``length`` may be a concrete ``int``, a ``TypeVar``, ``Literal[...]``,
    a ``Union`` of the above, or ``Any``.  Unconstrained annotations (bare
    ``int`` type, unbound ``TypeVar``, ``Any``) are accepted without a check.
    """
    constraint = _coerce_length(length)
    if constraint is _UNCONSTRAINED:
        return None

    actual = len(obj)

    if isinstance(constraint, frozenset):
        if actual not in constraint:
            allowed = ", ".join(str(val) for val in sorted(constraint))  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType, reportArgumentType]
            raise LengthError(
                f"Length mismatch: expected one of {{{allowed}}}, got {actual}"
            )
    else:
        if actual != constraint:
            raise LengthError(f"Length mismatch: expected {constraint}, got {actual}")

    return None


class ItemError(Exception):
    """Raised when an item's type doesn't match the expected element type."""


_NUMERIC_TOWER: dict[type, type] = {
    complex: numbers.Complex,
    float: numbers.Real,
    int: numbers.Integral,
}


def _is_assignable(value: Any, expected_type: Any) -> bool:
    if expected_type is Any:
        return True
    if expected_type is None:
        return value is None
    if isinstance(expected_type, TypeVar):
        # Unbound: fall back to its default, or accept anything
        default = getattr(expected_type, "__default__", NoDefault)
        return default is NoDefault or _is_assignable(value, default)
    abstract = _NUMERIC_TOWER.get(expected_type)
    if abstract is not None:
        return isinstance(value, abstract)
    origin = get_origin(expected_type)
    if is_union_origin(origin):
        return any(_is_assignable(value, arg) for arg in get_args(expected_type))
    if origin is Literal:
        # Compare types too, since True == 1
        return any(
            type(value) is type(arg) and value == arg for arg in get_args(expected_type)
        )
    try:
        return isinstance(value, origin if origin is not None else expected_type)
    except TypeError:
        return False


def validate_items(items: Iterable[Any], item_type: Any) -> None:
    for index, item in enumerate(items):
        if not _is_assignable(item, item_type):
            expected = item_type.__name__ if isinstance(item_type, type) else item_type
            raise ItemError(
                f"Item at index {index}: expected {str(expected)!r},"
                + f" got {type(item).__name__!r}"
            )

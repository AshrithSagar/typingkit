"""
Runtime validators
=======
"""
# src/typingkit/core/_validators.py

import reprlib
from collections.abc import Callable, Collection, Sized
from functools import lru_cache
from types import NoneType
from typing import (
    Any,
    Literal,
    NoReturn,
    TypeVar,
    get_args,
    get_origin,
)

from typing_extensions import NoDefault, is_typeddict

from typingkit._compat import is_union_origin
from typingkit.core._callables import what_is_wrong
from typingkit.core._matching import DEFAULT_MATCHER, is_instance
from typingkit.core._protocols import is_protocol, what_is_missing
from typingkit.core._values import split_rules
from typingkit.core.generics import typevar_bound, unwrap_annotation
from typingkit.core.sizes import get_size_bounds, is_size_range

__all__ = [
    "ItemError",
    "describe_mismatch",
    "validate_items",
    "validate_mapping",
    "validate_members",
    "LengthError",
    "SizeError",
    "validate_length",
]


class LengthError(Exception):
    """Raised when an object's length doesn't match the expected length."""


class SizeError(Exception):
    """Raised when sizes that share a TypeVar differ."""


class StructureError(Exception):
    """Raised when a ``PyTree`` doesn't have the same structure as another."""


# The allowed lengths, as inclusive (lowest, highest) ranges. A highest of None means
# no limit, and a constraint of None that any length is allowed.
type LengthConstraint = tuple[tuple[int, int | None], ...] | None


def length_constraint(length: Any) -> LengthConstraint:
    """
    Normalise a length annotation: a concrete ``int``, ``Literal[...]``, a size limit
    such as ``AtMost[...]``, a ``Union`` of those, a ``TypeVar``, ``int`` or ``Any``.

    Raises ``LengthError`` for explicitly invalid annotations (e.g. ``NoneType``).
    """
    return _length_constraint(unwrap_annotation(length))


@lru_cache(maxsize=1024, typed=True)
def _length_constraint(length: Any) -> LengthConstraint:
    if isinstance(length, TypeVar):
        # Not given a size: fall back to its default, or what its bound allows
        default = getattr(length, "__default__", NoDefault)
        if default is length:
            return None
        return length_constraint(
            typevar_bound(length) if default is NoDefault else default
        )

    if length is NoneType:
        raise LengthError(f"Invalid length annotation: {length!r}")

    if isinstance(length, int):
        return ((length, length),)

    if is_size_range(length):
        low, high = (_single_length(bound) for bound in get_size_bounds(length))
        if low is not None and high is not None and low > high:
            raise TypeError(f"{length} is empty")
        return ((low or 0, high),)

    origin = get_origin(length)
    if origin is Literal or is_union_origin(origin):
        ranges = set[tuple[int, int | None]]()
        for arg in get_args(length):
            constraint = length_constraint(arg)
            if constraint is None:
                return None  # Any branch being unconstrained -> whole union is
            ranges.update(constraint)
        return tuple(sorted(ranges, key=lambda r: (r[0], r[1] is None, r[1])))

    return None  # ``Any``, ``int``, or an unknown annotation


def _single_length(bound: Any) -> int | None:
    """The value of one bound of a size limit, or None if it isn't fixed."""
    constraint = None if bound is None else length_constraint(bound)
    if constraint is None:
        return None
    low, high = constraint[0]
    if len(constraint) > 1 or low != high:
        raise TypeError(f"Expected a single size as a limit, got {bound}")
    return low


def is_length_allowed(actual: int, constraint: LengthConstraint) -> bool:
    if constraint is None:
        return True
    for low, high in constraint:
        if low <= actual and (high is None or actual <= high):
            return True
    return False


def describe_lengths(constraint: tuple[tuple[int, int | None], ...]) -> str:
    """Describe the allowed lengths, for an error message."""
    if len(constraint) > 1 and all(low == high for low, high in constraint):
        return f"one of {{{', '.join(str(low) for low, _ in constraint)}}}"
    return " or ".join(
        f"at least {low}"
        if high is None
        else str(low)
        if low == high
        else f"at most {high}"
        if low == 0
        else f"{low} to {high}"
        for low, high in constraint
    )


def check_length(actual: int, constraint: LengthConstraint) -> None:
    """Raise ``LengthError`` unless ``constraint`` allows a length of ``actual``."""
    if constraint is not None and not is_length_allowed(actual, constraint):
        raise LengthError(
            f"Length mismatch: expected {describe_lengths(constraint)}, got {actual}"
        )


def validate_length(obj: Sized, length: Any) -> None:
    """Assert that ``len(obj)`` satisfies the ``length`` annotation."""
    check_length(len(obj), length_constraint(length))


class ItemError(Exception):
    """Raised when an item's type doesn't match the expected element type."""


def describe_mismatch(value: Any, expected_type: Any) -> str:
    """What was expected and what ``value`` is instead, for an error message."""
    ruled = split_rules(expected_type)
    if ruled is not None:
        broken = (
            ruled.first_broken(value)
            if DEFAULT_MATCHER.fits(value, ruled.plain)
            else None
        )
        if broken is not None:
            got = broken.explain(value) or reprlib.repr(value)
            return f"expected {broken.text}, got {got}"
        expected_type = ruled.plain  # Its type is wrong, or something inside of it
    expected = (
        expected_type.__name__ if isinstance(expected_type, type) else expected_type
    )
    unwrapped = unwrap_annotation(expected_type)
    origin = get_origin(unwrapped)
    if is_typeddict(origin or unwrapped):
        origin = dict
    if is_protocol(origin or unwrapped):
        missing = what_is_missing(value, origin or unwrapped)
        if missing is not None:
            return f"expected {str(expected)!r}, got {type(value).__name__!r}, which {missing}"
    if origin is Callable and callable(value):
        wrong = what_is_wrong(value, unwrapped)
        if wrong is not None:
            name = getattr(value, "__name__", None) or type(value).__name__
            return f"expected {str(expected)!r}, got {name!r}, which {wrong}"
    # Show the value if its own type is right, so what is wrong is inside it. Also if that
    # may be, or if only some values are allowed.
    show = (
        origin is Literal
        or is_union_origin(origin)
        or (isinstance(origin, type) and is_instance(value, origin))
    )
    got = reprlib.repr(value) if show else repr(type(value).__name__)
    return f"expected {str(expected)!r}, got {got}"


def _raise_item_error(what: str, item: Any, item_type: Any) -> NoReturn:
    raise ItemError(f"{what}: {describe_mismatch(item, item_type)}")


def validate_items(items: Collection[Any], item_type: Any, start: int = 0) -> None:
    if DEFAULT_MATCHER.all_fit(items, item_type):
        return
    for index, item in enumerate(items, start):
        if not DEFAULT_MATCHER.fits(item, item_type):
            _raise_item_error(f"Item at index {index}", item, item_type)


def validate_members(items: Collection[Any], item_type: Any) -> None:
    """Like ``validate_items``, for items without an order."""
    if DEFAULT_MATCHER.all_fit(items, item_type):
        return
    for item in items:
        if not DEFAULT_MATCHER.fits(item, item_type):
            _raise_item_error(f"Item {item!r}", item, item_type)


def validate_mapping(
    pairs: Collection[tuple[Any, Any]], key_type: Any, value_type: Any
) -> None:
    keys, values = zip(*pairs) if pairs else ((), ())
    if DEFAULT_MATCHER.all_fit(keys, key_type) and DEFAULT_MATCHER.all_fit(
        values, value_type
    ):
        return
    for key, value in pairs:
        if not DEFAULT_MATCHER.fits(key, key_type):
            _raise_item_error(f"Key {key!r}", key, key_type)
        if not DEFAULT_MATCHER.fits(value, value_type):
            _raise_item_error(f"Value of key {key!r}", value, value_type)

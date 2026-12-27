"""
Runtime validators
=======
"""
# src/typingkit/core/_validators.py

import numbers
import reprlib
from abc import ABCMeta
from collections import OrderedDict, abc, defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Sized
from functools import lru_cache
from types import NoneType
from typing import (
    Any,
    Literal,
    NoReturn,
    Tuple,  # pyright: ignore[reportDeprecated]
    TypeVar,
    cast,
    get_args,
    get_origin,
)

from typing_extensions import NoDefault

from typingkit._compat import is_union_origin
from typingkit.core.generics import is_unpacked, typevar_bound, unwrap_annotation
from typingkit.core.sizes import get_size_bounds, is_size_range

__all__ = [
    "ItemError",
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


_NUMERIC_TOWER: dict[Any, Any] = {
    complex: numbers.Complex,
    float: numbers.Real,
    int: numbers.Integral,
}


def _default_or_bound(typevar: TypeVar) -> Any:
    """What a TypeVar that isn't given a type stands for."""
    default = getattr(typevar, "__default__", NoDefault)
    return typevar_bound(typevar) if default is NoDefault else default


_type_of: Callable[[Any], type] = cast(Any, type)


def _is_assignable(value: Any, expected_type: Any) -> bool:
    if type(expected_type) is not type:  # Plain classes are the common case
        expected_type = unwrap_annotation(expected_type)
    if expected_type is Any:
        return True
    if expected_type is None:
        return value is None
    if isinstance(expected_type, TypeVar):
        return _is_assignable(value, _default_or_bound(expected_type))
    if type(expected_type) is type:  # Other annotations may not be hashable
        return isinstance(value, _NUMERIC_TOWER.get(expected_type, expected_type))
    origin = get_origin(expected_type)
    if is_union_origin(origin):
        return any(_is_assignable(value, arg) for arg in get_args(expected_type))
    if origin is Literal:
        # Compare types too, since True == 1
        return any(
            type(value) is type(arg) and value == arg for arg in get_args(expected_type)
        )
    if not _is_instance(value, origin if origin is not None else expected_type):
        return False
    if origin is None or expected_type is _BARE_TUPLE:
        return True
    return _are_items_assignable(value, origin, get_args(expected_type))


def _accepts_types(expected_type: Any, types: Iterable[type]) -> bool:
    """
    Whether every value of these types is assignable to ``expected_type``. False if that
    depends on the values too, such as for ``Literal`` or ``list[int]``.
    """
    if type(expected_type) is not type:
        expected_type = unwrap_annotation(expected_type)
        if expected_type is Any:
            return True
        if expected_type is None:
            expected_type = NoneType
        elif isinstance(expected_type, TypeVar):
            return _accepts_types(_default_or_bound(expected_type), types)
        elif is_union_origin(get_origin(expected_type)):
            args = get_args(expected_type)
            return all(any(_accepts_types(arg, (t,)) for arg in args) for t in types)
        elif type(expected_type) is not ABCMeta:
            return False  # Other metaclasses may define isinstance by the value
    abstract = _NUMERIC_TOWER.get(expected_type, expected_type)
    return all(issubclass(t, abstract) for t in types)


def _are_assignable(items: Collection[Any], expected_type: Any) -> bool:
    # Many items have few types, so try those first
    if _accepts_types(expected_type, set(map(_type_of, items))):
        return True
    expected_type = unwrap_annotation(expected_type)
    origin = get_origin(expected_type)
    if origin in _LOOKED_INTO and expected_type is not _BARE_TUPLE:
        args = get_args(expected_type)
        return all(
            isinstance(item, origin) and _are_items_assignable(item, origin, args)
            for item in items
        )
    return all(_is_assignable(item, expected_type) for item in items)


def _is_instance(value: Any, cls: Any) -> bool:
    try:
        return isinstance(value, cls)
    except TypeError:
        return False


_BARE_TUPLE: Any = Tuple  # Has the same origin and arguments as tuple[()]  # pyright: ignore[reportDeprecated]

# Generic types whose type argument is the type of their items
_COLLECTION_TYPES: frozenset[Any] = frozenset(
    {
        list,
        set,
        frozenset,
        deque,
        abc.Iterable,
        abc.Collection,
        abc.Container,
        abc.Reversible,
        abc.Sequence,
        abc.MutableSequence,
        abc.Set,
        abc.MutableSet,
    }
)
_MAPPING_TYPES: frozenset[Any] = frozenset(
    {dict, defaultdict, OrderedDict, abc.Mapping, abc.MutableMapping}
)
_LOOKED_INTO: frozenset[Any] = _COLLECTION_TYPES | _MAPPING_TYPES | {tuple}


def _are_items_assignable(value: Any, origin: Any, args: tuple[Any, ...]) -> bool:
    """
    Check what is inside ``value``, an instance of ``origin``, against ``origin[*args]``.

    Only looks into builtin containers. Others may be lazy, or used up by iterating.
    """
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return _are_assignable(value, args[0])
        if any(is_unpacked(arg) for arg in args):
            return True  # Of varying length, such as tuple[int, *tuple[str, ...]]
        return len(value) == len(args) and all(map(_is_assignable, value, args))
    if origin in _MAPPING_TYPES:
        if not isinstance(value, dict) or len(args) != 2:
            return True
        pairs: dict[Any, Any] = cast(Any, value)
        return _are_assignable(pairs.keys(), args[0]) and _are_assignable(
            pairs.values(), args[1]
        )
    if origin in _COLLECTION_TYPES and len(args) == 1:
        if isinstance(value, (list, tuple, set, frozenset, deque, dict)):
            return _are_assignable(cast(Collection[Any], value), args[0])
    return True


def _raise_item_error(what: str, item: Any, item_type: Any) -> NoReturn:
    expected = item_type.__name__ if isinstance(item_type, type) else item_type
    origin = get_origin(unwrap_annotation(item_type))
    # Show the item if its own type is right, so what is wrong is inside it
    inside = isinstance(origin, type) and _is_instance(item, origin)
    got = reprlib.repr(item) if inside else repr(type(item).__name__)
    raise ItemError(f"{what}: expected {str(expected)!r}, got {got}")


def validate_items(items: Collection[Any], item_type: Any, start: int = 0) -> None:
    if _are_assignable(items, item_type):
        return
    for index, item in enumerate(items, start):
        if not _is_assignable(item, item_type):
            _raise_item_error(f"Item at index {index}", item, item_type)


def validate_members(items: Collection[Any], item_type: Any) -> None:
    """Like ``validate_items``, for items without an order."""
    if _are_assignable(items, item_type):
        return
    for item in items:
        if not _is_assignable(item, item_type):
            _raise_item_error(f"Item {item!r}", item, item_type)


def validate_mapping(
    pairs: Collection[tuple[Any, Any]], key_type: Any, value_type: Any
) -> None:
    keys, values = zip(*pairs) if pairs else ((), ())
    if _are_assignable(keys, key_type) and _are_assignable(values, value_type):
        return
    for key, value in pairs:
        if not _is_assignable(key, key_type):
            _raise_item_error(f"Key {key!r}", key, key_type)
        if not _is_assignable(value, value_type):
            _raise_item_error(f"Value of key {key!r}", value, value_type)

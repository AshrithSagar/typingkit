"""
Matching
=======
Whether a value fits a type.
"""
# src/typingkit/core/_matching.py

import numbers
from abc import ABCMeta
from collections import OrderedDict, abc, defaultdict, deque
from collections.abc import Callable, Collection, Iterable
from types import NoneType
from typing import (
    Any,
    Literal,
    Tuple,  # pyright: ignore[reportDeprecated]
    TypeVar,
    cast,
    get_args,
    get_origin,
)

from typing_extensions import NoDefault

from typingkit._compat import is_union_origin
from typingkit.core.generics import is_unpacked, typevar_bound, unwrap_annotation

__all__ = [
    "Matcher",
    "DEFAULT_MATCHER",
    "is_instance",
]

_NUMERIC_TOWER: dict[Any, Any] = {
    complex: numbers.Complex,
    float: numbers.Real,
    int: numbers.Integral,
}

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

_type_of: Callable[[Any], type] = cast(Any, type)


def _default_or_bound(typevar: TypeVar) -> Any:
    """What a TypeVar that isn't given a type stands for."""
    default = getattr(typevar, "__default__", NoDefault)
    return typevar_bound(typevar) if default is NoDefault else default


def is_instance(value: Any, cls: Any) -> bool:
    try:
        return isinstance(value, cls)
    except TypeError:
        return False


class Matcher:
    """Checks whether values fit types."""

    __slots__: tuple[str, ...] = ()

    def fits(self, value: Any, expected: Any) -> bool:
        """Whether ``value`` fits the type ``expected``."""
        if type(expected) is not type:  # Plain classes are the common case
            expected = unwrap_annotation(expected)
        if expected is Any:
            return True
        if expected is None:
            return value is None
        if isinstance(expected, TypeVar):
            return self.fits(value, _default_or_bound(expected))
        if type(expected) is type:  # Other annotations may not be hashable
            return isinstance(value, _NUMERIC_TOWER.get(expected, expected))
        origin = get_origin(expected)
        if is_union_origin(origin):
            return any(self.fits(value, arg) for arg in get_args(expected))
        if origin is Literal:
            # Compare types too, since True == 1
            return any(
                type(value) is type(arg) and value == arg for arg in get_args(expected)
            )
        if not is_instance(value, origin if origin is not None else expected):
            return False
        if origin is None or expected is _BARE_TUPLE:
            return True
        return self._contents_fit(value, origin, get_args(expected))

    def all_fit(self, items: Collection[Any], expected: Any) -> bool:
        """Whether each of ``items`` fits the type ``expected``."""
        # Many items have few types, so try those first
        if self._types_fit(set(map(_type_of, items)), expected):
            return True
        expected = unwrap_annotation(expected)
        origin = get_origin(expected)
        if origin in _LOOKED_INTO and expected is not _BARE_TUPLE:
            args = get_args(expected)
            contents_fit = self._contents_fit  # Looked up once, as this is a hot path
            return all(
                isinstance(item, origin) and contents_fit(item, origin, args)
                for item in items
            )
        return all(self.fits(item, expected) for item in items)

    def _types_fit(self, types: Iterable[type], expected: Any) -> bool:
        """
        Whether every value of these types fits ``expected``. False if that depends on
        the values too, such as for ``Literal`` or ``list[int]``.
        """
        if type(expected) is not type:
            expected = unwrap_annotation(expected)
            if expected is Any:
                return True
            if expected is None:
                expected = NoneType
            elif isinstance(expected, TypeVar):
                return self._types_fit(types, _default_or_bound(expected))
            elif is_union_origin(get_origin(expected)):
                args = get_args(expected)
                return all(
                    any(self._types_fit((t,), arg) for arg in args) for t in types
                )
            elif type(expected) is not ABCMeta:
                return False  # Other metaclasses may define isinstance by the value
        abstract = _NUMERIC_TOWER.get(expected, expected)
        # Comparing first is faster than issubclass with an abstract class
        return all(t is expected or issubclass(t, abstract) for t in types)

    def _contents_fit(self, value: Any, origin: Any, args: tuple[Any, ...]) -> bool:
        """
        Check what is inside ``value``, an instance of ``origin``, against
        ``origin[*args]``.

        Only looks into builtin containers. Others may be lazy, or used up by iterating.
        """
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return self.all_fit(value, args[0])
            if any(is_unpacked(arg) for arg in args):
                return True  # Of varying length, such as tuple[int, *tuple[str, ...]]
            return len(value) == len(args) and all(map(self.fits, value, args))
        if origin in _MAPPING_TYPES:
            if not isinstance(value, dict) or len(args) != 2:
                return True
            pairs: dict[Any, Any] = cast(Any, value)
            return self.all_fit(pairs.keys(), args[0]) and self.all_fit(
                pairs.values(), args[1]
            )
        if origin in _COLLECTION_TYPES and len(args) == 1:
            if isinstance(value, (list, tuple, set, frozenset, deque, dict)):
                return self.all_fit(cast(Collection[Any], value), args[0])
        return True


DEFAULT_MATCHER: Matcher = Matcher()

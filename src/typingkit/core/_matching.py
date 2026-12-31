"""
Matching
=======
Whether a value fits a type.
"""
# src/typingkit/core/_matching.py

# pyright: reportPrivateUsage = false

import io
import numbers
import sys
from abc import ABCMeta
from collections import OrderedDict, abc, defaultdict, deque
from collections.abc import Callable, Collection, Iterable
from functools import lru_cache
from itertools import chain
from types import EllipsisType, get_original_bases
from typing import (
    IO,
    Annotated,
    Any,
    BinaryIO,
    ForwardRef,
    Literal,
    NamedTuple,
    Never,
    NoReturn,
    NotRequired,
    Required,
    TextIO,
    Tuple,  # pyright: ignore[reportDeprecated]
    cast,
    get_args,
    get_origin,
)

from typing_extensions import NoExtraItems, ReadOnly, is_typeddict

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._callables import what_is_wrong
from typingkit.core._protocols import is_protocol, what_is_missing
from typingkit.core._values import allows_none, follow, resolve, rules_of
from typingkit.core.generics import (
    _ALIAS_TYPES,
    _build_mapping,
    _substitute,
    is_unpacked,
    read_annotations,
    unwrap_annotation,
)

__all__ = [
    "Matcher",
    "DEFAULT_MATCHER",
    "has_rules",
    "is_instance",
    "check_is_type",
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
_CALLABLE: Any = abc.Callable
_LOOKED_INTO: frozenset[Any] = _COLLECTION_TYPES | _MAPPING_TYPES | {tuple}

_type_of: Callable[[Any], type] = cast(Any, type)


def is_instance(value: Any, cls: Any) -> bool:
    """Like ``isinstance``, but True for what that can't tell. For any protocol."""
    if is_protocol(cls):
        return what_is_missing(value, cls) is None
    try:
        return isinstance(value, cls)
    except TypeError:
        return True


def has_own_instances(cls: Any) -> bool:
    """Whether ``isinstance`` goes by the class. A metaclass may say it by the value."""
    return isinstance(cls, type) and _is_ordinary_metaclass(type(cls))


@lru_cache(maxsize=256)
def _is_ordinary_metaclass(metaclass: type[type]) -> bool:
    classes: Any = metaclass.__mro__  # Type checkers take this for a property
    return not any(
        "__instancecheck__" in vars(tp) or "__subclasscheck__" in vars(tp)
        for tp in classes
        if tp is not type
    )


def _as_class(value: Any) -> type | None:
    """The class that ``value`` is at runtime, such as ``list`` for ``list[int]``."""
    value = unwrap_annotation(value)
    origin = get_origin(value)
    if is_union_origin(origin):
        return None
    cls = value if origin is None else origin
    return cls if isinstance(cls, type) else None


# ── What isn't a type ─────────────────────────────────────────────────────────

# Values of these can't be meant as a type. Others are left alone, as they may be one
_NOT_TYPES = (int, float, complex, bytes, list, tuple, set, dict, EllipsisType)


def check_is_type(tp: Any) -> bool:
    """
    Raise ``TypeError`` if ``tp``, or a type that ``Matcher`` looks at inside of it, is a
    string or can't be a type.

    Returns whether all of it was looked at. An alias made by a ``type`` statement may
    have a name that isn't defined yet.
    """
    return _check_is_type(tp, set())


def _check_is_type(tp: Any, seen: set[Any]) -> bool:
    if isinstance(tp, (str, ForwardRef)):
        name = tp if isinstance(tp, str) else tp.__forward_arg__
        raise TypeError(
            f"The type {name!r} is in quotes, so what it stands for isn't known here."
            + " Write it without quotes. If it is only defined later, or refers to"
            + " itself, use an alias made by a type statement"
        )
    if isinstance(tp, _NOT_TYPES):
        raise TypeError(f"{tp!r} isn't a type")
    origin = get_origin(tp)
    if origin is Annotated:
        return _check_is_type(tp.__origin__, seen)
    if isinstance(tp, _ALIAS_TYPES) or isinstance(origin, _ALIAS_TYPES):
        alias: Any = tp if origin is None else origin
        if alias in seen:  # It refers to itself
            return True
        seen.add(alias)
        try:
            value = alias.__value__
        except NameError:
            return False
        return _check_is_type(value, seen)
    if origin in _LOOKED_INTO or origin is type or is_union_origin(origin):
        args = [arg for arg in get_args(tp) if arg is not Ellipsis]
        # A list, so that each of them is checked
        return all([_check_is_type(arg, seen) for arg in args])
    return True


# ── Files ─────────────────────────────────────────────────────────────────────

# The classes of files that aren't of these types. Files don't extend the types.
_OTHER_FILES: dict[Any, tuple[type, ...]] = {
    IO: (),
    TextIO: (io.RawIOBase, io.BufferedIOBase),
    BinaryIO: (io.TextIOBase,),
}


def _file_type(content: Any) -> Any:
    """What ``IO[content]`` is the same as."""
    content = resolve(content)
    return TextIO if content is str else BinaryIO if content is bytes else IO


def _is_file(value: Any, expected: Any) -> bool:
    """
    Whether ``value`` is a file of type ``IO``, ``TextIO`` or ``BinaryIO``. Other objects
    to read or write, such as those of ``tempfile``, don't say what they contain.
    """
    if isinstance(value, _OTHER_FILES[expected]):
        return False
    return (
        isinstance(value, io.IOBase)
        or hasattr(value, "read")
        or hasattr(value, "write")
    )


# ── TypedDict ─────────────────────────────────────────────────────────────────


class _Fields(NamedTuple):
    """What a ``TypedDict`` says about its keys."""

    hints: dict[str, Any]  # As they were written
    types: dict[str, Any]  # Those of the values
    required: frozenset[str]
    extra: Any  # The type of the values of other keys


_QUALIFIERS: frozenset[Any] = frozenset({Required, NotRequired, ReadOnly})


def _split_qualifiers(hint: Any) -> tuple[Any, set[Any]]:
    """The type of a value, and qualifiers around it, such as ``NotRequired``."""
    found = set[Any]()
    metadata: tuple[Any, ...] = ()  # Which may have rules in it
    while True:
        origin = get_origin(hint)
        if origin in _QUALIFIERS:
            found.add(origin)
            (hint,) = get_args(hint)
        elif origin is Annotated:
            metadata = (*hint.__metadata__, *metadata)
            hint = hint.__origin__
        else:
            if metadata:
                hint = subscript_origin(Annotated, (hint, *metadata))
            return hint, found


@lru_cache(maxsize=1024)
def _read_fields(tp: Any) -> _Fields:
    """Read a ``TypedDict``, or one with type arguments."""
    cls = get_origin(tp) or tp
    args = get_args(tp)
    mapping = _build_mapping(cls.__parameters__, args)[0] if args else {}
    hints = read_annotations(cls, include_extras=True)
    types: dict[str, Any] = {}
    required = set(cls.__required_keys__)
    for key, hint in hints.items():
        value_type, qualifiers = _split_qualifiers(hint)
        types[key] = _substitute(value_type, mapping)
        # Python misses qualifiers in annotations that are strings
        if Required in qualifiers:
            required.add(key)
        elif NotRequired in qualifiers:
            required.discard(key)

    extra: Any = getattr(cls, "__extra_items__", NoExtraItems)
    is_closed = getattr(cls, "__closed__", None)
    inherits_extra = extra is NoExtraItems and is_closed is None
    if extra is NoExtraItems:
        # Other keys may be from a class that extends it, unless it is closed
        extra = Never if is_closed else Any
    else:
        extra = _substitute(_split_qualifiers(extra)[0], mapping)

    for base in get_original_bases(cls):
        if not is_typeddict(get_origin(base) or base):
            continue
        # The hints of the class include these, but not the type arguments of the base
        inherited = _read_fields.__wrapped__(_substitute(base, mapping))
        for key, value_type in inherited.types.items():
            if hints[key] == inherited.hints[key]:
                types[key] = value_type
        if inherits_extra and extra is Any:
            extra = inherited.extra
    return _Fields(hints, types, frozenset(required), extra)


def _fields(tp: Any) -> _Fields | None:
    """What a ``TypedDict`` says about its keys. None if that can't be read."""
    try:
        try:
            return _read_fields(tp)
        except TypeError:  # Not hashable, or it raises again
            return _read_fields.__wrapped__(tp)
    except Exception:  # Any, from annotations such as names only for type checkers
        return None


# ── Rules ─────────────────────────────────────────────────────────────────────


def has_rules(tp: Any) -> bool:
    """Whether ``Matcher`` would compare something in ``tp`` to rules about its value."""
    if "annotated_types" not in sys.modules:
        return False
    try:
        return _has_rules(tp)
    except TypeError:  # Not hashable
        return _finds_rules(tp, [])


@lru_cache(maxsize=1024)
def _has_rules(tp: Any) -> bool:
    return _finds_rules(tp, [])


def _finds_rules(tp: Any, seen: list[Any]) -> bool:
    if type(tp) is type or any(tp is other for other in seen):
        return False
    seen.append(tp)  # Aliases may contain themselves
    try:
        tp = resolve(tp)
    except NameError:  # Of an alias, which the checker has to say more about
        return False
    origin = get_origin(tp)
    if origin is Annotated:
        return True
    if is_typeddict(tp if origin is None else origin):
        fields = _fields(tp)
        types = () if fields is None else (*fields.types.values(), fields.extra)
    elif origin in _LOOKED_INTO or is_union_origin(origin):
        types = get_args(tp)
    else:
        return False
    return any(_finds_rules(arg, seen) for arg in types)


def depends_on_value(tp: Any) -> bool:
    """
    Whether the type of a value never says that it fits ``tp``, or some type in that if it
    is a union: a ``Literal``, a protocol, or a ``Callable[...]``.
    """
    tp = resolve(tp)
    origin = get_origin(tp)
    if is_union_origin(origin):
        return any(map(depends_on_value, get_args(tp)))
    return origin is Literal or origin is _CALLABLE or is_protocol(origin or tp)


# ── Matcher ───────────────────────────────────────────────────────────────────


# Whose items all have the same type, and can be gone over more than once
_OF_ONE_TYPE: frozenset[Any] = frozenset({list, set, frozenset, deque})


class Matcher:
    """
    Checks whether values fit types. What can't be told at runtime fits.

    ``int_as_float`` accepts integers for ``float`` and ``complex``, and ``bool_as_int``
    accepts a ``bool`` for ``int``, ``float`` and ``complex``, as type checkers do.
    """

    __slots__: tuple[str, ...] = ("_refused",)

    def __init__(self, int_as_float: bool = True, bool_as_int: bool = True) -> None:
        # For each class, one whose instances it refuses
        self._refused: dict[Any, type] = {}
        if not bool_as_int:
            self._refused.update({int: bool, float: bool, complex: bool})
        if not int_as_float:  # Includes bool
            self._refused.update({float: numbers.Integral, complex: numbers.Integral})

    def fits(self, value: Any, expected: Any) -> bool:
        """Whether ``value`` fits the type ``expected``."""
        if type(value) is expected:
            return True  # The most common case, also for the rules
        if type(expected) is not type:  # Plain classes are the common case
            expected = resolve(expected)
        if type(expected) is type:  # Other annotations may not be hashable
            if isinstance(value, _NUMERIC_TOWER.get(expected, expected)):
                refused = self._refused.get(expected)
                return refused is None or not isinstance(value, refused)
            if expected in _OTHER_FILES:
                return _is_file(value, expected)
            return expected is type and _as_class(value) is not None
        if expected is Any:
            return True
        if expected is Never or expected is NoReturn:
            return False
        origin = get_origin(expected)
        if is_union_origin(origin):
            return any(self.fits(value, arg) for arg in get_args(expected))
        if origin is Literal:
            # Compare types too, since True == 1
            return any(
                type(value) is type(arg) and value == arg for arg in get_args(expected)
            )
        if origin is Annotated:  # With rules, as others are resolved
            inside = cast(Any, expected).__origin__
            return self.fits(value, inside) and follow(value, expected)
        if origin is type:
            cls = _as_class(value)
            args = get_args(expected)
            return cls is not None and (not args or self._class_fits(cls, args[0]))
        if origin is IO:
            return _is_file(value, _file_type(*get_args(expected)))
        if is_typeddict(expected if origin is None else origin):
            return self._typed_dict_fits(value, expected)
        if not is_instance(value, origin if origin is not None else expected):
            return False
        if origin is None or expected is _BARE_TUPLE:
            return True
        if origin is _CALLABLE:
            return what_is_wrong(value, expected) is None
        return self._contents_fit(value, origin, get_args(expected))

    def all_fit(self, items: Collection[Any], expected: Any) -> bool:
        """Whether each of ``items`` fits the type ``expected``."""
        # Many items have few types, so try those first
        types = set(map(_type_of, items))
        if self._types_fit(types, expected):
            return True
        expected = resolve(expected)
        origin = get_origin(expected)
        if origin is Annotated:
            return self._all_follow(items, expected)
        if origin in _OF_ONE_TYPE and types == {origin}:
            # All that is in those too, such as for list[int]
            inside = set(map(_type_of, chain.from_iterable(items)))
            if self._types_fit(inside, get_args(expected)[0]):
                return True
        if origin in _LOOKED_INTO and expected is not _BARE_TUPLE:
            args = get_args(expected)
            contents_fit = self._contents_fit  # Looked up once, as this is a hot path
            return all(
                isinstance(item, origin) and contents_fit(item, origin, args)
                for item in items
            )
        return all(self.fits(item, expected) for item in items)

    def _all_follow(self, items: Collection[Any], expected: Any) -> bool:
        """``all_fit`` for an ``Annotated[...]`` with rules."""
        inside: Any = expected.__origin__
        if not self.all_fit(items, inside):
            return False
        skips_none = allows_none(inside)
        checks = [rule.follows for rule in rules_of(expected)]
        return all(
            all(check(item) for check in checks)
            for item in items
            if not (item is None and skips_none)
        )

    def fits_by_type(self, value_type: type, expected: Any) -> bool:
        """
        Whether every value of ``value_type`` itself fits ``expected``. If not, that may
        depend on the value.
        """
        return self._types_fit((value_type,), expected)

    def _types_fit(self, types: Iterable[type], expected: Any) -> bool:
        """
        Whether every value of these types fits ``expected``. False if that depends on
        the values too, such as for ``Literal`` or ``list[int]``.
        """
        if type(expected) is not type:
            expected = resolve(expected)
            if expected is Any:
                return True
            if is_union_origin(get_origin(expected)):
                args = get_args(expected)
                return all(
                    any(self._types_fit((t,), arg) for arg in args) for t in types
                )
            if type(expected) is not ABCMeta and not has_own_instances(expected):
                return False
        refused = self._refused.get(expected)
        if refused is not None and any(issubclass(t, refused) for t in types):
            return False
        abstract = _NUMERIC_TOWER.get(expected, expected)
        # Comparing first is faster than issubclass with an abstract class
        return all(t is expected or issubclass(t, abstract) for t in types)

    def _class_fits(self, cls: type, expected: Any) -> bool:
        """Whether ``cls`` fits ``type[expected]``, so its instances fit ``expected``."""
        expected = resolve(expected)
        if expected is Any:
            return True
        origin = get_origin(expected)
        if (
            origin is Annotated
        ):  # The rules are for a value, so say nothing about a class
            return self._class_fits(cls, expected.__origin__)
        if is_union_origin(origin):
            return any(self._class_fits(cls, arg) for arg in get_args(expected))
        base = expected if origin is None else origin
        try:
            if not issubclass(cls, _NUMERIC_TOWER.get(base, base)):
                return False
            refused = self._refused.get(base)
        except TypeError:  # Such as a Protocol that isn't for use at runtime
            return True
        return refused is None or not issubclass(cls, refused)

    def _typed_dict_fits(self, value: Any, expected: Any) -> bool:
        if not isinstance(value, dict):
            return False
        fields = _fields(expected)
        if fields is None:
            return True
        items: dict[Any, Any] = cast(Any, value)
        return all(key in items for key in fields.required) and all(
            self.fits(item, fields.types.get(key, fields.extra))
            for key, item in items.items()
        )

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


# Has no rules, for the items of containers
DEFAULT_MATCHER: Matcher = Matcher()

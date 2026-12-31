"""
Backends
=======
Makes each checker, following the rules it is given.
"""
# src/typingkit/checkers/_backends.py

from collections import deque
from collections.abc import Callable, Iterable
from functools import cache
from importlib import import_module
from typing import Annotated, Any, NamedTuple, TypeGuard, cast, get_args, get_origin

from typingkit.checkers._rules import Checker, ConfigError, Rules

__all__ = [
    "Backend",
    "check_checker",
    "make_backend",
    "takes_rules",
    "unknown",
]


class Backend(NamedTuple):
    """A checker, and the errors with which it says that a value doesn't fit."""

    check: Checker
    refusals: tuple[type[Exception], ...]


# The containers whose items are looked at one by one, if all are of one type
_ITERABLES = (list, set, frozenset, deque)

_type_of: Callable[[Any], type] = cast(Any, type)


_MOST_TYPES = 16  # Few are common, and each is kept alive


def _add_types(
    known: set[type],
    values: Iterable[Any],
    expected: Any,
    fits_by_type: Callable[[type, Any], bool],
) -> None:
    found: set[Any] = set(map(_type_of, values))
    for tp in found:
        if len(known) < _MOST_TYPES and fits_by_type(tp, expected):
            known.add(tp)


class _KnownItems:
    """The types that were accepted for the items of a container."""

    __slots__: tuple[str, ...] = ("types", "expected", "ruled")

    def __init__(self, expected: Any) -> None:
        from typingkit.core._values import split_rules

        self.types: set[type] = set()
        self.ruled: Any = split_rules(expected)
        self.expected: Any = expected if self.ruled is None else self.ruled.plain

    def has_all(self, items: Iterable[Any]) -> bool:
        """Whether ``items``, which can be gone over again, are right for sure."""
        return self.types.issuperset(map(type, items)) and (
            self.ruled is None or all(map(self.ruled.is_followed, items))
        )

    def add(
        self, items: Iterable[Any], fits_by_type: Callable[[type, Any], bool]
    ) -> None:
        _add_types(self.types, items, self.expected, fits_by_type)


class Known:
    """
    What a checker has accepted for one annotation: the types of values, if it accepts all
    others of such a type too, and those of the items of a container.

    Looking types up is much faster than checking, and still goes over every item.
    """

    __slots__: tuple[str, ...] = (
        "expected",
        "types",
        "origin",
        "items",
        "values",
        "ruled",
    )

    def __init__(self, expected: Any) -> None:
        from typingkit.core._values import split_rules

        self.types: set[type] = set()
        # The rules about the value itself, which its type says nothing about
        self.ruled: Any = split_rules(expected)
        if self.ruled is not None:
            expected = self.ruled.plain
        self.expected: Any = expected
        origin, args = get_origin(expected), get_args(expected)
        # The class of the container, and what is known of its items, or keys and values
        self.origin: Any = None
        self.items: _KnownItems = _KnownItems(None)
        self.values: _KnownItems = _KnownItems(None)
        if (origin in _ITERABLES and len(args) == 1) or (
            origin is tuple and len(args) == 2 and args[1] is Ellipsis
        ):
            self.origin, self.items = origin, _KnownItems(args[0])
        elif origin is dict and len(args) == 2:
            self.origin = origin
            self.items, self.values = _KnownItems(args[0]), _KnownItems(args[1])

    def __contains__(self, value: Any) -> bool:
        """Whether ``value`` fits for sure. If not, it has to be checked."""
        if self.ruled is not None:
            return self._is_known(value) and self.ruled.is_followed(value)
        return self._is_known(value)

    def _is_known(self, value: Any) -> bool:
        if type(value) in self.types:
            return True
        if type(value) is not self.origin:
            return False
        container: Any = value
        if self.origin is dict and not self.values.has_all(container.values()):
            return False
        return self.items.has_all(container)

    def add(self, check: Checker, value: Any, expected: Any) -> None:
        """Remember what can be of ``value``, which ``check`` has accepted."""
        fits_by_type = getattr(check, "fits_by_type", None)  # Only the builtin one says
        if fits_by_type is None:
            return
        if self.ruled is not None:
            expected = self.ruled.plain
        if self.origin is None:
            _add_types(self.types, (value,), expected, fits_by_type)
        elif type(value) is self.origin:
            # A copy, as another thread may change it
            container: Any = value.copy() if self.origin is dict else value
            self.items.add(container, fits_by_type)
            if self.origin is dict:
                self.values.add(container.values(), fits_by_type)


class _Refusal(TypeError):
    """Raised when the builtin checker refuses a value."""


def _builtin(rules: Rules) -> Backend:
    # Imported here, so that checkers don't need core
    from typingkit.core._matching import Matcher
    from typingkit.core._validators import describe_mismatch

    # Looks at all items, which follows either value of `items`
    matcher = Matcher(
        int_as_float=rules.int_as_float is not False,
        bool_as_int=rules.bool_as_int is not False,
    )

    def check(value: Any, expected: Any) -> None:
        if not matcher.fits(value, expected):
            raise _Refusal(describe_mismatch(value, expected))

    cast(Any, check).fits_by_type = matcher.fits_by_type
    cast(Any, check).fits = matcher.fits
    return Backend(check, (_Refusal,))


def _with_rules(backend: Backend) -> Backend:
    """
    ``backend``, which also checks the rules of ``annotated-types``, that it ignores.
    These are for each item, so it looks at all of them if there are any.
    """
    from typingkit.core._matching import DEFAULT_MATCHER, has_rules
    from typingkit.core._validators import describe_mismatch

    def check(value: Any, expected: Any) -> None:
        backend.check(value, expected)
        if has_rules(expected) and not DEFAULT_MATCHER.fits(value, expected):
            raise _Refusal(describe_mismatch(value, expected))

    return Backend(check, (*backend.refusals, _Refusal))


def _is_not_bool(value: object) -> bool:
    return not isinstance(value, bool)


def _beartype(rules: Rules) -> Backend:
    if rules.items == "all":
        raise ConfigError('beartype can\'t follow items = "all", as it skips some')
    try:
        from beartype import BeartypeConf, FrozenDict
        from beartype.door import die_if_unbearable
        from beartype.roar import BeartypeCallHintViolation
        from beartype.vale import Is
    except ModuleNotFoundError as error:
        error.add_note('Install beartype with: pip install "typingkit[beartype]"')
        raise

    overrides: dict[Any, Any] = {}
    if rules.bool_as_int is False:
        overrides[int] = Annotated[int, Is[_is_not_bool]]
    conf = BeartypeConf(
        is_pep484_tower=rules.int_as_float is True,
        hint_overrides=FrozenDict(overrides),
    )

    def check(value: Any, expected: Any) -> None:
        # Else its errors start with "Die_if_unbearable()"
        die_if_unbearable(value, expected, conf=conf, exception_prefix="")

    return _with_rules(Backend(check, (BeartypeCallHintViolation,)))


def _typeguard(rules: Rules) -> Backend:
    for name, setting in (
        ("int-as-float", rules.int_as_float),
        ("bool-as-int", rules.bool_as_int),
    ):
        if setting is False:
            raise ConfigError(f"typeguard can't follow {name} = false")
    try:
        from typeguard import CollectionCheckStrategy, TypeCheckError, check_type
    except ModuleNotFoundError as error:
        error.add_note('Install typeguard with: pip install "typingkit[typeguard]"')
        raise

    strategy = (
        CollectionCheckStrategy.ALL_ITEMS
        if rules.items == "all"
        else CollectionCheckStrategy.FIRST_ITEM  # Its usual one
    )

    def check(value: Any, expected: Any) -> None:
        check_type(value, expected, collection_check_strategy=strategy)

    return _with_rules(Backend(check, (TypeCheckError,)))


_FACTORIES = {"builtin": _builtin, "beartype": _beartype, "typeguard": _typeguard}
_NAMES = (*_FACTORIES, "none")


# Cached, as making a BeartypeConf isn't free
@cache
def _named_backend(name: str, rules: Rules) -> Backend:
    return _FACTORIES[name](rules)


def _import_function(path: str) -> Any:
    """The object that ``"package.module:function"`` names."""
    module, _, attributes = path.partition(":")
    try:
        found: Any = import_module(module)
        for attribute in attributes.split("."):
            found = getattr(found, attribute)
    except (ImportError, AttributeError) as error:
        raise ConfigError(f"Can't import the checker {path!r}: {error}") from error
    return found


def unknown(kind: str, name: str, names: Iterable[str], other: str = "") -> ConfigError:
    """The error for a name that isn't one of ``names``, nor what ``other`` says."""
    from difflib import get_close_matches  # Only here, as it takes time

    close = get_close_matches(name, names, n=1)
    hint = (
        f"Did you mean {close[0]!r}?"
        if close
        else f"Use one of {', '.join(map(repr, names))}{other}."
    )
    return ConfigError(f"Unknown {kind} {name!r}. {hint}")


def check_checker(checker: Any) -> None:
    """Refuse what can't be a checker, as far as can be told without importing it."""
    if isinstance(checker, str):
        module, colon, attributes = checker.partition(":")
        if colon:
            names = (*module.split("."), *attributes.split("."))
            if not all(name.isidentifier() for name in names):
                raise ConfigError(
                    f"Expected 'package.module:function', got {checker!r}"
                )
        elif checker not in _NAMES:
            raise unknown("checker", checker, _NAMES, ", or 'package.module:function'")
    elif checker is not None and not callable(checker):
        raise ConfigError(f"The checker {checker!r} isn't callable")


def takes_rules(checker: Checker | str | None) -> TypeGuard[str]:
    """Whether ``checker`` names one of typingkit's, rather than a function or none."""
    return isinstance(checker, str) and checker != "none" and ":" not in checker


def make_backend(checker: Checker | str | None, rules: Rules) -> Backend | None:
    """
    The checker that ``checker`` is or names, following ``rules``. None for no checker.
    """
    check_checker(checker)
    if takes_rules(checker):
        return _named_backend(checker, rules)

    # A function, or nothing: neither takes rules
    if rules != Rules():
        raise ConfigError(f"Only checkers of typingkit's take rules, not {checker!r}")
    if checker is None or checker == "none":
        return None
    function: Any = _import_function(checker) if isinstance(checker, str) else checker
    if not callable(function):
        raise ConfigError(f"The checker {checker!r} isn't callable")
    return Backend(function, (Exception,))

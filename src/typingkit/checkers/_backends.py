"""
Backends
=======
Makes each checker, following the rules it is given.
"""
# src/typingkit/checkers/_backends.py

from collections.abc import Iterable
from functools import cache
from importlib import import_module
from typing import Annotated, Any, NamedTuple, TypeGuard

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

    return Backend(check, (_Refusal,))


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

    return Backend(check, (BeartypeCallHintViolation,))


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

    return Backend(check, (TypeCheckError,))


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

"""
Rules about values
=======
What ``Annotated[float, Gt(0)]`` says about a value, besides its type. The rules are those
of ``annotated-types``, which only says what they mean.

Nothing here imports that package. Whoever has a rule has imported it already.
"""
# src/typingkit/core/_values.py

# pyright: reportPrivateUsage = false

import operator
import reprlib
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from types import NoneType, UnionType
from typing import (
    Annotated,
    Any,
    LiteralString,
    NamedTuple,
    TypeVar,
    get_args,
    get_origin,
)

from typing_extensions import NoDefault

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._array_values import ArrayRule, Comparison, is_traced, shape_of
from typingkit.core.generics import typevar_bound, unwrap_annotation

__all__ = [
    "Rule",
    "Ruled",
    "follow",
    "read_comparisons",
    "resolve",
    "split_rules",
]


class Rule(NamedTuple):
    """One thing that a value has to be."""

    follows: Callable[[Any], bool]
    """Whether a value is. Raises only what a ``Predicate`` raises, or for arrays."""
    text: str
    """What it says, for an error message."""
    symbol: str | None = None
    """How Python writes it, if it compares the value to ``bound``."""
    bound: Any = None
    comparison: Comparison | None = None
    """The same for each number in an array, if there is such a thing."""
    explain: Callable[[Any], str | None] = reprlib.repr
    """What of a value is wrong."""


type _Compare = Callable[[Any, Any], Any]


def _comparison(
    compare: _Compare, symbol: str, bound: Any, of_length: bool = False
) -> Rule:
    text = f"{symbol} {bound!r}"

    def follows(value: Any) -> bool:
        try:
            result = compare(len(value) if of_length else value, bound)
        except TypeError:  # Can't be compared, so isn't what it has to be
            return False
        return result is True or _is_true(result, text)

    if of_length:
        return Rule(follows, f"a length {text}")

    def compare_each(array: Any) -> Any:
        return compare(array, bound)

    comparison = Comparison(compare_each, text)
    return Rule(follows, f"a value {text}", symbol, bound, comparison)


def _multiple_of(factor: Any) -> Rule:
    text = f"a multiple of {factor!r}"

    def follows(value: Any) -> bool:
        try:
            result = value % factor == 0
        except TypeError:
            return False
        return _is_true(result, text)

    def compare_each(array: Any) -> Any:
        return array % factor == 0

    comparison = Comparison(compare_each, f"to be {text}")
    return Rule(follows, text, comparison=comparison)


def _is_true(result: Any, text: str) -> bool:
    """What a comparison says, unless it is one for each number in an array."""
    if result is True or result is False:
        return result
    if shape_of(result):
        raise TypeError(
            f"The rule '{text}' is for a single value, and not for an array."
            + " To compare every number in it, put All(...) of typingkit.values around it"
        )
    return is_traced(result) or bool(result)


def _predicate(rule: Any) -> Rule:
    function = rule.func

    def follows(value: Any) -> bool:
        try:
            return bool(function(value))
        except Exception as error:
            error.add_note(f"In {rule!r}, for {reprlib.repr(value)}")
            raise

    if isinstance(function, ArrayRule):
        return Rule(follows, function.text, explain=function.explain)
    return Rule(follows, f"a value for {rule!r}")


# By their names in annotated-types
_READERS: dict[str, Callable[[Any], Rule]] = {
    "Gt": lambda rule: _comparison(operator.gt, ">", rule.gt),
    "Ge": lambda rule: _comparison(operator.ge, ">=", rule.ge),
    "Lt": lambda rule: _comparison(operator.lt, "<", rule.lt),
    "Le": lambda rule: _comparison(operator.le, "<=", rule.le),
    "MinLen": lambda rule: _comparison(operator.ge, ">=", rule.min_length, True),
    "MaxLen": lambda rule: _comparison(operator.le, "<=", rule.max_length, True),
    "MultipleOf": lambda rule: _multiple_of(rule.multiple_of),
    "Predicate": _predicate,
}


def read_comparisons(metadata: tuple[Any, ...]) -> tuple[Comparison, ...]:
    """What ``metadata`` compares each number to. Raises ``TypeError`` for other rules."""
    found: list[Comparison] = []
    for item in metadata:
        rules = list(_each_rule([item], sys.modules.get("annotated_types")))
        comparisons = [rule.comparison for rule in rules if rule.comparison is not None]
        if not rules or len(comparisons) != len(rules):
            raise TypeError(f"Can't compare each number in an array to {item!r}")
        found += comparisons
    if not found:
        raise TypeError("Needs a rule, such as Gt(0)")
    return tuple(found)


def rules_of(tp: Any) -> tuple[Rule, ...]:
    """The rules in ``Annotated[...]``. Anything else in that is ignored."""
    module = sys.modules.get("annotated_types")
    if module is None:
        return ()
    metadata: tuple[Any, ...] = tp.__metadata__
    try:
        return _read_rules(metadata, module)
    except TypeError:  # Not hashable
        return _read_rules.__wrapped__(metadata, module)


@lru_cache(maxsize=1024)
def _read_rules(metadata: tuple[Any, ...], module: Any) -> tuple[Rule, ...]:
    return tuple(_each_rule(metadata, module))


def _each_rule(metadata: Iterable[Any], module: Any) -> Iterable[Rule]:
    for item in metadata:
        if getattr(item, "__is_annotated_types_grouped_metadata__", False) is True:
            yield from _each_rule(item, module)  # Such as Interval and Len
            continue
        for name, read in _READERS.items():
            if isinstance(item, getattr(module, name, ())):
                yield read(item)
                break


def is_ruled(tp: Any) -> bool:
    """Whether ``tp``, an ``Annotated[...]``, has rules in it."""
    return bool(rules_of(tp))


def _default_or_bound(typevar: TypeVar) -> Any:
    """What a TypeVar that isn't given a type stands for."""
    default = getattr(typevar, "__default__", NoDefault)
    return typevar_bound(typevar) if default is NoDefault else default


def resolve(tp: Any) -> Any:
    """
    What ``tp`` stands for, with a class for what is the same as one at runtime. If there
    are rules on the way, that is the first ``Annotated[...]`` with some.
    """
    while True:
        tp = unwrap_annotation(tp, is_ruled)
        if isinstance(tp, TypeVar):
            tp = _default_or_bound(tp)
        elif tp is None:
            return NoneType
        elif tp is LiteralString:  # Only type checkers know if a str is a literal
            return str
        else:
            return tp


def allows_none(tp: Any) -> bool:
    """Whether ``tp`` is a union with None, which rules around it aren't about."""
    tp = resolve(tp)
    if get_origin(tp) is Annotated:
        return allows_none(tp.__origin__)
    return is_union_origin(get_origin(tp)) and any(
        arg is NoneType or allows_none(arg) for arg in get_args(tp)
    )


def follow(value: Any, tp: Any) -> bool:
    """Whether ``value`` follows the rules in ``tp``, an ``Annotated[...]``."""
    if value is None and allows_none(tp.__origin__):
        return True
    return all(rule.follows(value) for rule in rules_of(tp))


class Ruled(NamedTuple):
    """A type with rules about the value itself, rather than about what is in it."""

    plain: Any
    """The type without them."""
    rules: tuple[Rule, ...]
    has_none: bool
    """Whether it can be None, which they aren't about."""

    def type_without_none(self) -> Any:
        members = [arg for arg in get_args(self.plain) if arg is not NoneType]
        return members[0] if self.has_none and len(members) == 1 else self.plain

    def first_broken(self, value: Any) -> Rule | None:
        if value is None and self.has_none:
            return None
        for rule in self.rules:
            if not rule.follows(value):
                return rule
        return None

    def is_followed(self, value: Any) -> bool:
        """The same without raising. If it might, this says no."""
        try:
            return self.first_broken(value) is None
        except Exception:
            return False


def split_rules(tp: Any) -> Ruled | None:
    """
    Take the rules off ``tp``, also in ``Annotated[...] | None``. None if there aren't any,
    or only in the types inside of it.
    """
    rules: list[Rule] = []
    has_none = False
    seen: list[Any] = []
    while not any(tp is other for other in seen):  # An alias may be itself, or None
        seen.append(tp)
        tp = resolve(tp)
        origin = get_origin(tp)
        if origin is Annotated:
            rules += rules_of(tp)
            tp = tp.__origin__
            continue
        if not is_union_origin(origin):
            break
        members = [arg for arg in get_args(tp) if arg is not NoneType]
        if len(members) == len(get_args(tp)):
            break
        has_none = True
        if len(members) != 1:
            break
        (tp,) = members
    if not rules:
        return None
    if has_none and not is_union_origin(get_origin(tp)):
        tp = subscript_origin(UnionType, (tp, None))
    return Ruled(tp, tuple(rules), has_none)

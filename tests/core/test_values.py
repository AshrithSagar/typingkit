"""
Value tests
=======
The rules of ``annotated-types`` about values, wherever a type can be.
"""
# tests/core/test_values.py

# pyright: reportPrivateUsage = false
# mypy: disable-error-code="misc, valid-type, arg-type"

import math
import re
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass
from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any, Literal, NewType, Optional, Required, TypedDict  # pyright: ignore[reportDeprecated]

import annotated_types as at
import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit import values
from typingkit.checkers import Rules
from typingkit.core import (
    AnnotationError,
    ItemError,
    PyTree,
    RuntimeOptions,
    SizedDict,
    SizedList,
    TypedDataclass,
    check_type,
    enforce_types,
    fits_type,
)
from typingkit.core._matching import has_rules
from typingkit.numpy import DimensionError, TypedNDArray

N = TypeVar("N", bound=int, default=int)
CALLS = 40  # Code is written after 16
NAN = float("nan")

Small = Annotated[int, at.Interval(gt=0, le=10)]
type Aliased = Annotated[int, at.Gt(0)]
type Twice = Annotated[Aliased, at.Lt(10)]
type Of[T] = Annotated[T, at.Gt(0)]
UserId = NewType("UserId", Small)  # type: ignore[valid-newtype]  # pyright: ignore[reportGeneralTypeIssues]


@dataclass(frozen=True)
class Field(at.GroupedMetadata):
    """A group of rules from elsewhere, with something else in it."""

    def __iter__(self) -> Any:
        yield "a description"
        yield at.Gt(0)
        yield at.Interval(le=5)


# Each type, with values that it accepts, and others that it refuses
CASES: list[tuple[Any, list[Any], list[Any]]] = [
    (
        Annotated[float, at.Gt(0)],
        [0.1, 1, np.float64(1), math.inf],
        [0, -1.0, NAN, "a"],
    ),
    (Annotated[float, at.Ge(0)], [0, 0.0, -0.0], [-0.1, NAN]),
    (Annotated[float, at.Lt(1)], [0.9, -5], [1, 1.0, NAN]),
    (Annotated[float, at.Le(1)], [1, 1.0], [1.1, None]),
    (Annotated[Decimal, at.Gt(0)], [Decimal(1)], [Decimal(0), 1.0]),
    (Annotated[Fraction, at.Lt(Fraction(1, 2))], [Fraction(1, 3)], [Fraction(1)]),
    (Annotated[date, at.Ge(date(2020, 1, 1))], [date(2021, 1, 1)], [date(2019, 1, 1)]),
    (Annotated[str, at.Gt("b")], ["c"], ["a", 1]),
    (Annotated[Any, at.Gt(0)], [1, 0.5], [0, "a", None]),
    (Small, [1, 10], [0, 11, 1.5]),
    (Annotated[int, at.MultipleOf(3)], [0, 3, -6], [1, 4]),
    (Annotated[str, at.MinLen(2)], ["ab"], ["", "a", ["a", "b"]]),
    (Annotated[str, at.MaxLen(2)], ["", "ab"], ["abc"]),
    (Annotated[list[int], at.Len(1, 2)], [[1], [1, 2]], [[], [1, 2, 3], ["a"]]),
    (Annotated[Any, at.MinLen(1)], ["a", {1: 2}], [1, None]),
    (at.IsFinite[float], [1.0, 2], [math.inf, NAN]),
    (at.IsNotNan[float], [math.inf], [NAN]),
    (at.LowerCase[str], ["ab"], ["Ab", 1]),
    (Annotated[int, at.Gt(0), "text", at.Lt(5)], [1, 4], [0, 5]),
    (Annotated[Annotated[int, at.Gt(0)], at.Lt(5)], [1, 4], [0, 5]),
    (Annotated[int, Field()], [1, 5], [0, 6]),
    (Annotated[int, "text", ["not hashable"], at.Gt(0)], [1], [0]),
    (Annotated[int, at.Unit("m"), at.doc("text")], [0, -1], ["a"]),
    # None isn't what the rules are about, if it is allowed
    (Annotated[int, at.Gt(0)] | None, [1, None], [0, "a"]),
    (Annotated[int | None, at.Gt(0)], [1, None], [0, "a"]),
    (Annotated[int | str | None, at.MinLen(1)], ["a", None], ["", 1]),
    (Optional[at.LowerCase[str]], [None, "a"], ["A"]),  # pyright: ignore[reportDeprecated]
    # By other names
    (Aliased, [1], [0]),
    (Aliased | None, [1, None], [0]),
    (Twice, [1, 9], [0, 10]),
    (Of[int], [1], [0, 1.5]),
    (UserId, [1], [0, 11]),
    # In a union, and inside of others
    (Annotated[int, at.Gt(0)] | str, [1, "a"], [0, 1.5]),
    (Annotated[int, at.Gt(5)] | Annotated[int, at.Lt(0)], [6, -1], [0, 5]),
    (list[Small], [[], [1, 2]], [[0], [1, 2, 11], ["a"]]),
    (set[Small], [{1}], [{0}]),
    (tuple[Small, ...], [(), (1, 2)], [(1, 0)]),
    (tuple[Small, str], [(1, "a")], [(0, "a")]),
    (dict[at.LowerCase[str], Small], [{}, {"a": 1}], [{"A": 1}, {"a": 0}]),
    (list[Small | None], [[1, None]], [[0, None]]),
    (list[list[Small]], [[[1]]], [[[0]]]),
    (list[Annotated[int | None, at.Gt(0)]], [[1, None]], [[0]]),
    (Annotated[list[Small], at.MinLen(1)], [[1]], [[], [0]]),
    # They are for a value, so say nothing about a class
    (type[Small], [int, bool], [str]),
    # Those of typingkit
    (values.Positive, [1, 0.5], [0, -1, "a"]),
    (values.Positive[int], [1], [0, 0.5]),
    (values.NonNegative, [0, 0.5], [-1, "a"]),
    (values.NonNegative[int], [0], [-1, 0.5]),
    (values.Negative, [-0.5], [0, 1]),
    (values.NonPositive[int], [0, -1], [1, -0.5]),
    (values.Probability, [0, 1, 0.5], [-0.1, 1.1, NAN]),
    (values.NonEmpty[str], ["a"], ["", ["a"]]),
    (values.NonEmpty[list[int]], [[1]], [[], ["a"]]),
    (values.NonEmpty, ["a", [1]], ["", 1]),
    (list[values.Positive], [[1, 0.5]], [[0]]),
    (values.Positive | None, [None, 1], [0]),
]


@pytest.mark.parametrize("checker", ["builtin", "beartype", "typeguard"])
@pytest.mark.parametrize(("tp", "right", "wrong"), CASES)
def test_everywhere(tp: Any, right: list[Any], wrong: list[Any], checker: Any) -> None:
    if checker == "typeguard" and getattr(tp, "__origin__", None) in (Any, type):
        pytest.skip("Typeguard fails for Annotated[Any, ...] and type[Annotated[...]]")
    rules = Rules(int_as_float=True)  # Which beartype refuses unless told

    @enforce_types(checker=checker, rules=rules)
    def given(x: tp) -> None: ...

    @enforce_types(checker=checker, rules=rules)
    def returned(x: Any) -> tp:
        return x

    @enforce_types(checker=checker, rules=rules)
    def inside(x: Any) -> None:
        check_type(x, tp)

    @enforce_types(checker=checker, rules=rules)
    def rest(*x: tp) -> None: ...

    @dataclass
    class Item(TypedDataclass, checker=checker, rules=rules):
        x: tp

    def changed(x: Any) -> None:
        item.x = x

    uses: list[Callable[[Any], Any]] = [given, returned, inside, rest, Item]
    if right:
        item = Item(right[0])
        uses.append(changed)
    for use in uses:
        for _ in range(2):  # Before and after code is written
            for value in wrong:
                with pytest.raises(AnnotationError):
                    use(value)
            for value in right * (CALLS if checker == "builtin" else 1):
                use(value)
    if checker == "builtin":
        assert all(fits_type(value, tp) for value in right)
        assert not any(fits_type(value, tp) for value in wrong)
        items = SizedList[int, tp](right)
        for value in wrong:
            with pytest.raises(ItemError):
                items.append(value)
            with pytest.raises(ItemError):
                SizedList[int, tp]([*right, value])


@pytest.mark.parametrize(
    ("tp", "value", "message"),
    [
        (Annotated[float, at.Gt(0)], -1.0, "expected a value > 0, got -1.0"),
        (Annotated[float, at.Gt(0)], "a", "expected 'float', got 'str'"),
        (Small, 11, "expected a value <= 10, got 11"),
        (Small | None, 0, "expected a value > 0, got 0"),
        (Annotated[str, at.Len(2)], "a", "expected a length >= 2, got 'a'"),
        (Annotated[int, at.MultipleOf(2)], 3, "expected a multiple of 2, got 3"),
        (
            at.IsFinite[float],
            math.inf,
            "expected a value for Predicate(math.isfinite), got inf",
        ),
        (Annotated[list[int], at.MinLen(1)], ["a"], "expected 'list[int]', got ['a']"),
    ],
)
def test_messages(tp: Any, value: Any, message: str) -> None:
    with pytest.raises(AnnotationError, match=re.escape(message)):
        check_type(value, tp)


def test_items_and_keys() -> None:
    with pytest.raises(ItemError, match="Item at index 1: expected a value > 0, got 0"):
        SizedList[int, Small]([1, 0])
    rates = SizedDict[int, at.LowerCase[str], Small]({"a": 1})
    with pytest.raises(ItemError, match="Value of key 'b'"):
        rates["b"] = 0
    with pytest.raises(ItemError, match="Key 'B'"):
        rates["B"] = 1
    assert rates == {"a": 1}


class Options(TypedDict, total=False):
    rate: Annotated[Required[float], at.Gt(0)]  # type: ignore[valid-type]
    size: Small


def test_typed_dict() -> None:
    assert Options.__required_keys__ == {"rate"}
    assert fits_type({"rate": 1.0, "size": 3}, Options)
    for wrong in ({"rate": 0.0}, {"rate": 1.0, "size": 0}, {"size": 1}):
        assert not fits_type(wrong, Options)


def test_sizes_and_arrays() -> None:
    finite: Any = at.Predicate(lambda x: bool(np.isfinite(x).all()))

    @enforce_types
    def f(
        n: Annotated[N, at.Gt(1)],
        x: Annotated[TypedNDArray[tuple[N]], finite],
        more: tuple[Annotated[TypedNDArray[tuple[N]], finite], ...] = (),
    ) -> None: ...

    ones, wrong = np.ones(2), np.array([1, np.nan])
    for _ in range(CALLS):
        f(2, ones, (ones, ones))
        with pytest.raises(AnnotationError, match="Predicate"):
            f(2, wrong)
        with pytest.raises(AnnotationError):
            f(2, ones, (ones, wrong))
        with pytest.raises(AnnotationError, match="> 1"):
            f(1, np.ones(1))
        with pytest.raises(DimensionError):
            f(2, np.ones(3))


@pytest.mark.parametrize("rule", [at.Gt(0), at.MultipleOf(1)])
@pytest.mark.parametrize("size", [0, 1, 2])
def test_a_rule_for_one_value_is_not_for_an_array(rule: Any, size: int) -> None:
    @enforce_types
    def f(x: Annotated[TypedNDArray[tuple[N]], rule]) -> None: ...

    for _ in range(CALLS):
        with pytest.raises(TypeError, match="Use a Predicate"):
            f(np.ones(size))


def test_scalars_of_numpy_are_single_values() -> None:
    assert fits_type(np.float32(1), Annotated[np.floating, at.Gt(0)])
    assert fits_type(np.array(1), Annotated[np.ndarray, at.Gt(0)])
    assert not fits_type(np.array(-1), Annotated[np.ndarray, at.Gt(0)])


def test_leaves_of_a_tree() -> None:
    @enforce_types
    def f(x: PyTree[values.Positive]) -> None: ...

    for _ in range(CALLS):
        f({"a": [1.0, 2.0]})
        with pytest.raises(AnnotationError, match=r"\['b'\].*> 0"):
            f({"a": [1.0], "b": 0.0})


def test_predicate_that_raises() -> None:
    @enforce_types
    def f(x: Annotated[object, at.Predicate(math.isfinite)]) -> None: ...

    for _ in range(CALLS):
        f(1)
        with pytest.raises(TypeError, match="real number") as info:
            f("a")
        assert not isinstance(info.value, AnnotationError)
        assert "Predicate(math.isfinite)" in info.value.__notes__[0]


def test_what_turns_them_off() -> None:
    @enforce_types(checker=None)
    def unchecked(x: Small, y: Annotated[TypedNDArray[tuple[N]], at.Gt(0)]) -> None: ...

    @enforce_types
    def f(x: Small = 0) -> None: ...

    got: list[Any] = []

    @enforce_types(checker=lambda value, tp: got.append(tp))
    def own(x: Small) -> None: ...

    for _ in range(CALLS):
        unchecked(0, np.ones(2))
        f()  # Defaults aren't checked
        with RuntimeOptions.scoped(validate=False):
            f(0)
    own(0)  # A checker of your own is given the rules
    assert got == [Small, type(None)]


def test_dataclass_that_extends_another() -> None:
    @dataclass(frozen=True)
    class Parent(TypedDataclass[N]):
        x: TypedNDArray[tuple[N]]
        rate: "values.Positive"

    @dataclass(frozen=True)
    class Child(Parent[Literal[2]]):
        share: values.Probability = 5  # Defaults aren't checked

    for _ in range(CALLS):
        Child(np.ones(2), 1.0)
        for wrong in ((np.ones(2), 0.0), (np.ones(2), 1.0, 2.0)):
            with pytest.raises(AnnotationError):
                Child(*wrong)
        with pytest.raises(DimensionError):
            Child(np.ones(3), 1.0)
    with pytest.raises((FrozenInstanceError, AnnotationError)):
        Child(np.ones(2), 1.0).rate = 0  # type: ignore[misc]  # pyright: ignore


type Nested = list[Nested] | Small
type Endless = list[Endless]
type Itself = Itself | None  # type: ignore[misc]  # pyright: ignore


def test_aliases_that_contain_themselves() -> None:
    assert fits_type([[1], 2], Nested) and not fits_type([[1], 0], Nested)
    assert has_rules(Nested) and not has_rules(Endless) and not has_rules(Itself)
    assert has_rules(Options) and not has_rules(dict[str, int])

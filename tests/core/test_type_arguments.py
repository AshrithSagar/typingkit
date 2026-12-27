"""
Type argument tests
=======
Which type arguments a class or alias has, after subclassing and binding some at a time.
"""
# tests/core/test_type_arguments.py

# Types are used as values here
# mypy: disable-error-code="misc, valid-type, type-arg"
# pyright: reportPrivateUsage = false

import copy
from types import GenericAlias
from typing import Annotated, Any, Generic, Literal, TypeVarTuple, get_args, get_origin

import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    LengthError,
    RuntimeGeneric,
    SizedDict,
    SizedList,
    get_runtime_args,
    get_runtime_mapping,
    is_runtime_specialised,
)
from typingkit.core.generics import _build_mapping, _substitute

A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")
Ts = TypeVarTuple("Ts")
IntByDefault = TypeVar("IntByDefault", default=int)
StrByDefault = TypeVar("StrByDefault", default=str)
Number = TypeVar("Number", bound=int, default=int)
IntOrStr = TypeVar("IntOrStr", int, str)


class Mixin: ...


class OtherMixin: ...


class One(RuntimeGeneric[A]): ...


class Two(RuntimeGeneric[A, B]): ...


class Three(RuntimeGeneric[A, B, C]): ...


class Defaults(RuntimeGeneric[IntByDefault, StrByDefault]): ...


class Bounded(RuntimeGeneric[Number]): ...


class Constrained(RuntimeGeneric[IntOrStr]): ...


class Variadic(RuntimeGeneric[*Ts]): ...


class First(RuntimeGeneric[A, *Ts]): ...


class Last(RuntimeGeneric[*Ts, B]): ...


class Both(RuntimeGeneric[A, *Ts, B]): ...


class Fixed(RuntimeGeneric[int, *Ts, str]): ...


# Subclasses that give some of the arguments


class OneInt(One[int]): ...


class OneStr(One[str]): ...


class OneLiteral(One[Literal[3]]): ...


class TwoInt(Two[int, B]): ...


class TwoIntStr(TwoInt[str]): ...


class ThreeInt(Three[int, B, C]): ...


class ThreeIntStr(ThreeInt[str, C]): ...


class ThreeIntStrFloat(ThreeIntStr[float]): ...


class OfAlias(Three[int, B, C][str, C]): ...


class StillDefault(Defaults[IntByDefault]): ...


class ConstrainedInt(Constrained[int]): ...


class FirstInt(First[int, *Ts]): ...


class FirstIntStrFloat(FirstInt[str, float]): ...


class LastInt(Last[*Ts, int]): ...


class MixinFirst(Mixin, OtherMixin, Two[int, str]): ...


class MixinLast(Two[int, str], Mixin): ...


class MixinBetween(Mixin, TwoInt[str]): ...


class OtherOneInt(One[int]): ...


class Diamond(OneInt, OtherOneInt): ...


class TwoBases(One[bytes], Two[int, str]): ...


class Plain(Generic[A]): ...


class WithPlain(RuntimeGeneric[A], Plain[A]): ...


class Pair(SizedList[Literal[2], int]): ...


class Point(Pair): ...


class MixinPoint(Mixin, Point): ...


@pytest.mark.parametrize(
    ("tp", "expected"),
    [
        (One[int], (int,)),
        (Two[int, str], (int, str)),
        (Two[int, Any], (int, Any)),
        (One[Literal[3]], (Literal[3],)),
        (One[Literal[4, 5]], (Literal[4, 5],)),
        (One[list[int]], (list[int],)),
        (Bounded[Literal[3]], (Literal[3],)),
        (Constrained[str], (str,)),
        # Defaults
        (Defaults, (int, str)),
        (Defaults[bool], (bool, str)),
        (Defaults[bool, bytes], (bool, bytes)),
        (StillDefault, (int, str)),
        # Any number of arguments
        (Variadic, ()),
        (Variadic[int], (int,)),
        (Variadic[int, list[str]], (int, list[str])),
        (First[int], (int,)),
        (First[int, str, float], (int, str, float)),
        (Last[int, str, float], (int, str, float)),
        (Both[int, float], (int, float)),
        (Both[int, str, bytes, float], (int, str, bytes, float)),
        (Fixed[float], (int, float, str)),
        (Fixed[float, list[int]], (int, float, list[int], str)),
        # Some at a time
        (Two[int, B], (int, B)),
        (Two[int, B][str], (int, str)),
        (Three[int, B, C][str, C][float], (int, str, float)),
        (First[int, *Ts][str, float], (int, str, float)),
        # Subclasses
        (OneInt, (int,)),
        (OneStr, (str,)),
        (OneLiteral, (Literal[3],)),
        (TwoInt[str], (int, str)),
        (TwoIntStr, (int, str)),
        (ThreeIntStrFloat, (int, str, float)),
        (OfAlias[float], (int, str, float)),
        (ConstrainedInt, (int,)),
        (FirstInt, (int,)),
        (FirstInt[str, float], (int, str, float)),
        (FirstIntStrFloat, (int, str, float)),
        (LastInt[str, float], (str, float, int)),
        (Pair, (Literal[2], int)),
        (Point, (Literal[2], int)),
        # Other base classes
        (MixinFirst, (int, str)),
        (MixinLast, (int, str)),
        (MixinBetween, (int, str)),
        (MixinPoint, (Literal[2], int)),
        (Diamond, (int,)),
        (WithPlain[int], (int,)),
        # Other generics
        (list[int], (int,)),
        (dict[str, int], (str, int)),
        # Containers
        (SizedDict[Literal[2], str, int], (Literal[2], str, int)),
        (SizedDict[Literal[2]], (Literal[2], Any, Any)),
        (SizedList[Annotated[int, []]], (Annotated[int, []], Any)),  # Not hashable
    ],
    ids=str,
)
def test_args(tp: Any, expected: tuple[Any, ...]) -> None:
    assert get_runtime_args(tp) == expected
    assert get_runtime_args(tp) == expected  # Also once it is cached


@pytest.mark.parametrize(
    ("cls", "upto", "expected"),
    [
        (OneInt, One, (int,)),
        (ThreeIntStrFloat, Three, (int, str, float)),
        (TwoIntStr, Two, (int, str)),
        (MixinFirst, Two, (int, str)),
        (MixinBetween, Two, (int, str)),
        (Diamond, One, (int,)),
        # Each of several bases has its own
        (TwoBases, One, (bytes,)),
        (TwoBases, Two, (int, str)),
    ],
)
def test_args_of_a_base_class(cls: Any, upto: Any, expected: Any) -> None:
    assert get_runtime_args(cls, upto=upto) == expected


def test_classes_that_are_not_runtime_generic() -> None:
    class Child(Plain[int]): ...

    class Ints(list[int]): ...

    assert get_runtime_args(Child) == (int,)
    assert get_runtime_args(Ints) == ()
    assert get_runtime_args(OneInt, upto=Two) == ()  # Not one of its bases


@pytest.mark.parametrize(
    "make",
    [
        lambda: Two[int, str, float],
        lambda: Two[int, B][str, float],
        lambda: SizedList[int][int, int, int],
        lambda: SizedDict[int][int, int, int, int],
    ],
)
def test_too_many_arguments(make: Any) -> None:
    with pytest.raises(TypeError):
        make()


def test_missing_argument() -> None:
    with pytest.raises(TypeError, match="Missing type argument"):
        get_runtime_args(One)


def test_unpacking_the_arguments() -> None:
    a, *ts, b = get_runtime_args(Both[int, str, float, bool])
    assert (a, ts, b) == (int, [str, float], bool)


def test_mapping() -> None:
    mapping = get_runtime_mapping(TwoInt[str])
    assert (mapping[A], mapping[B]) == (int, str)
    # Its own TypeVars, and the TypeVarTuple of RuntimeGeneric
    assert len(get_runtime_mapping(SizedDict)) == 4


def test_is_specialised() -> None:
    assert is_runtime_specialised(SizedDict[Literal[2], str, int])
    assert is_runtime_specialised(SizedDict)  # Its TypeVars have defaults
    assert not is_runtime_specialised(Two[int, B])


class TestAlias:
    def test_is_a_generic_alias(self) -> None:
        alias = Two[int, str]
        assert isinstance(alias, GenericAlias)
        assert get_origin(alias) is Two
        assert get_args(alias) == (int, str)

    def test_repr(self) -> None:
        assert repr(Two[int, str]).endswith("Two[int, str]")

    def test_reuse_and_copies(self) -> None:
        alias: Any = SizedList[Literal[2], int]
        get_runtime_mapping(alias).clear()  # A copy, so the alias isn't affected
        for each in (alias, copy.copy(alias), copy.deepcopy(alias)):
            assert get_runtime_args(each) == (Literal[2], int)
            assert each == alias and hash(each) == hash(alias)
        alias([1, 2])
        with pytest.raises(LengthError):
            alias([1])

    def test_arguments_that_are_not_hashable(self) -> None:
        alias: Any = SizedList[Annotated[int, []], Annotated[int, []]]
        assert alias([1]) == [1]


class TestBuildMapping:
    @pytest.mark.parametrize(
        ("params", "args", "expected"),
        [
            ((), (), {}),
            ((A, B), (int, str), {A: int, B: str}),
            ((IntOrStr,), (int,), {IntOrStr: int}),
            ((Ts,), (), {Ts: ()}),
            ((Ts,), (int, str), {Ts: (int, str)}),
            ((A, Ts), (int, str, float), {A: int, Ts: (str, float)}),
            ((Ts, B), (int, str, float), {Ts: (int, str), B: float}),
            ((A, Ts, B), (int, str, float), {A: int, Ts: (str,), B: float}),
            ((IntByDefault,), (), {IntByDefault: int}),
            (
                (IntByDefault, StrByDefault),
                (bool,),
                {IntByDefault: bool, StrByDefault: str},
            ),
        ],
        ids=str,
    )
    def test_valid(self, params: Any, args: Any, expected: Any) -> None:
        assert _build_mapping(params, args)[0] == expected

    @pytest.mark.parametrize(
        ("params", "args"),
        [
            ((), (int,)),
            ((A, B), (int, str, float)),
            ((A, B), (int,)),
            ((A, Ts, B), (int,)),
        ],
        ids=str,
    )
    def test_wrong_number_of_arguments(self, params: Any, args: Any) -> None:
        with pytest.raises(TypeError):
            _build_mapping(params, args)


@pytest.mark.parametrize(
    ("tp", "mapping", "expected"),
    [
        (A, {A: int}, int),
        (A, {B: int}, A),
        (Ts, {Ts: (int, str)}, (int, str)),
        (list[int], {}, list[int]),
        (list[int], {A: str}, list[int]),
        (list[A], {A: str}, list[str]),
        (list[A], {A: Literal[5]}, list[Literal[5]]),
        (dict[A, list[B]], {A: int, B: str}, dict[int, list[str]]),
    ],
    ids=str,
)
def test_substitute(tp: Any, mapping: Any, expected: Any) -> None:
    assert _substitute(tp, mapping) == expected

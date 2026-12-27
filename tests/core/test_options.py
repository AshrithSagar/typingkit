"""
Option tests
=======
Options of a class, those for all classes, and those of a ``scoped()`` block.
"""
# tests/core/test_options.py

import asyncio
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, dataclass
from typing import Any, Literal

import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedDict,
    SizedDictOptions,
    SizedList,
    SizedListOptions,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.numpy import NDArrayOptions, TypedNDArray

T = TypeVar("T", default=Any)
N = TypeVar("N", bound=int, default=int)

Pair: Any = SizedList[Literal[2], int]


@dataclass(frozen=True)
class OwnOptions(RuntimeOptions):
    extra: bool = True


@pytest.fixture
def no_checks_by_default() -> Iterator[None]:
    set_global_default_runtime_options(RuntimeOptions(validate=False))
    yield
    reset_global_default_runtime_options()


class TestValues:
    def test_defaults(self) -> None:
        assert RuntimeOptions() == RuntimeOptions(validate=True, propagate=True)

    def test_frozen(self) -> None:
        with pytest.raises(FrozenInstanceError):
            RuntimeOptions().validate = False  # type: ignore[misc]

    def test_merged(self) -> None:
        merged = OwnOptions(extra=False).merged(validate=False)
        assert merged == OwnOptions(validate=False, extra=False)


class TestClasses:
    class Parent(RuntimeGeneric[T], options=RuntimeOptions(propagate=False)): ...

    def test_default(self) -> None:
        class Default(RuntimeGeneric[T]): ...

        assert Default._runtime_options_ == RuntimeOptions()

    def test_inherited(self) -> None:
        class Child(self.Parent[T]): ...  # type: ignore[call-arg, misc, name-defined]

        class Grandchild(Child[T]): ...

        assert Grandchild._runtime_options_.propagate is False

    def test_overridden(self) -> None:
        class Child(self.Parent[T], options=RuntimeOptions()): ...  # type: ignore[call-arg, misc, name-defined]

        assert Child._runtime_options_.propagate is True
        assert self.Parent._runtime_options_.propagate is False

    def test_only_affect_that_class(self) -> None:
        class Loose(
            SizedDict[N, str, int], options=SizedDictOptions(validate_length=False)
        ): ...

        class Strict(SizedDict[N, str, int]): ...

        assert Loose[Literal[2]](a=1) == {"a": 1}
        with pytest.raises(LengthError):
            Strict[Literal[2]](a=1)

    def test_plain_options_keep_the_checks_of_a_container(self) -> None:
        class Items(SizedList[N, T], options=RuntimeOptions(propagate=False)): ...

        items: Any = Items
        with pytest.raises(LengthError):
            items[Literal[2], int]([1])
        with pytest.raises(ItemError):
            items[Literal[1], int](["a"])


class TestGlobalDefault:
    def test_applies_to_every_class(self, no_checks_by_default: None) -> None:
        assert Pair(["a"]) == ["a"]

    def test_can_be_reset(self, no_checks_by_default: None) -> None:
        reset_global_default_runtime_options()
        with pytest.raises(LengthError):
            Pair([1])

    def test_other_options_apply_without_validation(self) -> None:
        set_global_default_runtime_options(RuntimeOptions(propagate=False))
        try:
            resolved = RuntimeOptions.resolve(RuntimeOptions(validate=False))
        finally:
            reset_global_default_runtime_options()
        assert resolved == RuntimeOptions(validate=False, propagate=False)


def resolve(**options: bool) -> RuntimeOptions:
    """What applies to a class with ``options``."""
    return RuntimeOptions.resolve(RuntimeOptions(**options))


class TestScoped:
    def test_until_the_end(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            assert resolve() == RuntimeOptions(validate=False)
        assert resolve() == RuntimeOptions()

    def test_until_an_error(self) -> None:
        with pytest.raises(KeyError):
            with RuntimeOptions.scoped(validate=False):
                raise KeyError
        assert resolve() == RuntimeOptions()

    def test_only_changes_the_options_given(self) -> None:
        with RuntimeOptions.scoped(propagate=False):
            assert resolve(validate=False).validate is False
        with RuntimeOptions.scoped(validate=False):
            resolved = RuntimeOptions.resolve(OwnOptions(extra=False))
            assert resolved == OwnOptions(validate=False, extra=False)

    def test_nested(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            with RuntimeOptions.scoped(propagate=False):
                assert resolve() == RuntimeOptions(validate=False, propagate=False)
            with RuntimeOptions.scoped(validate=True):
                assert resolve() == RuntimeOptions()
            assert resolve() == RuntimeOptions(validate=False)

    def test_wins_over_the_others(self, no_checks_by_default: None) -> None:
        with RuntimeOptions.scoped(validate=True):
            assert resolve().validate is True
            assert resolve(validate=False).validate is True

    @pytest.mark.parametrize("option", ["nope", "validate_length"])
    def test_unknown_option(self, option: str) -> None:
        with pytest.raises(TypeError):
            with RuntimeOptions.scoped(**{option: False}):
                ...

    def test_tasks_have_their_own(self) -> None:
        async def turned_off() -> bool:
            with RuntimeOptions.scoped(validate=False):
                await asyncio.sleep(0)
                return resolve().validate

        async def other() -> bool:
            await asyncio.sleep(0)
            return resolve().validate

        async def both() -> Any:
            return await asyncio.gather(turned_off(), other())

        assert list(asyncio.run(both())) == [False, True]


class TestScopedOfOneType:
    def test_only_that_check(self) -> None:
        with SizedListOptions.scoped(validate_length=False):
            assert Pair([1]) == [1]
            with pytest.raises(ItemError):
                Pair(["a"])
        with pytest.raises(LengthError):
            Pair([1])

    def test_only_that_type(self) -> None:
        with SizedListOptions.scoped(validate_length=False):
            with pytest.raises(LengthError):
                SizedDict[Literal[2]](a=1)

    def test_arrays(self) -> None:
        with NDArrayOptions.scoped(validate_shape=False):
            assert TypedNDArray[tuple[Literal[2]]]([1, 2, 3]).shape == (3,)

    def test_nested_with_those_of_all(self) -> None:
        with SizedListOptions.scoped(validate_length=False):
            with RuntimeOptions.scoped(propagate=False):
                resolved = RuntimeOptions.resolve(SizedListOptions())
        assert resolved == SizedListOptions(validate_length=False, propagate=False)

    def test_propagate_stops_at_the_container(self) -> None:
        inner = SizedList([1])
        with RuntimeOptions.scoped(propagate=False):
            assert SizedList[int, Pair]([inner]) == [[1]]
        with pytest.raises(LengthError):
            SizedList[int, Pair]([inner])

"""
Self tests
=======
What ``Self`` is in methods with ``enforce_types``.
"""
# tests/core/test_self.py

import asyncio
from collections.abc import Callable, Iterator
from typing import Any, Protocol, Self

import pytest

from typingkit.core import AnnotationError, RuntimeOptions, enforce_types

wrong: Any = 1


class Base:
    @enforce_types
    def same(self) -> Self:
        return self

    @enforce_types
    def copy(self) -> Self:
        return Base()  # type: ignore[return-value]

    @enforce_types
    def bad(self) -> Self:
        return wrong  # type: ignore[no-any-return]

    @enforce_types
    def maybe(self, value: Any) -> Self | None:
        return value  # type: ignore[no-any-return]

    @enforce_types
    def several(self, *values: Any) -> list[Self]:
        return list(values)

    @enforce_types
    def pick(self, other: Self) -> Self:
        return other

    @enforce_types
    def apply(self, func: Callable[[Self], int]) -> int:
        return func(self)

    @classmethod
    @enforce_types
    def make(cls, is_right: bool = True) -> Self:
        return cls() if is_right else wrong

    @enforce_types
    def each(self, *values: Any) -> Iterator[Self]:
        yield from values

    @enforce_types
    async def wait(self, value: Any) -> Self:
        return value  # type: ignore[no-any-return]

    @enforce_types
    def annotated(self: Self, count: int) -> Self:
        return self


class Child(Base): ...


@pytest.fixture(params=[1, 20], ids=["first", "quick"])
def times(request: pytest.FixtureRequest) -> range:
    return range(request.param)


def test_result(times: range) -> None:
    for _ in times:
        base, child = Base(), Child()
        assert child.same() is child
        assert base.same() is base
        assert child.annotated(1) is child
        base.copy()
        with pytest.raises(AnnotationError, match="expected 'Child', got 'Base'"):
            child.copy()
        with pytest.raises(AnnotationError, match="return value: expected 'Base'"):
            base.bad()


def test_class_that_comes_first_does_not_matter() -> None:
    class Parent:
        @enforce_types
        def new(self, value: Any) -> Self:
            return value  # type: ignore[no-any-return]

    class Own(Parent): ...

    with pytest.raises(AnnotationError):
        Own().new(Parent())
    for _ in range(20):
        Parent().new(Parent())
        Own().new(Own())
        with pytest.raises(AnnotationError):
            Own().new(Parent())


def test_inside_other_types(times: range) -> None:
    for _ in times:
        child = Child()
        assert child.maybe(None) is None
        assert child.maybe(child) is child
        assert child.several(child, child) == [child, child]
        with pytest.raises(AnnotationError):
            child.maybe(Base())
        with pytest.raises(AnnotationError):
            child.several(child, Base())
        assert child.apply(lambda _: 1) == 1


def test_argument_may_be_of_the_class_with_the_method(times: range) -> None:
    for _ in times:
        base, child = Base(), Child()
        # Type checkers allow this if the variable is declared as a Base
        assert child.pick(base) is base  # type: ignore[arg-type]
        assert base.pick(child) is child
        with pytest.raises(AnnotationError, match="parameter `other`: expected 'Base'"):
            child.pick(wrong)


def test_class_method(times: range) -> None:
    for _ in times:
        assert type(Child.make()) is Child
        assert type(Base().make()) is Base
        with pytest.raises(AnnotationError):
            Child.make(False)


def test_generator_and_async(times: range) -> None:
    for _ in times:
        child = Child()
        assert list(child.each(child)) == [child]
        with pytest.raises(AnnotationError, match="yielded item"):
            list(child.each(child, Base()))
        assert asyncio.run(child.wait(child)) is child
        with pytest.raises(AnnotationError):
            asyncio.run(child.wait(Base()))
        asyncio.run(Base().wait(Base()))


def test_method_of_metaclass() -> None:
    class Meta(type):
        @enforce_types
        def itself(cls) -> Self:  # type: ignore[misc]
            return cls

    class Made(metaclass=Meta): ...

    assert Made.itself() is Made


def test_protocol_that_is_extended() -> None:
    class Shape(Protocol):
        @enforce_types
        def merge(self, other: Self) -> Self:
            return other

    class Square(Shape): ...

    square = Square()
    assert square.merge(square) is square


def test_function_that_is_not_of_the_class() -> None:
    @enforce_types
    def outside(self: Any) -> Self:  # type: ignore[misc]
        return self  # type: ignore[no-any-return]

    class Later:
        method: Any = outside

    assert outside(1) == 1
    later = Later()
    assert later.method() is later


def test_turned_off() -> None:
    for _ in range(20):
        with RuntimeOptions.scoped(validate=False):
            assert Base().bad() == wrong


@pytest.mark.parametrize("checker", ["beartype", "typeguard"])
def test_other_checkers(checker: str) -> None:
    pytest.importorskip(checker)

    class Own:
        @enforce_types(checker=checker)
        def give(self, value: Any) -> Self:
            return value  # type: ignore[no-any-return]

    own = Own()
    assert own.give(own) is own
    with pytest.raises(AnnotationError):
        own.give(1)

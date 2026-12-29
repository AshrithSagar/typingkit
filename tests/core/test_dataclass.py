"""
Tests for SizedDataclass
"""
# tests/core/test_dataclass.py

import copy
import pickle
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    LengthError,
    RuntimeOptions,
    SizedDataclass,
    SizedDict,
    SizedList,
    SizeError,
    TypedDataclass,
)
from typingkit.core import dataclass as dataclass_module
from typingkit.numpy import (
    DimensionError,
    DTypeError,
    RankError,
    TypedNDArray,
    enforce_types,
)
from typingkit.numpy.dims import Add

pytestmark = pytest.mark.filterwarnings("ignore:SizedDataclass will be removed")

N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)


@dataclass(frozen=True)
class Batch(SizedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: TypedNDArray[tuple[N]]
    names: SizedList[N, str] | None = None
    note: str = ""


@dataclass
class Layer(SizedDataclass[M, N]):
    weights: TypedNDArray[tuple[M, N], np.dtype[np.float64]]
    bias: TypedNDArray[tuple[M]]
    extended: TypedNDArray[tuple[Add[N, Literal[1]]]] | None = None


B: Any = Batch
L: Any = Layer
z = np.zeros


class TestAgreement:
    @pytest.mark.parametrize(
        "make", [B, B[int], B[Literal[4]], B[Literal[4, 5]]], ids=str
    )
    def test_equal_sizes(self, make: Any) -> None:
        batch = make(z((4, 2)), z(4), ["a"] * 4, "x")
        assert type(batch) is Batch
        assert batch.act.shape == (4,)

    @pytest.mark.parametrize("make", [B, B[int], B[Literal[4]]], ids=str)
    def test_different_sizes(self, make: Any) -> None:
        with pytest.raises(SizeError, match="N is 4 in 'obs', but 5 in 'act'"):
            make(z((4, 2)), z(5))
        with pytest.raises(SizeError, match="'names'"):
            make(z((4, 2)), z(4), ["a"])

    def test_against_the_type_arguments(self) -> None:
        with pytest.raises(DimensionError) as error:
            B[Literal[4]](z((5, 2)), z(5))
        assert error.value.__notes__ == ["In field 'obs' of Batch"]

    def test_fixed_sizes_and_dtypes(self) -> None:
        with pytest.raises(DimensionError):
            B(z((4, 3)), z(4))
        with pytest.raises(RankError):
            B(z((4, 2)), z((4, 1)))
        with pytest.raises(DTypeError):
            L(z((2, 3), dtype=np.int64), z(2))

    def test_several_typevars(self) -> None:
        assert L(z((2, 3)), z(2)).bias.shape == (2,)
        with pytest.raises(SizeError, match="M is 2"):
            L(z((2, 3)), z(3))
        with pytest.raises(DimensionError):
            L[Literal[2], Literal[4]](z((2, 3)), z(2))

    def test_computed_from_another_size(self) -> None:
        assert L(z((2, 3)), z(2), z(4)).extended.shape == (4,)
        with pytest.raises(DimensionError):
            L(z((2, 3)), z(2), z(3))

    def test_size_zero(self) -> None:
        assert B(z((0, 2)), z(0)).act.shape == (0,)
        with pytest.raises(SizeError):
            B(z((0, 2)), z(1))


class TestFields:
    def test_typed_values_are_checked_again(self) -> None:
        act: Any = TypedNDArray[tuple[int]]
        with pytest.raises(SizeError):
            B(z((4, 2)), act(z(5)))
        with pytest.raises(DimensionError):
            B[Literal[5]](z((4, 2)), act(z(4)))

    def test_values_are_kept_as_they_are(self) -> None:
        act = z(4)
        names = ["a"] * 4
        batch = B(z((4, 2)), act, names)
        assert batch.act is act and batch.names is names

    def test_wrong_kind_of_value(self) -> None:
        with pytest.raises(TypeError, match="Field 'act' of Batch: expected an array"):
            B(z((4, 2)), [0, 0, 0, 0])

    def test_optional(self) -> None:
        assert B(z((4, 2)), z(4), None).names is None

    def test_union_with_another_type(self) -> None:
        @dataclass
        class Scaled(SizedDataclass[N]):
            values: TypedNDArray[tuple[N]]
            scale: TypedNDArray[tuple[N]] | float

        S: Any = Scaled
        assert S(z(3), 2.0).scale == 2.0
        S(z(3), z(3))
        with pytest.raises(SizeError):
            S(z(3), z(4))

    def test_only_containers(self) -> None:
        @dataclass
        class Columns(SizedDataclass[N]):
            keys: SizedList[N, str]
            index: SizedDict[N, str, int]
            extra: list[int] = field(default_factory=list)

        columns: Any = Columns
        assert columns(["a"], {"a": 1}).index == {"a": 1}
        with pytest.raises(SizeError):
            columns(["a", "b"], {"a": 1})

    def test_limits(self) -> None:
        with pytest.raises(LengthError):

            @dataclass
            class NotEmpty(SizedDataclass[N]):
                items: SizedList[AtLeast[Literal[1]], int]

            make: Any = NotEmpty
            make([])


class TestClasses:
    def test_subclass_with_a_fixed_size(self) -> None:
        @dataclass(frozen=True)
        class Batch4(Batch[Literal[4]]):
            extra: float = 0.0

        batch: Any = Batch4
        assert batch(z((4, 2)), z(4)).extra == 0
        with pytest.raises(DimensionError):  # Without any type arguments
            batch(z((5, 2)), z(5))

    def test_nested(self) -> None:
        @dataclass
        class Pair(SizedDataclass[M]):
            first: Batch[M]
            second: Batch[M]
            weights: TypedNDArray[tuple[M]]

        pair: Any = Pair
        four, five = B(z((4, 2)), z(4)), B(z((5, 2)), z(5))
        assert pair(four, four, z(4)).first is four
        with pytest.raises(SizeError, match="M is 4 in 'first', but 5 in 'second'"):
            pair(four, five, z(4))
        with pytest.raises(SizeError):
            pair(four, four, z(5))

    def test_own_post_init(self) -> None:
        @dataclass
        class Doubled(SizedDataclass[N]):
            a: SizedList[N, int]
            b: Any = None

            def __post_init__(self, *args: Any) -> None:
                super().__post_init__(*args)
                self.b = self.a * 2

        doubled: Any = Doubled
        assert doubled([1]).b == [1, 1]

    def test_must_be_a_dataclass(self) -> None:
        class Plain(SizedDataclass[N]): ...

        plain: Any = Plain
        with pytest.raises(TypeError, match="needs the @dataclass"):
            plain[int]()


def test_typevar_that_stands_for_something_else_in_the_parent() -> None:
    @dataclass
    class Parent(SizedDataclass[M, N]):
        x: SizedList[M, int]
        y: SizedList[N, int]

    @dataclass
    class Swapped(Parent[N, M]):
        z: SizedList[M, int]

    cls: Any = Swapped
    cls([1], [1, 2], [1, 2])
    cls[Literal[1], Literal[2]]([1], [1, 2], [1, 2])
    with pytest.raises(SizeError):
        cls([1], [1, 2], [1])


def test_replace_checks_again() -> None:
    batch = B(z((4, 2)), z(4))
    assert replace(batch, obs=z((5, 2)), act=z(5)).act.shape == (5,)
    with pytest.raises(SizeError):
        replace(batch, act=z(5))


def test_copy_and_pickle() -> None:
    batch = B[Literal[4]](z((4, 2)), z(4))
    for new in (copy.deepcopy(batch), pickle.loads(pickle.dumps(batch))):
        assert type(new) is Batch and new.act.shape == (4,)


def test_validation_can_be_turned_off() -> None:
    with RuntimeOptions.scoped(validate=False):
        assert B(z((4, 2)), z(5)).act.shape == (5,)


def test_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning) as caught:

        @dataclass(slots=True)  # Which makes the class twice
        class Points(SizedDataclass[N]):
            x: SizedList[N, int]

        @dataclass
        class Named(Points[N]):
            name: str

    (warning,) = caught
    assert str(warning.message) == (
        "SizedDataclass will be removed in 0.6.0. Use TypedDataclass instead,"
        " or TypedDataclass with checker=None for the closest behaviour."
    )
    source = Path(__file__).read_text(encoding="utf-8").splitlines()
    assert warning.filename == __file__
    assert "Points" in "".join(source[warning.lineno - 1 : warning.lineno + 1])
    named: Any = Named
    named([1], "a")


def test_typed_dataclass_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        @dataclass(slots=True)
        class Points(TypedDataclass[N]):
            x: SizedList[N, int]

        assert not issubclass(Points, SizedDataclass)


def test_annotations_are_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    B(z((4, 2)), z(4))

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read again")

    monkeypatch.setattr(dataclass_module, "get_type_hints", fail)
    monkeypatch.setattr(dataclass_module, "fields", fail)
    B(z((5, 2)), z(5))
    with pytest.raises(SizeError):
        B(z((5, 2)), z(4))


def test_annotations_that_are_not_hashable() -> None:
    @dataclass
    class Labelled(SizedDataclass[N]):
        a: TypedNDArray[tuple[N], Annotated[np.dtype[np.float64], []]]
        b: TypedNDArray[tuple[N]]

    make: Any = Labelled
    make(z(2), z(2))
    make[Literal[2]](z(2), z(2))
    with pytest.raises(SizeError):
        make(z(2), z(3))


def test_enforce_types_with_the_same_typevar() -> None:
    @enforce_types
    def f(a: TypedNDArray[tuple[N]]) -> Any:
        return B(z((4, 2)), z(4))  # Has an N of its own

    f(TypedNDArray(z(3)))

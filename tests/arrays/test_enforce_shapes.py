"""
Enforce shapes tests
=======
What ``enforce_shapes`` checks, and when. ``enforce_types`` has to check the same, so
each test is written for that one, and runs with both.
"""
# tests/arrays/test_enforce_shapes.py

import asyncio
import inspect
import sys
import typing
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import FunctionType
from typing import Any, Generic, Literal, Optional

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit import core
from typingkit.core import (
    AnnotationError,
    AtMost,
    ItemError,
    LengthError,
    RuntimeGeneric,
    RuntimeOptions,
    SizedDataclass,
    SizedList,
    SizedListOptions,
    SizedTuple,
    SizeError,
    _binding,
    enforce_types,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.numpy import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    TypedNDArray,
    enforce_shapes,
)
from typingkit.numpy.dims import Add, Mul

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
A: Any = TypedNDArray

# The warning has a test of its own
pytestmark = pytest.mark.filterwarnings("ignore:enforce_shapes will be removed")


def decorated(owner: Any) -> Iterator[tuple[Any, str, Any]]:
    """The functions under ``enforce_types`` in this module, and in its classes."""
    for name, value in list(vars(owner).items()):
        function = getattr(value, "__func__", value)  # That of a staticmethod
        if getattr(value, "__module__", None) != __name__:
            continue  # Imported
        if isinstance(value, type):
            yield from decorated(value)
        elif isinstance(function, FunctionType) and hasattr(function, "__wrapped__"):
            yield owner, name, value


@pytest.fixture(autouse=True, params=["enforce_shapes", "enforce_types"])
def decorator(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs each test again with ``enforce_shapes`` in place of ``enforce_types``."""
    if request.param == "enforce_types":
        stricter = request.node.get_closest_marker("stricter")
        if stricter is not None:
            (reason,) = stricter.args
            request.node.add_marker(
                pytest.mark.xfail(raises=AnnotationError, strict=True, reason=reason)
            )
        return
    module = sys.modules[__name__]
    for owner, name, value in decorated(module):
        function = getattr(value, "__func__", value)
        replaced: Any = enforce_shapes(function.__wrapped__)
        if isinstance(value, staticmethod):
            replaced = staticmethod(replaced)
        monkeypatch.setattr(owner, name, replaced)
    monkeypatch.setattr(module, "enforce_types", enforce_shapes)


def test_is_deprecated() -> None:
    with pytest.warns(DeprecationWarning) as caught:

        @enforce_shapes
        def f(a: TypedNDArray[tuple[N]]) -> None: ...

    (warning,) = caught
    assert str(warning.message) == (
        "enforce_shapes will be removed in 0.6.0. Use enforce_types instead,"
        " or enforce_types(checker=None) for the closest behaviour."
    )
    function: Any = f
    line = function.__wrapped__.__code__.co_firstlineno  # That of the decorator
    assert (warning.filename, warning.lineno) == (__file__, line)


def zeros(*shape: int) -> TypedNDArray[Any, Any]:
    return TypedNDArray(np.zeros(shape))


@enforce_types
def add(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> str:
    return "called"


@enforce_types
def grow(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
    return zeros(a.shape[0] + 1)


class TestArrays:
    @pytest.mark.parametrize(
        ("size", "good", "bad"),
        [
            (Literal[3], 3, 4),
            (Literal[3, 5], 5, 4),
            (Add[Literal[1], Literal[2]], 3, 4),
            (Add[Literal[1, 2], Literal[2]], 4, 5),
        ],
        ids=str,
    )
    def test_fixed_sizes(self, size: Any, good: int, bad: int) -> None:
        def f(a: Any, returned: int) -> Any:
            return zeros(returned)

        f.__annotations__["a"] = f.__annotations__["return"] = A[tuple[size]]
        f = enforce_types(f)
        assert f(zeros(good), good).shape == (good,)
        with pytest.raises(DimensionError, match="parameter `a`"):
            f(zeros(bad), good)
        with pytest.raises(DimensionError, match="return value"):
            f(zeros(good), bad)

    def test_same_typevar_in_two_parameters(self) -> None:
        assert add(zeros(3), zeros(3)) == "called"
        assert add(zeros(4), b=zeros(4)) == "called"  # Another call, so other sizes
        assert add(b=zeros(0), a=zeros(0)) == "called"
        for wrong in (0, 4):
            with pytest.raises(DimensionError, match="`b` dimension 0.*method-level"):
                add(zeros(3), zeros(wrong))
            with pytest.raises(DimensionError):
                add(b=zeros(3), a=zeros(wrong))

    def test_same_typevar_in_the_return_value(self) -> None:
        with pytest.raises(DimensionError, match="return value"):
            grow(zeros(3))

    @pytest.mark.parametrize("size", [0, 3])
    def test_arrays_made_in_the_function(self, size: int) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]], size: int) -> None:
            TypedNDArray[tuple[N]](np.zeros(size))

        f(zeros(size), size)
        with pytest.raises(DimensionError):
            f(zeros(size), 5)


class TestOptions:
    @pytest.mark.parametrize("options", [RuntimeOptions, NDArrayOptions])
    def test_scoped_validate_off(self, options: type[RuntimeOptions]) -> None:
        with options.scoped(validate=False):
            assert add(zeros(3), zeros(4)) == "called"
            assert grow(zeros(3)).shape == (4,)
        with pytest.raises(DimensionError):
            add(zeros(3), zeros(4))

    def test_scoped_validate_shape_off(self) -> None:
        with NDArrayOptions.scoped(validate_shape=False):
            assert add(zeros(3), zeros(4)) == "called"

    def test_global_validate_off(self) -> None:
        set_global_default_runtime_options(RuntimeOptions(validate=False))
        try:
            assert add(zeros(3), zeros(4)) == "called"
            with RuntimeOptions.scoped(validate=True), pytest.raises(DimensionError):
                add(zeros(3), zeros(4))
        finally:
            reset_global_default_runtime_options()


class TestNestedCalls:
    """Each call has sizes of its own, even if it uses the same TypeVar."""

    def test_return_value_of_inner_call(self) -> None:
        @enforce_types
        def inner(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            return a

        @enforce_types
        def outer(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            assert inner(zeros(5)).shape == (5,)
            return a

        assert outer(zeros(3)).shape == (3,)

    def test_outer_sizes_hold_after_inner_call(self) -> None:
        @enforce_types
        def outer(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            add(zeros(5), zeros(5))
            return zeros(5)

        with pytest.raises(DimensionError):
            outer(zeros(3))


class TestDType:
    @staticmethod
    @enforce_types
    def halve(
        a: TypedNDArray[tuple[N], np.dtype[np.floating]],
    ) -> TypedNDArray[tuple[N], np.dtype[np.float64]]:
        return TypedNDArray(a / 2)

    def test_parameter(self) -> None:
        self.halve(TypedNDArray(np.ones(3)))
        with pytest.raises(DTypeError, match="expected floating, got int") as info:
            self.halve(TypedNDArray(np.ones(3, np.int64)))  # type: ignore[arg-type]
        assert info.value.__notes__ == ["In halve(...), parameter `a`"]

    def test_return_value(self) -> None:
        with pytest.raises(DTypeError, match="expected float64, got float32") as info:
            self.halve(TypedNDArray(np.ones(3, np.float32)))
        assert info.value.__notes__ == ["In halve(...), return value"]

    def test_plain_numpy_annotation(self) -> None:
        @enforce_types
        def f(a: np.ndarray[tuple[N], np.dtype[np.int64]]) -> None: ...

        f(np.ones(3, np.int64))
        with pytest.raises(DTypeError):
            f(np.ones(3))  # type: ignore[arg-type]

    def test_any_shape(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[Any, np.dtype[np.float64]]) -> None: ...

        f(zeros(2, 3))
        with pytest.raises(DTypeError):
            f(A(np.ones(2, int)))

    def test_scoped_validate_dtype_off(self) -> None:
        with NDArrayOptions.scoped(validate_dtype=False):
            self.halve(TypedNDArray(np.ones(3, np.int64)))  # type: ignore[arg-type]
            with pytest.raises(DimensionError):
                add(zeros(3), zeros(4))


class TestUnions:
    def test_optional_parameter(self) -> None:
        @enforce_types
        def f(
            a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]] | None = None
        ) -> None: ...

        f(zeros(3))
        f(zeros(3), None)
        f(zeros(3), zeros(3))
        with pytest.raises(DimensionError):
            f(zeros(3), zeros(4))
        with pytest.raises(DimensionError):
            f(zeros(3), b=zeros(4))

    def test_typing_optional(self) -> None:
        @enforce_types
        def f(a: Optional[np.ndarray[tuple[Literal[3]]]]) -> None: ...

        f(None)
        with pytest.raises(DimensionError):
            f(zeros(4))

    def test_optional_return_value(self) -> None:
        @enforce_types
        def f(
            a: TypedNDArray[tuple[N]], size: int | None
        ) -> TypedNDArray[tuple[N]] | None:
            return None if size is None else zeros(size)

        assert f(zeros(3), None) is None
        f(zeros(3), 3)
        with pytest.raises(DimensionError):
            f(zeros(3), 4)

    def test_union_with_another_type(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]] | float) -> None: ...

        f(zeros(3), 1.0)
        f(zeros(3), np.float64(1.0))  # Has a shape too, but isn't an array
        with pytest.raises(DimensionError):
            f(zeros(3), zeros(4))
        with pytest.raises(DimensionError):
            f(zeros(3), np.zeros(4))  # type: ignore[arg-type]

    def test_union_of_arrays_is_not_checked(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]] | TypedNDArray[tuple[M, N]]) -> None: ...

        f(zeros(3))
        f(zeros(2, 3))


class Model(RuntimeGeneric[N]):
    @enforce_types
    def add(self, a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

    @enforce_types
    def make(self, shape: tuple[int, ...]) -> TypedNDArray[tuple[N, N]]:
        return zeros(*shape)


class TestFailedCalls:
    """A call that fails its checks doesn't bind sizes to the instance."""

    def test_parameters(self) -> None:
        model = Model[int]()
        with pytest.raises(DimensionError):
            model.add(zeros(3), zeros(4))
        model.add(zeros(4), zeros(4))
        with pytest.raises(DimensionError):
            model.add(zeros(3), zeros(3))  # Bound to 4 by the call that passed

    def test_return_value(self) -> None:
        model = Model[int]()
        with pytest.raises(DimensionError):
            model.make((3, 4))
        model.make((4, 4))


@dataclass(frozen=True)
class Batch(SizedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: TypedNDArray[tuple[N]]


C: Any = core  # Type checkers don't allow TypeVars in the values below


class TestContainers:
    @staticmethod
    @enforce_types
    def label(a: TypedNDArray[tuple[N]], names: SizedList[N, str]) -> None: ...

    def test_shares_a_size_with_an_array(self) -> None:
        self.label(zeros(2), SizedList(["a", "b"]))
        with pytest.raises(SizeError, match=r"parameter `names`.*expected 2.*got 1"):
            self.label(zeros(2), SizedList(["a"]))

    def test_plain_builtin(self) -> None:
        names: Any = ["a", "b"]
        self.label(zeros(2), names)
        assert type(names) is list
        with pytest.raises(SizeError):
            self.label(zeros(3), names)  # type: ignore[arg-type]

    def test_items_are_checked(self) -> None:
        names: Any = SizedList(["a", 1])
        with pytest.raises(ItemError) as info:
            self.label(zeros(2), names)
        assert info.value.__notes__ == ["In label(...), parameter `names`"]

    @pytest.mark.stricter("The checker refuses a str for a list")
    def test_other_values_are_left_alone(self) -> None:
        names: Any = "ab"
        self.label(zeros(3), names)

    @pytest.mark.parametrize(
        ("annotation", "good", "bad"),
        [
            (C.SizedTuple[N, int], (1, 2), (1,)),
            (C.SizedDict[N, str, int], {"a": 1, "b": 2}, {"a": 1}),
            (C.SizedSet[N, int], {1, 2}, {1}),
            (C.SizedDeque[N, int], deque([1, 2]), deque([1])),
            (C.SizedFrozenDict[N, str, int], {"a": 1, "b": 2}, {"a": 1}),
            (C.SizedList[N, int] | None, [1, 2], [1]),
        ],
        ids=str,
    )
    def test_every_container(self, annotation: Any, good: Any, bad: Any) -> None:
        def f(a: TypedNDArray[tuple[N]], b: Any) -> None: ...

        f.__annotations__["b"] = annotation
        f = enforce_types(f)
        f(zeros(2), good)
        with pytest.raises(SizeError):
            f(zeros(2), bad)

    def test_fixed_length(self) -> None:
        @enforce_types
        def f(xs: SizedTuple[Literal[2], int]) -> None: ...

        f(SizedTuple((1, 2)))
        with pytest.raises(LengthError):
            f(SizedTuple((1,)))

    def test_dataclass(self) -> None:
        @enforce_types
        def f(batch: Batch[N], weights: TypedNDArray[tuple[N]]) -> None: ...

        batch = Batch(zeros(4, 2), zeros(4))
        f(batch, zeros(4))
        with pytest.raises(DimensionError):
            f(batch, zeros(5))

    def test_return_value(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]], size: int) -> SizedList[N, int]:
            return SizedList(range(size))

        f(zeros(3), 3)
        with pytest.raises(SizeError, match="return value"):
            f(zeros(3), 4)

    def test_scoped_validate_length_off(self) -> None:
        with SizedListOptions.scoped(validate_length=False):
            self.label(zeros(2), SizedList(["a"]))
        with SizedListOptions.scoped(validate=False):
            self.label(zeros(2), SizedList(["a"]))

    def test_other_generic_classes_are_not_validated(self) -> None:
        class Box(RuntimeGeneric[N]):
            def __runtime_generic_validate__(self, alias: Any) -> None:
                raise AssertionError

        @enforce_types
        def f(box: Box[N]) -> None: ...

        f(Box())


class TestInstance:
    """Only the ``self`` of a method keeps sizes between calls, for its class TypeVars."""

    class Space(Generic[N]):
        @enforce_types
        def add(self, a: TypedNDArray[tuple[N]]) -> None: ...

        @enforce_types
        def other(self, a: TypedNDArray[tuple[M]]) -> None: ...

    def test_keeps_sizes(self) -> None:
        first: Any = self.Space()
        second: Any = self.Space()
        first.add(zeros(3))
        second.add(zeros(4))
        first.other(zeros(4))
        first.other(zeros(5))
        with pytest.raises(DimensionError, match="class-level"):
            first.add(zeros(4))
        with ThreadPoolExecutor(1) as pool, pytest.raises(DimensionError):
            pool.submit(first.add, zeros(4)).result()

    def test_without_weak_references(self) -> None:
        class Slotted(Generic[N]):
            __slots__ = ()

            @enforce_types
            def add(
                self, a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]
            ) -> None: ...

        slotted: Any = Slotted()
        slotted.add(zeros(3), zeros(3))
        slotted.add(zeros(4), zeros(4))  # Nothing is kept
        with pytest.raises(DimensionError):
            slotted.add(zeros(3), zeros(4))

    def test_first_argument_of_a_function(self) -> None:
        @enforce_types
        def f(batch: Batch[M], other: TypedNDArray[tuple[N]]) -> None: ...

        batch = Batch(zeros(4, 2), zeros(4))
        f(batch, zeros(5))  # The N here isn't the N of the Batch class
        f(batch, zeros(6))

    def test_annotated_self(self) -> None:
        class Annotated(RuntimeGeneric[N]):
            @enforce_types
            def f(self: "Any", a: TypedNDArray[tuple[N]]) -> None: ...

        instance = Annotated[int]()
        instance.f(zeros(3))
        with pytest.raises(DimensionError):
            instance.f(zeros(4))


class TestComputedSizes:
    """Sizes computed from TypeVars are checked once those are bound."""

    def test_return_value(self) -> None:
        @enforce_types
        def pad(
            a: TypedNDArray[tuple[N]], size: int
        ) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
            return zeros(size)

        assert pad(zeros(3), 4).shape == (4,)
        with pytest.raises(
            DimensionError, match=r"return value dimension 0.*expected 4, got 9"
        ):
            pad(zeros(3), 9)

    def test_parameters_in_any_order(self) -> None:
        @enforce_types
        def f(
            edges: TypedNDArray[tuple[Add[N, Literal[1]]]],
            counts: TypedNDArray[tuple[N]],
        ) -> None: ...

        f(zeros(4), zeros(3))
        with pytest.raises(DimensionError, match="parameter `edges`"):
            f(zeros(3), zeros(3))

    def test_two_typevars(self) -> None:
        @enforce_types
        def flatten(
            a: TypedNDArray[tuple[M, N]], size: int
        ) -> TypedNDArray[tuple[Mul[M, N]]]:
            return zeros(size)

        flatten(zeros(2, 3), 6)
        with pytest.raises(DimensionError):
            flatten(zeros(2, 3), 5)

    def test_unbound_typevar(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[Add[N, Literal[1]]]]) -> None: ...

        f(zeros(9))

    def test_limits(self) -> None:
        @enforce_types
        def head(
            a: TypedNDArray[tuple[N]], size: int
        ) -> TypedNDArray[tuple[AtMost[N]]]:
            return zeros(size)

        head(zeros(3), 2)
        with pytest.raises(DimensionError, match="expected at most 3, got 4"):
            head(zeros(3), 4)

    def test_container(self) -> None:
        @enforce_types
        def f(
            a: TypedNDArray[tuple[N]], xs: SizedList[Add[N, Literal[1]], int]
        ) -> None: ...

        f(zeros(2), SizedList([1, 2, 3]))
        with pytest.raises(SizeError, match="expected 3, got 2"):
            f(zeros(2), SizedList([1, 2]))

    def test_class_level_typevar(self) -> None:
        class Padder(RuntimeGeneric[N]):
            @enforce_types
            def fit(self, a: TypedNDArray[tuple[N]]) -> None: ...

            @enforce_types
            def pad(self, size: int) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
                return zeros(size)

        padder = Padder[int]()
        padder.fit(zeros(3))
        padder.pad(4)
        with pytest.raises(DimensionError):
            padder.pad(5)

    def test_array_made_in_the_function(self) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]], size: int) -> None:
            TypedNDArray[tuple[Add[N, Literal[1]]]](np.zeros(size))

        f(zeros(3), 4)
        with pytest.raises(DimensionError, match="expected 4, got 5"):
            f(zeros(3), 5)

    def test_within_one_array(self) -> None:
        Array: Any = TypedNDArray[tuple[N, Add[N, Literal[1]]]]  # type: ignore[valid-type]
        Array(np.zeros((3, 4)))
        with pytest.raises(DimensionError, match="Dimension 1: expected 4, got 3"):
            Array(np.zeros((3, 3)))


class TestSignatures:
    def test_annotations_are_read_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @enforce_types
        def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

        f(zeros(3), zeros(3))

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("read again")

        monkeypatch.setattr(typing, "get_type_hints", fail)
        monkeypatch.setattr(_binding, "read_annotations", fail)
        monkeypatch.setattr(inspect, "signature", fail)
        f(zeros(4), zeros(4))
        with pytest.raises(DimensionError):
            f(zeros(3), zeros(4))

    def test_forward_reference_defined_later(self) -> None:
        namespace: dict[str, Any] = {"enforce_types": enforce_types}
        exec("@enforce_types\ndef f(a: 'Later'): ...", namespace)
        with pytest.raises(NameError):
            namespace["f"](zeros(3))
        namespace["Later"] = TypedNDArray[tuple[Literal[3]]]
        namespace["f"](zeros(3))
        with pytest.raises(DimensionError):
            namespace["f"](zeros(4))

    def test_defaults_are_checked(self) -> None:
        @enforce_types
        def f(
            a: TypedNDArray[tuple[N]], *, b: TypedNDArray[tuple[N]] = zeros(3)
        ) -> None: ...

        f(zeros(3))
        with pytest.raises(DimensionError):
            f(zeros(4))

    def test_variadic_parameters_are_not_one_container(self) -> None:
        @enforce_types
        def f(
            *args: SizedTuple[Literal[1], str], **kwargs: SizedTuple[Literal[1], str]
        ) -> tuple[int, int]:
            return len(args), len(kwargs)

        a: Any = SizedTuple(("a",))
        assert f(a, a, b=a) == (2, 1)

    def test_wrong_arguments(self) -> None:
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            add(zeros(3))  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="takes 2 positional arguments"):
            add(zeros(3), zeros(3), zeros(3))  # type: ignore[call-arg]


def test_annotations_first_read_inside_a_constructor() -> None:
    """The sizes of the object must not end up in them."""

    class Curve(RuntimeGeneric[N]):
        def __init__(self, a: Any) -> None:
            self.fit(a)

        @enforce_types
        def fit(self, a: "TypedNDArray[tuple[N]]") -> None: ...

    curve: Any = Curve
    curve[Literal[3]](np.ones(3))
    curve[Literal[4]](np.ones(4))
    curve(np.ones(5))


class TestTuples:
    """Arrays and containers in a tuple are checked like single ones."""

    def test_return_value(self) -> None:
        @enforce_types
        def split(
            a: TypedNDArray[tuple[M, N]], m: int, n: int
        ) -> tuple[TypedNDArray[tuple[M]], TypedNDArray[tuple[N]]]:
            return zeros(m), zeros(n)

        split(zeros(2, 3), 2, 3)
        with pytest.raises(DimensionError, match="return value item 1 dimension 0"):
            split(zeros(2, 3), 2, 2)

    def test_items_share_new_sizes(self) -> None:
        @enforce_types  # type: ignore[arg-type]
        def f(m: int, n: int) -> tuple[TypedNDArray[tuple[N]], SizedList[N, int]]:
            return zeros(m), SizedList(range(n))

        f(2, 2)
        with pytest.raises(SizeError):
            f(2, 3)

    def test_other_items_are_left_alone(self) -> None:
        @enforce_types
        def f(size: int) -> tuple[str, TypedNDArray[tuple[Literal[2]]] | None]:
            return "a", zeros(size) if size else None

        f(0)
        f(2)
        with pytest.raises(DimensionError):
            f(3)

    def test_any_number_of_items(self) -> None:
        @enforce_types  # type: ignore[arg-type]
        def f(*sizes: int) -> tuple[TypedNDArray[tuple[N]], ...]:
            return tuple(zeros(size) for size in sizes)

        f()
        f(2, 2, 2)
        with pytest.raises(DimensionError, match="item 2"):
            f(2, 2, 3)

    @pytest.mark.stricter("The checker refuses a list for a tuple")
    def test_wrong_number_of_items(self) -> None:
        @enforce_types  # type: ignore[arg-type]
        def f(values: Any) -> tuple[TypedNDArray[tuple[N]], int]:
            return values

        with pytest.raises(LengthError, match="return value: expected 2 items, got 1"):
            f((zeros(2),))
        assert f([zeros(2)]) is not None  # Not a tuple, so not checked

    def test_nested_and_optional(self) -> None:
        type Pair = tuple[int, tuple[TypedNDArray[tuple[Literal[2]]], str]]

        @enforce_types
        def f(pair: Pair | None = None) -> None: ...

        f()
        f((1, (zeros(2), "a")))
        with pytest.raises(DimensionError, match="Dimension 0") as info:
            f((1, (zeros(3), "a")))
        assert info.value.__notes__ == ["In f(...), parameter `pair` item 1 item 0"]

    def test_array_or_tuple(self) -> None:
        @enforce_types
        def f(
            a: TypedNDArray[tuple[N]] | tuple[TypedNDArray[tuple[N]], int],
            b: TypedNDArray[tuple[N]],
        ) -> None: ...

        f(zeros(2), zeros(2))
        f((zeros(2), 1), zeros(2))
        for a in (zeros(2), (zeros(2), 1)):
            with pytest.raises(DimensionError):
                f(a, zeros(3))

    def test_tuples_of_varying_length_are_not_checked(self) -> None:
        @enforce_types
        def f(
            a: tuple[TypedNDArray[tuple[Literal[2]]], *tuple[int, ...]],
        ) -> None: ...

        f((zeros(2), 1, 2))


class TestVariadicParameters:
    def test_args(self) -> None:
        @enforce_types
        def f(first: TypedNDArray[tuple[N]], *rest: TypedNDArray[tuple[N]]) -> None: ...

        f(zeros(2))
        f(zeros(2), zeros(2), zeros(2))
        with pytest.raises(DimensionError, match=r"parameter `\*rest` item 1"):
            f(zeros(2), zeros(2), zeros(3))

    def test_kwargs(self) -> None:
        @enforce_types
        def f(
            first: TypedNDArray[tuple[N]],
            *,
            other: int = 0,
            **named: TypedNDArray[tuple[N]],
        ) -> None: ...

        f(first=zeros(2), other=1, a=zeros(2))
        with pytest.raises(DimensionError, match="parameter `b`"):
            f(zeros(2), a=zeros(2), b=zeros(3))

    def test_kwargs_named_like_a_positional_parameter(self) -> None:
        @enforce_types
        def f(a: str, /, **named: TypedNDArray[tuple[Literal[2]]]) -> None: ...

        f("a", a=zeros(2))
        with pytest.raises(DimensionError):
            f("a", a=zeros(3))

    def test_containers(self) -> None:
        @enforce_types
        def f(*args: SizedTuple[Literal[1], str]) -> None: ...

        good: Any = SizedTuple(("a",))
        bad: Any = SizedTuple(("a", "b"))
        f(good, good)
        with pytest.raises(LengthError):
            f(good, bad)

    def test_unpacked_annotation(self) -> None:
        @enforce_types
        def f(*args: *tuple[TypedNDArray[tuple[N]], int]) -> None: ...

        f(zeros(2), 1)


class TestAsync:
    @staticmethod
    @enforce_types
    async def grow(a: TypedNDArray[tuple[N]], by: int) -> TypedNDArray[tuple[N]]:
        await asyncio.sleep(0)
        TypedNDArray[tuple[N]](np.zeros(a.shape[0]))  # N is still bound here
        return zeros(a.shape[0] + by)

    def test_return_value(self) -> None:
        assert asyncio.run(self.grow(zeros(3), 0)).shape == (3,)
        with pytest.raises(DimensionError, match="return value"):
            asyncio.run(self.grow(zeros(3), 1))

    def test_sizes_hold_in_the_function(self) -> None:
        @enforce_types
        async def f(a: TypedNDArray[tuple[N]]) -> None:
            await asyncio.sleep(0)
            TypedNDArray[tuple[N]](np.zeros(9))

        with pytest.raises(DimensionError, match="expected 3, got 9"):
            asyncio.run(f(zeros(3)))

    def test_concurrent_calls_have_their_own_sizes(self) -> None:
        async def main() -> list[int]:
            arrays = await asyncio.gather(
                *(self.grow(zeros(n), 0) for n in range(1, 5))
            )
            return [len(array) for array in arrays]

        assert asyncio.run(main()) == [1, 2, 3, 4]

    def test_parameters(self) -> None:
        @enforce_types
        async def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

        with pytest.raises(DimensionError):
            asyncio.run(f(zeros(3), zeros(4)))

    def test_stays_a_coroutine_function(self) -> None:
        assert inspect.iscoroutinefunction(self.grow)

    def test_checks_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            assert asyncio.run(self.grow(zeros(3), 1)).shape == (4,)

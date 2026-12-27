"""
Enforce shapes tests
=======
What ``enforce_shapes`` checks, and when.
"""
# tests/test_enforce_shapes_1.py

from typing import Any, Literal, Optional

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    RuntimeOptions,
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

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)


def zeros(*shape: int) -> TypedNDArray[Any, Any]:
    return TypedNDArray(np.zeros(shape))


@enforce_shapes
def add(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> str:
    return "called"


@enforce_shapes
def grow(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
    return zeros(a.shape[0] + 1)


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
        @enforce_shapes
        def inner(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            return a

        @enforce_shapes
        def outer(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            assert inner(zeros(5)).shape == (5,)
            return a

        assert outer(zeros(3)).shape == (3,)

    def test_outer_sizes_hold_after_inner_call(self) -> None:
        @enforce_shapes
        def outer(a: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
            add(zeros(5), zeros(5))
            return zeros(5)

        with pytest.raises(DimensionError):
            outer(zeros(3))


class TestDType:
    @staticmethod
    @enforce_shapes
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
        @enforce_shapes
        def f(a: np.ndarray[tuple[N], np.dtype[np.int64]]) -> None: ...

        f(np.ones(3, np.int64))
        with pytest.raises(DTypeError):
            f(np.ones(3))  # type: ignore[arg-type]

    def test_scoped_validate_dtype_off(self) -> None:
        with NDArrayOptions.scoped(validate_dtype=False):
            self.halve(TypedNDArray(np.ones(3, np.int64)))  # type: ignore[arg-type]
            with pytest.raises(DimensionError):
                add(zeros(3), zeros(4))


class TestUnions:
    def test_optional_parameter(self) -> None:
        @enforce_shapes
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
        @enforce_shapes
        def f(a: Optional[np.ndarray[tuple[Literal[3]]]]) -> None: ...

        f(None)
        with pytest.raises(DimensionError):
            f(zeros(4))

    def test_optional_return_value(self) -> None:
        @enforce_shapes
        def f(
            a: TypedNDArray[tuple[N]], size: int | None
        ) -> TypedNDArray[tuple[N]] | None:
            return None if size is None else zeros(size)

        assert f(zeros(3), None) is None
        f(zeros(3), 3)
        with pytest.raises(DimensionError):
            f(zeros(3), 4)

    def test_union_with_another_type(self) -> None:
        @enforce_shapes
        def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]] | float) -> None: ...

        f(zeros(3), 1.0)
        f(zeros(3), np.float64(1.0))  # Has a shape too, but isn't an array
        with pytest.raises(DimensionError):
            f(zeros(3), zeros(4))
        with pytest.raises(DimensionError):
            f(zeros(3), np.zeros(4))  # type: ignore[arg-type]

    def test_union_of_arrays_is_not_checked(self) -> None:
        @enforce_shapes
        def f(a: TypedNDArray[tuple[N]] | TypedNDArray[tuple[M, N]]) -> None: ...

        f(zeros(3))
        f(zeros(2, 3))


class Model(RuntimeGeneric[N]):
    @enforce_shapes
    def add(self, a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

    @enforce_shapes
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

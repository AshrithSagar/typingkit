"""
Enforce shapes tests
=======
What ``enforce_shapes`` checks, and when.
"""
# tests/test_enforce_shapes_1.py

from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeOptions,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.numpy import (
    DimensionError,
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

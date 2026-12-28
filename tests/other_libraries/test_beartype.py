"""
beartype tests
=======
``TypedNDArray`` annotations in functions under ``@beartype`` itself.
Skipped if beartype isn't installed.
"""
# tests/other_libraries/test_beartype.py

from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

pytest.importorskip("beartype")

from beartype import beartype  # noqa: E402
from beartype.roar import BeartypeCallHintViolation  # noqa: E402

from typingkit.numpy import DimensionError, TypedNDArray, enforce_shapes  # noqa: E402

N = TypeVar("N", bound=int, default=int)
A = TypedNDArray


@pytest.mark.parametrize(
    "hint", [A, A[tuple[N]], A[tuple[Literal[3]], np.dtype[np.float64]]]
)
def test_array_annotations(hint: Any) -> None:
    @beartype
    def f(a: hint) -> None: ...

    f(TypedNDArray(np.zeros(3)))
    with pytest.raises(BeartypeCallHintViolation):
        f("a")


def test_with_enforce_shapes() -> None:
    @beartype
    @enforce_shapes
    def f(a: A[tuple[N]], b: A[tuple[N]]) -> None: ...

    f(TypedNDArray(np.zeros(3)), TypedNDArray(np.zeros(3)))
    with pytest.raises(DimensionError):
        f(TypedNDArray(np.zeros(3)), TypedNDArray(np.zeros(4)))

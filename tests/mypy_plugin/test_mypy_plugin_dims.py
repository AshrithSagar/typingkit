"""
Static checks of ``typingkit.numpy.dims``, for running mypy with the plugin on.

An unused ``type: ignore`` is an error here, so each one asserts that mypy complains.
"""
# tests/mypy_plugin/test_mypy_plugin_dims.py

# mypy: warn-unused-ignores

from typing import Any, Literal, assert_type

import numpy as np
from typing_extensions import TypeVar

from typingkit.numpy import TypedNDArray
from typingkit.numpy.dims import Add, MinusOne, Mul, PlusOne, Sub

N = TypeVar("N", bound=int, default=int)

type Array[D: int] = TypedNDArray[tuple[D], np.dtype[Any]]


def three(x: Array[Literal[3]]) -> None: ...
def summed(x: Array[Add[Literal[1], Literal[2]]]) -> None: ...


def check(
    a3: Array[Literal[3]],
    a4: Array[Literal[4]],
    s: Array[Add[Literal[1], Literal[2]]],
    nested: Array[Sub[Mul[Literal[2], Literal[4]], Literal[5]]],
    plus: Array[PlusOne[Literal[2]]],
    minus: Array[MinusOne[Literal[4]]],
) -> None:
    summed(a3)
    summed(a4)  # type: ignore[arg-type]
    three(s)
    three(nested)
    three(plus)
    three(minus)


def symbolic(n: Array[N], m: Array[Add[N, Literal[1]]]) -> None:
    three(m)  # Unknown until N is bound, so not checked


def value(x: Add[Literal[1], Literal[2]]) -> None:
    assert_type(x, Literal[3])

"""
Current size tests
=======
"""
# tests/arrays/test_current_sizes.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, type-var, valid-type, var-annotated"

from typing import Any, Literal, TypeVarTuple

import numpy as np
from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric, RuntimeOptions, _quick, current_sizes
from typingkit.numpy import TypedNDArray, enforce_types
from typingkit.numpy.dims import Broadcast

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
Batch = TypeVarTuple("Batch")
A: Any = TypedNDArray


def unchecked() -> Any:
    return current_sizes()


@enforce_types
def without_sizes(x: int) -> Any:
    return current_sizes()


@enforce_types
def sizes_of(
    x: A[tuple[*Batch, N]],
    y: A[tuple[*Broadcast[*Batch]]],
    z: A[tuple[M]] | None = None,
) -> Any:
    return current_sizes(), unchecked(), without_sizes(1)


class Model(RuntimeGeneric[N]):
    @enforce_types
    def fit(self, x: A[tuple[M, N]]) -> Any:
        return current_sizes()

    @enforce_types
    def score(self) -> Any:
        return current_sizes()


def test_current_sizes() -> None:
    assert current_sizes() == {}
    model: Any = Model()
    # The same with and without the code that is written for a function
    for _ in range(_quick.CALLS_BEFORE + 2):
        sizes = {Batch: (8, 5), N: 3}
        assert sizes_of(np.ones((8, 5, 3)), np.ones(5)) == (sizes, sizes, {})
        with_m = sizes_of(np.ones((8, 5, 3)), np.ones(5), np.ones(4))
        assert with_m[0] == {**sizes, M: 4}
        assert model.fit(np.ones((2, 3))) == {M: 2, N: 3}
        assert model.score() == {N: 3}
    given: Any = Model[Literal[7]]
    assert given().score() == {N: 7}
    assert current_sizes() == {}
    with RuntimeOptions.scoped(validate=False):
        assert sizes_of(np.ones((8, 5, 3)), np.ones(5))[0] == {}

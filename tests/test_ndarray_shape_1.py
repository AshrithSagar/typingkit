"""
Array shape tests
=======
``ShapeSpec`` accepts shapes quickly, which has to agree with ``_validate_shape``.
"""
# tests/test_ndarray_shape_1.py

# pyright: reportPrivateUsage = false

from itertools import product
from typing import Any, Literal

import pytest
from typing_extensions import TypeVar

from typingkit.core import AtLeast, Between
from typingkit.numpy import ShapeError
from typingkit.numpy._typed.ndarray import ShapeSpec, _resolve_shape, _validate_shape
from typingkit.numpy.dims import Add

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

DIMS: list[Any] = [
    2,
    Literal[2],
    Literal[0, 2],
    int,
    Any,
    M,
    N,
    AtLeast[Literal[2]],  # type: ignore[misc]
    Between[Literal[1], Literal[2]],  # type: ignore[misc]
    Literal[1] | Literal[2],
    Add[Literal[1], Literal[1]],
    Add[N, Literal[1]],  # type: ignore[valid-type]
]
SPECS = [(), *product(DIMS, repeat=1), *product(DIMS, repeat=2)]
SPECS += [(dim, ...) for dim in DIMS] + [(N, M, N), (N, N, N), (N, 2, N)]
SHAPES = [shape for rank in range(4) for shape in product(range(4), repeat=rank)]


@pytest.mark.parametrize("dims", SPECS, ids=str)
def test_agrees_with_validate_shape(dims: tuple[Any, ...]) -> None:
    dims = _resolve_shape(dims)
    spec = ShapeSpec(dims)
    for shape in SHAPES:
        try:
            _validate_shape(dims, shape)
        except ShapeError as error:
            with pytest.raises(type(error)) as info:
                spec.validate(shape)
            assert str(info.value) == str(error)
        else:
            spec.validate(shape)

"""
Checks inside functions, at random
=======
Functions that check random values inside, against a simple model of which sizes are kept.
"""
# tests/stress/test_sizes_inside.py

# mypy: disable-error-code="misc, valid-type"

from collections.abc import Sequence
from random import Random
from typing import Any

import numpy as np
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    _quick,
    check_type,
    current_sizes,
    enforce_types,
    fits_type,
)
from typingkit.numpy import DimensionError, TypedNDArray

VARIABLES: Any = [TypeVar(name, bound=int) for name in "KLMN"]
OF_CLASS = VARIABLES[3]
A: Any = TypedNDArray

type Step = tuple[str, tuple[Any, ...], tuple[int, ...]]


def type_of(dims: Sequence[Any]) -> Any:
    return A[tuple[*dims]]


def bind(sizes: dict[Any, int], dims: Sequence[Any], shape: Sequence[int]) -> bool:
    """What a check has to do. Adds nothing if it doesn't fit."""
    new = dict(sizes)
    if any(new.setdefault(dim, size) != size for dim, size in zip(dims, shape)):
        return False
    sizes.update(new)
    return True


def random_step(random: Random, sizes: dict[Any, int]) -> Step:
    dims = tuple(random.choices(VARIABLES, k=random.randint(1, 3)))
    likely = {dim: sizes.get(dim, random.randint(1, 3)) for dim in dims}
    shape = [likely[dim] for dim in dims]
    if random.random() < 0.2:
        shape[random.randrange(len(shape))] = random.randint(1, 3)
    return random.choice(["check", "fits"]), dims, tuple(shape)


def make_functions(
    parameter: tuple[Any, ...], returns: tuple[Any, ...]
) -> tuple[Any, Any]:
    """A function and a method with that signature, which do the steps they are given."""

    @enforce_types
    def function(x: type_of(parameter), steps: Any, seen: Any, result: Any) -> type_of(  # pyright: ignore
        returns
    ):
        for kind, dims, shape in steps:
            value: Any = np.ones(shape)
            if kind == "fits":
                seen.append(fits_type(value, type_of(dims)))
            else:
                try:
                    check_type(value, type_of(dims))
                    seen.append(True)
                except DimensionError:
                    seen.append(False)
            seen.append(current_sizes())
        return result

    class Model(RuntimeGeneric[OF_CLASS]):
        @enforce_types
        def method(
            self,
            x: type_of(parameter),
            steps: Any,
            seen: Any,
            result: Any,  # pyright: ignore
        ) -> type_of(returns):  # pyright: ignore
            for kind, dims, shape in steps:
                value: Any = np.ones(shape)
                if kind == "fits":
                    seen.append(fits_type(value, type_of(dims)))
                else:
                    try:
                        check_type(value, type_of(dims))
                        seen.append(True)
                    except DimensionError:
                        seen.append(False)
                seen.append(current_sizes())
            return result

    return function, Model


@given(st.integers(0, 2**32))
def test_sizes_are_kept_as_in_a_model(seed: int) -> None:
    random = Random(seed)
    parameter, returns = (
        tuple(random.choices(VARIABLES, k=random.randint(1, 2))) for _ in range(2)
    )
    function, Model = make_functions(parameter, returns)
    model, of_instance = Model(), dict[Any, int]()
    for call in range(_quick.CALLS_BEFORE + 8):
        if call % 6 == 5:
            model, of_instance = Model(), {}
        for is_method in (False, True):
            sizes = dict(of_instance) if is_method else {}
            x = [sizes.get(dim, random.randint(1, 3)) for dim in parameter]
            fits_parameter = bind(sizes, parameter, x)
            known = dict(sizes)
            steps, expected = list[Step](), list[Any]()
            for _ in range(random.randint(0, 4)):
                _, dims, shape = step = random_step(random, known)
                steps.append(step)
                expected += [bind(known, dims, shape), dict(known)]
            result = [known.get(dim, random.randint(1, 3)) for dim in returns]
            if random.random() < 0.2:
                result[0] = random.randint(1, 3)
            seen = list[Any]()
            arguments = np.ones(x), steps, seen, np.ones(result)
            try:
                (model.method if is_method else function)(*arguments)
                is_accepted = True
            except DimensionError:
                is_accepted = False
            if not fits_parameter:
                assert not is_accepted and not seen
                continue
            assert seen == expected
            assert is_accepted == bind(known, returns, result)
            if is_method and OF_CLASS in known:
                of_instance = {OF_CLASS: known[OF_CLASS]}

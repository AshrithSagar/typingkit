"""
Tests for DimExpr
=======
Runtime evaluation of type-level dimension arithmetic.
"""
# tests/arrays/test_dims.py

# DimExprs are used as values here, which mypy rejects for the ones the plugin reduces
# mypy: disable-error-code="misc, valid-type"
# pyright: reportPrivateUsage = false

from typing import Any, Generic, Literal

import pytest
from typing_extensions import TypeVar

from typingkit.core._dimexpr import (
    Add,
    Arg1,
    Arg2,
    Cubed,
    FloorDiv,
    Log,
    Log2,
    Log10,
    MinusOne,
    Mul,
    Neg,
    PlusOne,
    Pow,
    Squared,
    Sub,
    _resolve_dim,
)
from typingkit.numpy._typed.helpers import EIGHT, FIVE, FOUR, ONE, THREE, TWO

N = TypeVar("N", bound=int, default=int)


class Diff3(Sub[Sub[Arg1, Arg2], Literal[3]]): ...


class SwappedSub(Sub[Arg2, Arg1], Generic[Arg1, Arg2]): ...


class TestEvaluation:
    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            (Neg[TWO], -2),
            (Add[FIVE, TWO], 7),
            (Mul[FIVE, TWO], 10),
            (FloorDiv[FIVE, TWO], 2),
            (Pow[FIVE, TWO], 25),
            (Log[EIGHT, TWO], 3),
            (Cubed[TWO], 8),
            # Defined by subclassing another expression
            (Sub[FIVE, TWO], 3),
            (PlusOne[FOUR], 5),
            (MinusOne[FOUR], 3),
            (Squared[THREE], 9),
            (Log2[EIGHT], 3),
            (Log10[Literal[1000]], 3),
            # Nested
            (Add[Mul[TWO, THREE], ONE], 7),
            (Sub[Mul[TWO, THREE], Sub[THREE, ONE]], 4),
            (MinusOne[MinusOne[FIVE]], 3),
            # User-defined
            (Diff3[EIGHT, ONE], 4),
            (SwappedSub[ONE, FIVE], 4),
            # Several allowed values, distributed as the mypy plugin does
            (Literal[3, 4], Literal[3, 4]),
            (Add[Literal[1, 2], THREE], Literal[4, 5]),
            (Add[Literal[1, 2], Literal[1, 2]], Literal[2, 3, 4]),
            (Sub[Literal[5, 6], ONE], Literal[4, 5]),
            (Mul[Literal[1, 2], Literal[0]], 0),
        ],
        ids=str,
    )
    def test_concrete(self, expr: Any, expected: Any) -> None:
        assert _resolve_dim(expr) == expected

    def test_symbolic_stays_unevaluated(self) -> None:
        resolved = _resolve_dim(Sub[N, TWO])
        assert not isinstance(resolved, int)
        assert resolved.__parameters__ == (N,)

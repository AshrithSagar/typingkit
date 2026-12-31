"""
Shape arithmetic
=======
Dimensions computed from others, such as ``Add[Literal[1], Literal[2]]``.

They are evaluated when an array is validated at runtime. Python's type system has no
integer arithmetic, so type checkers see ``Any`` for them, and leave those dimensions
unchecked instead of rejecting correct code. The experimental ``typingkit.mypy_plugin``
evaluates them in mypy.

To define an operator, subclass ``UnaryOp`` or ``BinaryOp`` and implement ``expr``:

    class Half(UnaryOp[Arg1]):
        @classmethod
        def expr(cls, args):
            return args[0] // 2
"""
# src/typingkit/numpy/dims.py

from typing import TYPE_CHECKING, Any

from typingkit.core._dimexpr import Arg1, Arg2, BinaryOp, DimExpr, UnaryOp
from typingkit.core._dims import Broadcast

__all__ = [
    "Add",
    "Arg1",
    "Arg2",
    "BinaryOp",
    "Broadcast",
    "Cubed",
    "DimExpr",
    "FloorDiv",
    "Log",
    "Log2",
    "Log10",
    "MinusOne",
    "Mul",
    "Neg",
    "PlusOne",
    "Pow",
    "Squared",
    "Sub",
    "UnaryOp",
]

if TYPE_CHECKING:
    type Neg[A] = Any
    type Add[A, B] = Any
    type Sub[A, B] = Any
    type Mul[A, B] = Any
    type FloorDiv[A, B] = Any
    type Pow[A, B] = Any
    type Log[A, B] = Any
    type Log2[A] = Any
    type Log10[A] = Any
    type PlusOne[A] = Any
    type MinusOne[A] = Any
    type Squared[A] = Any
    type Cubed[A] = Any
else:
    from typingkit.core._dimexpr import (
        Add,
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
    )

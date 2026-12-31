"""
DimExpr
=======
"""
# src/typingkit/core/_dimexpr.py

# pyright: reportPrivateUsage = false

import math
from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from typing import (
    Any,
    Generic,
    Literal,
    NoReturn,
    TypeVar,
    cast,
    get_args,
    get_origin,
    override,
)

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core._validators import LengthConstraint, length_constraint
from typingkit.core.generics import _substitute, unwrap_annotation
from typingkit.core.sizes import is_size_range

Arg1 = TypeVar("Arg1", bound=int)
Arg2 = TypeVar("Arg2", bound=int)

_LITERAL: Any = Literal  # For building Literals at runtime


## Base


class DimExpr(int):
    def __new__(cls, *args: Any) -> NoReturn:
        raise TypeError("Shape expressions cannot be instantiated")

    @classmethod
    def expr(cls, args: tuple[Any, ...], /) -> int:
        raise NotImplementedError


class UnaryOp(Generic[Arg1], DimExpr):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1], /) -> int:
        raise NotImplementedError


class BinaryOp(Generic[Arg1, Arg2], DimExpr):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        raise NotImplementedError


## Core operations


class Neg(UnaryOp[Arg1]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1], /) -> int:
        return -args[0]


class Add(BinaryOp[Arg1, Arg2]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        return args[0] + args[1]


class Mul(BinaryOp[Arg1, Arg2]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        return args[0] * args[1]


class FloorDiv(BinaryOp[Arg1, Arg2]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        if args[1] == 0:
            raise TypeError("Invalid dimension. Divided by zero.")
        return args[0] // args[1]


class Pow(BinaryOp[Arg1, Arg2]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        power: int = args[0] ** args[1]
        return power


## Additional operations

# TypeAliases and PEP-695 style TypeAliasTypes,
# don't currently work with the mypy_plugin


class Sub(Add[Arg1, Neg[Arg2]]): ...


class PlusOne(Add[Arg1, Literal[1]]): ...


class MinusOne(Sub[Arg1, Literal[1]]): ...


# Through Subclassing
class Squared(Mul[Arg1, Arg1]): ...


# Custom operations
# Can also directly define with a `expr`, with some custom logic, say
class Cubed(UnaryOp[Arg1]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1], /) -> int:
        return args[0] ** 3


class Log(BinaryOp[Arg1, Arg2]):
    @override
    @classmethod
    def expr(cls, args: tuple[Arg1, Arg2], /) -> int:
        x = math.log(args[0], args[1])
        xi = round(x)
        if math.isclose(x, xi, rel_tol=0, abs_tol=1e-12):
            return xi
        raise TypeError("Invalid dimension. Not an integer.")


class Log2(Log[Arg1, Literal[2]]): ...


class Log10(Log[Arg1, Literal[10]]): ...


## Evaluation


def _resolve_dim(tp: Any) -> Any:
    tp = unwrap_annotation(tp)

    # type[Any] / type[int] / EllipsisType / TypeVar
    if tp is Any or tp is int or tp is Ellipsis or isinstance(tp, TypeVar):
        return tp

    # A plain size, as in Shaped[2, 3]
    if isinstance(tp, int):
        return tp

    # AtLeast[...] / AtMost[...] / Between[...], checked against the actual size
    if is_size_range(tp):
        return tp

    origin = get_origin(tp)

    # Literal[N] -> N, Literal[M, N] -> unchanged, any of the values is allowed
    if origin is Literal:
        args = get_args(tp)
        return args[0] if len(args) == 1 else tp

    # X | Y -> any of them is allowed
    if is_union_origin(origin):
        dims = [_resolve_dim(arg) for arg in get_args(tp)]
        members = tuple(_LITERAL[d] if isinstance(d, int) else d for d in dims)
        return subscript_origin(origin, members)

    # DimExpr
    if origin and issubclass(origin, DimExpr):
        args = get_args(tp)

        # Case 1: class defines its own expr
        if "expr" in origin.__dict__:
            values = tuple(_resolve_dim(arg) for arg in args)
            choices = [
                get_args(v) if get_origin(v) is Literal else (v,) for v in values
            ]
            if not all(isinstance(c, int) for options in choices for c in options):
                return cast(Any, origin)[values]
            # Distribute over multi-valued Literals, as the mypy plugin does:
            # Add[Literal[1, 2], Literal[3]] -> Literal[4, 5]
            results = tuple(dict.fromkeys(origin.expr(c) for c in product(*choices)))
            return results[0] if len(results) == 1 else _LITERAL[results]

        # Case 2: subclassing
        if hasattr(origin, "__orig_bases__"):
            for base in getattr(origin, "__orig_bases__"):
                base_origin = get_origin(base)
                if base_origin and issubclass(base_origin, DimExpr):
                    base_args = get_args(base)

                    parameters = getattr(origin, "__parameters__", ())
                    param_map = dict(zip(parameters, args))
                    # Recursive, since args can nest: Sub is Add[Arg1, Neg[Arg2]]
                    substituted = tuple(_substitute(a, param_map) for a in base_args)

                    return _resolve_dim(cast(Any, base_origin)[substituted])

    raise TypeError(f"Cannot evaluate {tp}")


def is_computed(dim: Any) -> bool:
    """Whether ``dim`` depends on TypeVars, without being one: ``Add[N, Literal[1]]``."""
    return not isinstance(dim, TypeVar) and bool(getattr(dim, "__parameters__", ()))


def computed_constraint(dim: Any, sizes: Mapping[Any, Any]) -> LengthConstraint:
    """The sizes that ``dim`` allows, given those of its TypeVars. None if any."""
    known: list[tuple[Any, int]] = []
    for typevar in dim.__parameters__:
        size = sizes.get(typevar)
        if isinstance(size, int):  # Not those of a TypeVarTuple
            known.append((typevar, size))
    return _computed_constraint(dim, tuple(known))


@lru_cache(maxsize=4096)
def _computed_constraint(
    dim: Any, sizes: tuple[tuple[Any, int], ...]
) -> LengthConstraint:
    literals = {typevar: _LITERAL[size] for typevar, size in sizes}
    return length_constraint(_resolve_dim(_substitute(dim, literals)))

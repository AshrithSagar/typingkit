"""
Shapes of Pyrefly
=======
Pyrefly follows shapes in annotations of its own, such as ``np.ndarray[[N, 4 * M]]``, with
names from ``shape_extensions``. This replaces them by types that typingkit knows:

    np.ndarray[[N, 4 * M]]    np.ndarray[tuple[N, Mul[Literal[4], M]]]
    np.ndarray[[*S, N]]       np.ndarray[tuple[*S, N]], where S is a TypeVarTuple
    Int[N]                    N

Experimental, as those annotations are. This is an adapter, see ``core/_adapters.py``, and
only used with the setting ``static-type-checker = "pyrefly"``. It is imported after
``shape_extensions``, which a function needs for these annotations.
"""
# src/typingkit/_pyrefly.py

# pyright: reportPrivateUsage = false

import __future__

import sys
import typing
from collections.abc import Callable, Mapping
from importlib import import_module
from itertools import zip_longest
from types import FunctionType
from typing import (
    Annotated,
    Any,
    Literal,
    TypeVarTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
)
from weakref import WeakKeyDictionary

from typing_extensions import TypeVar

from typingkit._compat import subscript_origin
from typingkit.core._dimexpr import Add, FloorDiv, Mul, Pow, Sub
from typingkit.core._names import _names_in, _strings_of
from typingkit.core.generics import (
    _ALIAS_TYPES,
    _build_mapping,
    _substitute,
    replaced_bounds,
)

__all__ = ["is_used_in", "prepare", "replace"]

_LITERAL: Any = Literal
_ANY_SHAPE: Any = tuple[int, ...]
_OPERATORS: dict[str, Any] = {
    "+": Add,
    "-": Sub,
    "*": Mul,
    "//": FloorDiv,
    "**": Pow,
}

# What stands for a TypeVar of an IntTuple, which is the same in all annotations
_several: WeakKeyDictionary[Any, TypeVarTuple] = WeakKeyDictionary()
_single: WeakKeyDictionary[Any, TypeVar] = WeakKeyDictionary()


_shapes: Any = import_module("shape_extensions")
# All that is used of it, to find out at once if a version lacks one
_ = (
    _shapes.Elements,
    _shapes.Int,
    _shapes.IntTuple,
    _shapes.IntVar,
    _shapes.SymbolicArithExpr,
    _shapes.TypeVar,
)


def _is_bound_to(value: Any, bound: Any) -> bool:
    """Whether ``value`` is a TypeVar as in ``def f[N: bound]``."""
    # Not isinstance, which is true for the variables of shape_extensions too
    if cast(Any, type)(value) is not typing.TypeVar:
        return False
    try:
        return value.__bound__ is bound
    except Exception:  # Any, as Python only evaluates it here
        return False


# ── Before reading annotations ────────────────────────────────────────────────


def is_used_in(func: Any, names: dict[str, Any]) -> bool:
    if _symbols_for(func, names):
        return True
    if sys.version_info >= (3, 14):  # Else this would evaluate them
        return False
    annotations: dict[str, Any] = getattr(  # pyright: ignore[reportUnreachable]
        func, "__annotations__", {}
    )
    return any(replace(tp) is not tp for tp in annotations.values())


def prepare(func: Any, names: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    # For the TypeVars of def f[N: IntVar], which stand for a size
    replaced_bounds[_shapes.IntVar] = int
    symbols = _symbols_for(func, names)
    if not symbols:
        return func, names
    return _with_annotations_of(func), {**names, **symbols}


def _symbols_for(func: Any, names: Mapping[str, Any]) -> dict[str, Any]:
    """
    The names in the annotations of ``func`` that are for sizes, with what can be computed
    with: ``N * 2`` raises an error for a TypeVar, and is just ``N`` for an
    ``IntVar("N")``. ``names`` are those around it, before those of the _shapes.
    """
    if not isinstance(func, FunctionType):
        return {}
    around = {**func.__globals__, **names}
    found: dict[str, Any] = {}
    for name in _names_in(_strings_of(func)):
        value = around.get(name)
        if type(value) is _shapes.IntVar or _is_bound_to(value, _shapes.IntVar):
            found[name] = _shapes.IntVar[value]
        elif _is_bound_to(value, _shapes.IntTuple):
            found[name] = _shapes.Elements[value]
    return found


def _with_annotations_of(func: Any) -> Any:
    """
    A function with only the annotations of ``func``, to read them with the names from
    ``_symbols_for``. For one that has type parameters, Python puts those before any other
    names. They are strings if Python has yet to evaluate them, for the same reason.
    """
    if (
        sys.version_info >= (3, 14)
        and not func.__code__.co_flags & __future__.annotations.compiler_flag
    ):
        from annotationlib import Format, get_annotations

        annotations = get_annotations(func, format=Format.STRING)
    else:
        annotations = func.__annotations__

    def holder() -> None: ...

    copy = FunctionType(holder.__code__, func.__globals__, func.__name__)
    copy.__annotations__ = annotations
    copy.__module__ = func.__module__
    return copy


# ── After that ────────────────────────────────────────────────────────────────


def replace(tp: Any) -> Any:
    """``tp`` with the types of typingkit instead. The same object if there are none."""
    return _replace(tp, ())


def _replace(tp: Any, aliases: tuple[Any, ...]) -> Any:
    if isinstance(tp, _shapes.SymbolicArithExpr):
        return _size(tp)
    if type(tp) is _shapes.IntVar:
        # Not from a string, where it would be a SymbolicArithExpr. This may have been
        # N * 2, which is the same object as N, so nothing is known about the size
        return int
    if tp is _shapes.IntTuple:
        return _ANY_SHAPE
    origin = get_origin(tp)
    if isinstance(tp, _ALIAS_TYPES) or isinstance(origin, _ALIAS_TYPES):
        alias = origin or tp
        if alias in aliases:  # Contains itself
            return tp
        value = alias.__value__
        replaced = _replace(value, (*aliases, alias))
        args = tuple(_replace(arg, aliases) for arg in get_args(tp))
        if replaced is value and args == get_args(tp):
            return tp
        return _substitute(replaced, _arguments(alias.__type_params__, args))
    if origin is None or origin is Literal:
        return tp
    if origin is _shapes.Int:
        return _size(get_args(tp)[0])
    if origin is Annotated:
        inside = _replace(tp.__origin__, aliases)
        if inside is tp.__origin__:
            return tp
        return subscript_origin(Annotated, (inside, *tp.__metadata__))

    args = get_args(tp)
    if _is_array(origin) and args:
        new = (_shape(args[0], aliases), *(_replace(arg, aliases) for arg in args[1:]))
    else:
        new = tuple(_replace_argument(arg, aliases) for arg in args)
    if all(after is before for after, before in zip(new, args)):
        return tp
    return subscript_origin(origin, new)


def _arguments(params: tuple[Any, ...], args: tuple[Any, ...]) -> dict[Any, Any]:
    """What an alias has for its type parameters. Any size for those without."""
    if any(isinstance(param, TypeVarTuple) for param in params):
        return _build_mapping(params, args)[0]
    mapping: dict[Any, Any] = {}
    for param, arg in zip_longest(params, args[: len(params)]):
        if (several := _several_for(param)) is not None:
            shape = _ANY_SHAPE if arg is None else _shape(arg, ())
            fixed = get_origin(shape) is tuple and Ellipsis not in get_args(shape)
            mapping[several] = (
                get_args(shape) if fixed else (cast(Any, Unpack)[_ANY_SHAPE],)
            )
        elif arg is not None:
            mapping[param] = arg
        elif _is_bound_to(param, _shapes.IntVar):
            mapping[param] = int
    return mapping


def _replace_argument(arg: Any, aliases: tuple[Any, ...]) -> Any:
    if not isinstance(arg, list):  # As in Callable[[X], Y]
        return _replace(arg, aliases)
    types: list[Any] = arg  # pyright: ignore[reportUnknownVariableType]
    new = [_replace(tp, aliases) for tp in types]
    return new if any(a is not b for a, b in zip(new, types)) else types


def _is_array(origin: Any) -> bool:
    ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
    return ndarray is not None and isinstance(origin, type) and origin is ndarray


def _shape(shape: Any, aliases: tuple[Any, ...]) -> Any:
    if isinstance(shape, list):
        items: list[Any] = shape  # pyright: ignore[reportUnknownVariableType]
        dims = tuple(map(_size, items))
        return cast(Any, tuple)[dims]  # With no dimensions too, as in tuple[()]
    if (several := _several_for(shape)) is not None:
        return cast(Any, tuple)[cast(Any, Unpack)[several]]
    return _replace(shape, aliases)


def _size(dim: Any) -> Any:
    """What typingkit has for one item of a shape."""
    if isinstance(dim, int):
        return _LITERAL[int(dim)]
    if isinstance(dim, _shapes.SymbolicArithExpr):
        if dim.op != "var":
            return _OPERATORS[dim.op][tuple(map(_size, dim.args))]
        (inside,) = dim.args
        if type(inside) is _shapes.IntVar:
            return _once(_single, inside, _make_size)
        return _size(inside)
    if (several := _several_for(dim)) is not None:
        return cast(Any, Unpack)[several]
    return _replace(dim, ())


def _several_for(shape: Any) -> TypeVarTuple | None:
    """The TypeVarTuple for a variable that stands for a whole shape, if it is one."""
    while isinstance(shape, _shapes.Elements):
        shape = shape.shape
    is_whole = type(shape) is _shapes.TypeVar or _is_bound_to(shape, _shapes.IntTuple)
    return _once(_several, shape, TypeVarTuple) if is_whole else None


def _make_size(name: str) -> TypeVar:
    make = cast(Callable[..., TypeVar], TypeVar)
    return make(name, bound=int)


def _once[T](known: WeakKeyDictionary[Any, T], key: Any, make: Callable[[str], T]) -> T:
    found = known.get(key)
    if found is None:  # Another thread may have added it meanwhile
        found = known.setdefault(key, make(key.__name__))
    return found

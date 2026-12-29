"""
Dimensions of any number
=======
Parts of a shape that stand for any number of dimensions: ``*Batch`` for a TypeVarTuple,
and ``*tuple[int, ...]``.
"""
# src/typingkit/core/_dims.py

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TypeVarTuple, get_args, get_origin, override

from typing_extensions import TypeVar

from typingkit.core.generics import is_unpacked, packed, unwrap_annotation

type Size = int | tuple[int, ...]
"""What a TypeVar is bound to, or a TypeVarTuple, which has a size for each dimension."""

type Found = tuple[Any, Size, int | None]
"""What an annotation says, the actual size, and the index of the dimension, if one."""


@dataclass(frozen=True, slots=True)
class Repeated:
    """Any number of dimensions of the same kind, as in ``*tuple[int, ...]``."""

    dim: Any

    @override
    def __repr__(self) -> str:
        return f"*tuple[{getattr(self.dim, '__name__', self.dim)}, ...]"


def is_variadic(dim: Any) -> bool:
    """Whether ``dim`` stands for any number of dimensions."""
    return isinstance(dim, (TypeVarTuple, Repeated))


def is_variable(dim: Any) -> bool:
    """Whether ``dim`` is bound to what a value has."""
    return isinstance(dim, (TypeVar, TypeVarTuple))


def variables_in(dims: Iterable[Any]) -> Iterable[Any]:
    """The TypeVars and TypeVarTuples that ``dims`` consist of."""
    for dim in dims:
        dim = dim.dim if isinstance(dim, Repeated) else dim
        if is_variable(dim):
            yield dim


def flat_dims(dims: Iterable[Any]) -> tuple[Any, ...]:
    """
    ``dims`` with those in ``*tuple[M, N]`` one by one, a TypeVarTuple for ``*Batch``, and
    a ``Repeated`` for ``*tuple[int, ...]``. That is also what ``tuple[int, ...]`` is.
    """
    flat = tuple(_flatten(dims))
    if len(flat) == 2 and flat[1] is Ellipsis:
        return (Repeated(flat[0]),)
    variadic = [str(dim).lstrip("*") for dim in flat if is_variadic(dim)]
    if len(variadic) > 1:  # Several ways to divide a shape between them
        raise TypeError(
            "A shape can have only one part with any number of dimensions, got *"
            + " and *".join(variadic)
        )
    return flat


def map_dims(function: Callable[[Any], Any], dims: Iterable[Any]) -> tuple[Any, ...]:
    """The flat ``dims`` with ``function`` applied to each that is a single size."""
    return tuple(
        Repeated(function(dim.dim))
        if isinstance(dim, Repeated)
        else dim
        if isinstance(dim, TypeVarTuple)
        else function(dim)
        for dim in dims
    )


def _flatten(dims: Iterable[Any]) -> Iterable[Any]:
    for dim in dims:
        if not is_unpacked(dim):
            yield unwrap_annotation(dim)
            continue
        inner = unwrap_annotation(packed(dim))
        args = get_args(inner)
        if isinstance(inner, TypeVarTuple):
            yield inner
        elif inner is tuple:
            yield Repeated(Any)
        elif get_origin(inner) is not tuple:
            raise TypeError(f"{dim} has to be a tuple or a TypeVarTuple")
        elif len(args) == 2 and args[1] is Ellipsis:
            yield Repeated(unwrap_annotation(args[0]))
        else:
            yield from _flatten(args)


def sizes_by_argument(argument: Any, size: Size) -> Iterable[tuple[Any, Size]]:
    """What the type argument for a TypeVar or TypeVarTuple says, with the sizes for it."""
    if not isinstance(size, tuple):
        return ((argument, size),)
    found = match_dims(flat_dims(argument), size) or ()
    return ((dim, actual) for dim, actual, _ in found)


def match_dims(dims: tuple[Any, ...], shape: tuple[int, ...]) -> list[Found] | None:
    """
    Each of the flat ``dims``, with the size it has in ``shape``. None if there are too
    many or too few.
    """
    position = next((i for i, dim in enumerate(dims) if is_variadic(dim)), None)
    if position is None:
        if len(dims) != len(shape):
            return None
        return [(dim, size, i) for i, (dim, size) in enumerate(zip(dims, shape))]
    end = len(shape) - (len(dims) - position - 1)
    if end < position:
        return None
    variadic = dims[position]
    middle: list[Found] = (
        [(variadic.dim, shape[i], i) for i in range(position, end)]
        if isinstance(variadic, Repeated)
        else [(variadic, tuple(shape[position:end]), None)]
    )
    return [
        *((dims[i], shape[i], i) for i in range(position)),
        *middle,
        *((dim, shape[end + i], end + i) for i, dim in enumerate(dims[position + 1 :])),
    ]

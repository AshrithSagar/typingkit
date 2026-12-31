"""
Dimensions of any number
=======
Parts of a shape that stand for any number of dimensions, such as ``*Batch`` for a
TypeVarTuple and ``*tuple[int, ...]``, and those that can be broadcast.
"""
# src/typingkit/core/_dims.py

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import UnionType
from typing import (
    Any,
    Literal,
    NamedTuple,
    TypeVarTuple,
    cast,
    get_args,
    get_origin,
    override,
)

from typing_extensions import TypeVar

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.core.generics import is_unpacked, packed, unwrap_annotation

_ONE: Any = Literal[1]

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


type Broadcast[*Ts] = tuple[Any, ...]
"""
Dimensions that can be broadcast to those given, as in ``*Broadcast[*Batch]``: each may be
1 instead, and the first ones may be missing.

All that are for the same ``Batch`` have to fit together, and ``Batch`` is what they are
broadcast to. For a single dimension, use ``N | Literal[1]``.
"""


@dataclass(frozen=True, slots=True)
class Broadcasting:
    """The size of a TypeVar or 1, or sizes that can be broadcast to a TypeVarTuple."""

    variable: Any

    @override
    def __repr__(self) -> str:
        if isinstance(self.variable, TypeVarTuple):
            return f"*Broadcast[*{self.variable}]"
        return f"{self.variable} | 1"


@dataclass(frozen=True, slots=True)
class BroadcastTo:
    """``*Broadcast[...]``: any number of dimensions that can be broadcast to ``dims``."""

    dims: tuple[Any, ...]

    @override
    def __repr__(self) -> str:
        return f"*Broadcast[{', '.join(map(str, self.dims))}]"


class DTypeOf(NamedTuple):
    """
    Stands for the dtype that a TypeVar is bound to, which is kept along with the sizes. A
    tuple, so that it is hashed fast.
    """

    variable: Any

    @override
    def __str__(self) -> str:
        return f"dtype {self.variable}"


def is_variadic(dim: Any) -> bool:
    """Whether ``dim`` stands for any number of dimensions."""
    return isinstance(dim, (TypeVarTuple, Repeated, BroadcastTo))


def is_variable(dim: Any) -> bool:
    """Whether ``dim`` is bound to what a value has."""
    return isinstance(dim, (TypeVar, TypeVarTuple, DTypeOf))


def variables_in(dims: Iterable[Any]) -> Iterable[Any]:
    """The TypeVars and TypeVarTuples that ``dims`` consist of."""
    for dim in dims:
        if isinstance(dim, BroadcastTo):
            yield from variables_in(dim.dims)
        elif isinstance(dim, Broadcasting):
            yield dim.variable
        elif isinstance(dim, Repeated):
            yield from variables_in((dim.dim,))
        elif is_variable(dim):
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
        else BroadcastTo(map_dims(function, dim.dims))
        if isinstance(dim, BroadcastTo)
        else dim
        if isinstance(dim, (TypeVarTuple, Broadcasting))
        else function(dim)
        for dim in dims
    )


def _flatten(dims: Iterable[Any]) -> Iterable[Any]:
    for dim in dims:
        if not is_unpacked(dim):
            yield _single_dim(unwrap_annotation(dim))
            continue
        inner = packed(dim)
        if get_origin(inner) is Broadcast:
            to = flat_dims(get_args(inner))
            if any(map(is_variadic, to[1:])):
                raise TypeError(
                    f"Only the first in {BroadcastTo(to)} can vary in number"
                )
            yield BroadcastTo(to)
            continue
        inner = unwrap_annotation(inner)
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


def _single_dim(dim: Any) -> Any:
    """``dim``, or a ``Broadcasting`` for ``N | Literal[1]``."""
    if is_union_origin(get_origin(dim)):
        members = [unwrap_annotation(member) for member in get_args(dim)]
        variables = [member for member in members if isinstance(member, TypeVar)]
        if len(members) == 2 and len(variables) == 1 and _ONE in members:
            return Broadcasting(variables[0])
    return dim


def quick_dims(dims: tuple[Any, ...]) -> tuple[Any, ...]:
    """The flat ``dims``, with only the kinds of broadcasting that ``_quick`` knows."""
    quick: list[Any] = []
    for dim in dims:
        if not isinstance(dim, BroadcastTo):
            quick.append(dim)
        elif len(dim.dims) == 1 and isinstance(dim.dims[0], TypeVarTuple):
            quick.append(Broadcasting(dim.dims[0]))
        else:
            quick.extend(exact_dims(dim.dims))
    return tuple(quick)


def exact_dims(dims: tuple[Any, ...]) -> tuple[Any, ...]:
    """The flat ``dims`` for an array that needs no broadcasting."""
    exact: list[Any] = []
    for dim in dims:
        if isinstance(dim, BroadcastTo):
            exact.extend(exact_dims(dim.dims))
        else:
            exact.append(dim.variable if isinstance(dim, Broadcasting) else dim)
    return tuple(exact)


def broadcasts_to(size: Size, target: Size) -> bool:
    """Whether NumPy can broadcast ``size`` to ``target``."""
    if not isinstance(size, tuple) or not isinstance(target, tuple):
        return size == 1 or size == target
    extra = len(target) - len(size)
    if extra < 0:
        return False
    for own, other in zip(size, target[extra:]):  # A loop, as this is a hot path
        if own != 1 and own != other:
            return False
    return True


def broadcast(first: Size, second: Size) -> Size | None:
    """What NumPy broadcasts the two to. None if it can't."""
    if not isinstance(first, tuple) or not isinstance(second, tuple):
        return second if first == 1 else first if broadcasts_to(second, first) else None
    if len(first) < len(second):
        first, second = second, first
    extra = len(first) - len(second)
    sizes = list(first)
    for index, size in enumerate(second, extra):
        if sizes[index] == 1:
            sizes[index] = size
        elif size != 1 and size != sizes[index]:
            return None
    return tuple(sizes)


class CantBroadcast(Exception):
    """Sizes don't fit together. Says which one doesn't fit what."""

    def __init__(self, index: int, size: Size, reason: str) -> None:
        super().__init__(reason)
        self.index: int = index
        self.size: Size = size


def broadcast_all(sizes: Iterable[Size], known: Size | None) -> Size:
    """
    What ``sizes`` are broadcast to, which has to be ``known`` if there is one. Raises
    ``CantBroadcast``, with the index of the first that doesn't fit.
    """
    total: Size | None = None
    for index, size in enumerate(sizes):
        if known is not None:
            if not broadcasts_to(size, known):
                raise CantBroadcast(index, size, f"can't be broadcast to {known}")
            continue
        both = size if total is None else broadcast(total, size)
        if both is None:
            raise CantBroadcast(index, size, f"can't be broadcast with {total}")
        total = both
    result = total if known is None else known
    assert result is not None  # There is at least one
    return result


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
    if isinstance(variadic, BroadcastTo):
        broadcasting = _match_broadcast(variadic.dims, shape[position:end], position)
        if broadcasting is None:
            return None
        middle = broadcasting
    return [
        *((dims[i], shape[i], i) for i in range(position)),
        *middle,
        *((dim, shape[end + i], end + i) for i, dim in enumerate(dims[position + 1 :])),
    ]


def _match_broadcast(
    dims: tuple[Any, ...], shape: tuple[int, ...], start: int
) -> list[Found] | None:
    """The same for what can be broadcast to ``dims``, from the last to the first one."""
    found: list[Found] = []
    left: Any = tuple(shape)
    for dim in reversed(dims):
        if isinstance(dim, TypeVarTuple):
            found.append((Broadcasting(dim), left, None))
            left = ()
        elif isinstance(dim, Repeated):
            each = _or_one(dim.dim)
            found.extend((each, size, start + i) for i, size in enumerate(left))
            left = ()
        elif isinstance(dim, BroadcastTo):
            inner = _match_broadcast(dim.dims, left, start)
            if inner is None:
                return None
            found.extend(inner)
            left = ()
        elif left:
            found.append((_or_one(dim), left[-1], start + len(left) - 1))
            left = left[:-1]
    return None if left else found[::-1]


def _or_one(dim: Any) -> Any:
    """What allows ``dim`` as well as 1."""
    if isinstance(dim, TypeVar):
        return Broadcasting(dim)
    if isinstance(dim, Broadcasting) or dim is Any or dim is int:
        return dim
    one = cast(Any, Literal)[dim] if isinstance(dim, int) else dim
    return subscript_origin(UnionType, (one, _ONE))

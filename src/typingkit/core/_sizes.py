"""
Sizes in effect
=======
The sizes that TypeVars are bound to while a function under ``enforce_types`` runs, and
which TypeVars of a class are the same size as those of the classes it extends.
"""
# src/typingkit/core/_sizes.py

# pyright: reportPrivateUsage = false

from collections import deque
from collections.abc import Iterator, Mapping, MutableMapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Any, NamedTuple, TypeVarTuple, cast, get_args, get_origin, override

from typing_extensions import NoDefault

from typingkit.core._dims import DTypeOf, Size, flat_dims, is_variable, is_variadic
from typingkit.core._validators import (
    LengthConstraint,
    LengthError,
    describe_lengths,
    is_length_allowed,
    length_constraint,
)
from typingkit.core.generics import (
    _build_mapping,
    _declared_bases,
    alias_info,
    unwrap_annotation,
)

_NONE: Mapping[Any, Size] = MappingProxyType({})

method_sizes = ContextVar[Mapping[Any, Size]]("method_sizes", default=_NONE)
"""Those of the function's own TypeVars."""

class_sizes = ContextVar[Mapping[Any, Size]]("class_sizes", default=_NONE)
"""Those of the TypeVars of the class it is a method of."""


# ── What sizes may be ─────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class BatchConstraint:
    """The sizes that a TypeVarTuple allows: how many, and what each of them may be."""

    lengths: tuple[LengthConstraint, ...]


type SizeConstraint = LengthConstraint | BatchConstraint


def is_size_allowed(size: Size, allowed: SizeConstraint) -> bool:
    if isinstance(allowed, BatchConstraint):
        return (
            isinstance(size, tuple)
            and len(size) == len(allowed.lengths)
            and all(map(is_length_allowed, size, allowed.lengths))
        )
    return isinstance(size, tuple) or is_length_allowed(size, allowed)


def only_size(allowed: SizeConstraint) -> Size | None:
    """The one size that is allowed. None if there are others."""
    if isinstance(allowed, BatchConstraint):
        sizes = [only_size(lengths) for lengths in allowed.lengths]
        found = tuple(size for size in sizes if isinstance(size, int))
        return found if len(found) == len(sizes) else None
    if allowed is None or len(allowed) != 1:
        return None
    low, high = allowed[0]
    return low if low == high else None


def describe_sizes(
    allowed: BatchConstraint | tuple[tuple[int, int | None], ...],
) -> str:
    """Describe the allowed sizes, for an error message."""
    if not isinstance(allowed, BatchConstraint):
        return describe_lengths(allowed)
    size = only_size(allowed)
    if size is not None:
        return str(size)
    each = ["any" if n is None else describe_lengths(n) for n in allowed.lengths]
    return f"{len(each)} dimensions ({', '.join(each)})"


# ── Classes that extend others ────────────────────────────────────────────────


class ClassSizes(NamedTuple):
    """
    Where the instances of a class keep the sizes of TypeVars, as the classes that it
    extends may have others for the same size, or the same one for another size.
    """

    keys: Mapping[type, Mapping[Any, Any]]
    """
    For each generic class in it, the key of each of its TypeVars. That is the TypeVar of
    the class itself if it was passed on, as in ``class Child(Parent[N])``.
    """

    given: Mapping[Any, SizeConstraint]
    """The sizes that all instances may have, as in ``Parent[Literal[3]]``."""


@lru_cache(maxsize=1024)
def sizes_of_class(cls: type) -> ClassSizes:
    """Follow the TypeVars of ``cls`` through the classes that it extends."""
    own = {p: p for p in getattr(cls, "__parameters__", ()) if is_variable(p)}
    keys: dict[type, Mapping[Any, Any]] = {cls: own}
    given: dict[Any, SizeConstraint] = {}
    todo = deque([cls])
    while todo:
        current = todo.popleft()
        known = keys[current]
        for base in _declared_bases(current):
            origin: Any = get_origin(base) or base
            if origin in keys or not isinstance(origin, type):
                continue  # Such as NamedTuple, which is a function
            keys[origin] = found = dict[Any, Any]()
            todo.append(origin)
            parameters: tuple[Any, ...] = getattr(origin, "__parameters__", ())
            try:
                arguments, _ = _build_mapping(parameters, get_args(base))
            except TypeError:  # Not given all of them
                arguments = dict.fromkeys(parameters)
            for typevar, argument in arguments.items():
                if not is_variable(typevar):
                    continue
                if isinstance(typevar, TypeVarTuple):
                    if origin.__module__.startswith("typingkit."):
                        continue  # All that a class has, as in RuntimeGeneric[M, N]
                    dims = _batch_dims(argument)
                    if dims is not None and len(dims) == 1 and is_variable(dims[0]):
                        argument = dims[0]  # Passed on, as in Parent[*Batch]
                else:
                    argument = unwrap_annotation(argument)
                key = found[typevar] = (
                    known.get(argument) if is_variable(argument) else None
                ) or (origin, typevar)
                allowed = _allowed_sizes(argument)
                if allowed is not None:
                    given[key] = allowed
    return ClassSizes(keys, given)


def _batch_dims(argument: Any) -> tuple[Any, ...] | None:
    """The type arguments for a TypeVarTuple. None if they can't be those of a shape."""
    try:
        return flat_dims(argument)
    except TypeError:
        return None


def _allowed_sizes(argument: Any) -> SizeConstraint:
    """The sizes that a type argument allows. None if any, or if it isn't about sizes."""
    if isinstance(argument, tuple):  # For a TypeVarTuple
        dims = _batch_dims(cast(Any, argument))
        if dims is None or any(map(is_variadic, dims)):
            return None
        return BatchConstraint(tuple(map(_allowed_lengths, dims)))
    return _allowed_lengths(argument)


def _allowed_lengths(argument: Any) -> LengthConstraint:
    argument = unwrap_annotation(argument)
    if is_variable(argument):
        return None
    try:
        return length_constraint(argument)
    except (LengthError, TypeError):
        return None


def sizes_given_by(alias: Any, cls: type) -> Mapping[Any, SizeConstraint]:
    """
    The sizes that an instance of ``cls`` may have if it was made with ``alias``, such as
    ``Model[Literal[3]]``, by the same keys as those of ``cls``.
    """
    try:
        info = alias_info(alias)
        name = f"sizes of {id(cls)}"  # An alias of a class may be for a child of it
        known = info.prepared.get(name)
        if known is not None and known[0] is cls:
            found: Mapping[Any, SizeConstraint] = known[1]
            return found
        keys = sizes_of_class(cls).keys.get(info.origin, {})
        given = {
            key: allowed
            for typevar, key in keys.items()
            if (allowed := _allowed_sizes(info.mapping.get(typevar))) is not None
        }
    except (TypeError, NameError):  # Not an alias, or with names that aren't defined
        return {}
    info.prepared[name] = cls, given
    return given


@lru_cache(maxsize=1024)
def default_sizes(cls: type) -> Mapping[Any, SizeConstraint]:
    """The sizes that an instance may have if it was made without type arguments."""
    given: dict[Any, SizeConstraint] = {}
    for typevar in sizes_of_class(cls).keys[cls]:
        default = getattr(typevar, "__default__", NoDefault)
        if default is not NoDefault:
            allowed = _allowed_sizes(default)
            if allowed is not None:
                given[typevar] = allowed
    return given


def current_sizes() -> dict[Any, Size]:
    """
    The sizes that are known in a function with ``enforce_types`` while it runs, by TypeVar:

        @enforce_types
        def mean(x: TypedNDArray[tuple[*Batch, N]]) -> TypedNDArray[tuple[*Batch]]:
            print(current_sizes())  # Such as {Batch: (8, 5), ~N: 3}
            return TypedNDArray(x.mean(axis=-1))

    - A ``TypeVarTuple`` has a tuple of sizes
    - In a method, this includes the sizes of the instance
    - Empty outside of such a function, or if nothing is checked. A function without
      ``enforce_types`` sees the sizes of the one that calls it
    """
    found: dict[Any, Any] = {**class_sizes.get(), **method_sizes.get()}
    return {
        typevar: size
        for typevar, size in found.items()
        if size is not None and not isinstance(typevar, DTypeOf)
    }


class SizesOfBase(MutableMapping[Any, Size]):
    """The sizes of an instance, by the TypeVars of a class that its own one extends."""

    __slots__: tuple[str, ...] = ("_sizes", "_keys")

    def __init__(self, sizes: dict[Any, Size], keys: Mapping[Any, Any]) -> None:
        self._sizes: dict[Any, Size] = sizes
        self._keys: Mapping[Any, Any] = keys

    @override
    def __getitem__(self, typevar: Any) -> Size:
        return self._sizes[self._keys[typevar]]

    @override
    def __setitem__(self, typevar: Any, size: Size) -> None:
        self._sizes[self._keys[typevar]] = size

    @override
    def __delitem__(self, typevar: Any) -> None:
        del self._sizes[self._keys[typevar]]

    @override
    def __iter__(self) -> Iterator[Any]:
        return (t for t, key in self._keys.items() if key in self._sizes)

    @override
    def __len__(self) -> int:
        return sum(1 for _ in self)

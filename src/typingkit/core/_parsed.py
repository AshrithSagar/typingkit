"""
Annotations with sizes
=======
What typingkit checks itself is a ``Parsed``. The containers are read here, and other
modules register a reader for their own types, such as ``typingkit.numpy`` for arrays.
"""
# src/typingkit/core/_parsed.py

# pyright: reportPrivateUsage = false

import importlib
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import fields
from functools import lru_cache
from typing import (
    Any,
    ClassVar,
    NamedTuple,
    TypeVarTuple,
    get_args,
    get_origin,
    override,
)

from typing_extensions import NoDefault, TypeVar

from typingkit._compat import is_union_origin
from typingkit.core._container import (
    KnownItems,
    PairsContainer,
    _binding,
    checks_everything,
)
from typingkit.core._dimexpr import is_computed
from typingkit.core._dims import DTypeOf, Found, flat_dims, variables_in
from typingkit.core._matching import _LOOKED_INTO, check_is_type
from typingkit.core._validators import LengthConstraint, SizeError
from typingkit.core.dataclass import CheckedDataclass, _hints_of
from typingkit.core.generics import (
    RuntimeGeneric,
    _substitute,
    describes,
    get_runtime_args,
    is_specialised,
    mapping_from_alias,
    typevar_bound,
    unwrap_annotation,
)

type Scalars = tuple[Mapping[Any, Any], Callable[[Any], Any]]
"""
For the dtypes of arrays, what to bind a TypeVar to: those that are known, and a function
that finds it out for others. That gives None if it can't.
"""


class QuickShape(NamedTuple):
    """What an array has to be, if that is all there is to it. See ``_quick``."""

    types: Collection[type] | None
    """The classes it is mostly of. None if ``is_one`` says so."""
    dtype: Any
    """Has the dtype that was accepted before as ``seen``. None if it can be any."""
    dims: tuple[Any, ...]
    is_one: Callable[[type], bool] | None = None
    """Whether all objects of a class are such an array."""
    shape_of: Callable[[Any], Any] | None = None
    """Gives the shape of one, if that isn't just its ``shape``."""
    dtype_of: DTypeOf | None = None
    """What the dtype is bound to, if the annotation has a TypeVar for it."""
    scalars: Scalars = ({}, lambda _: None)
    """What to bind that to."""


class QuickContainer(NamedTuple):
    """What a container has to be, if that is all there is to it. See ``_quick``."""

    types: Collection[type]
    """The classes it is mostly of."""
    length: Any
    """What the annotation says, which may be a TypeVar."""
    allowed: LengthConstraint
    """The lengths that this can be."""
    known: KnownItems
    is_mapping: bool


class Parsed(ABC):
    """An annotation that typingkit checks itself, such as an array or a container."""

    size_error: ClassVar[type[Exception]]
    """What to raise if a size isn't the one that its TypeVar is bound to."""

    is_certain: bool = True
    """Whether ``dims`` are sizes for sure, rather than for what looks like a shape."""

    def __init__(self, annotation: Any) -> None:
        self.annotation: Any = annotation
        self.origin: Any = get_origin(annotation)

    typevars: Sequence[tuple[Any, Any]] = ()
    """
    Where the shape from ``shape_if_right`` has the size of each TypeVar: an index, or a
    slice for a TypeVarTuple.
    """

    def shape_if_right(self, value: Any) -> tuple[int, ...] | None:
        """
        The shape of ``value``, if ``check`` accepts it and only gives the sizes of
        ``typevars``. None if that isn't known quickly.
        """
        return None

    def quick_shape(self) -> QuickShape | None:
        """What to check, if that can be done quickly."""
        return None

    def quick_container(self) -> QuickContainer | None:
        """The same for a container."""
        return None

    def learn(self, value: Any) -> None:
        """Remember what ``quick_container`` needs of ``value``, which was accepted."""

    def error_for(self, dim: Any) -> type[Exception]:
        """What to raise if ``dim`` is bound to something else."""
        return self.size_error

    @property
    @abstractmethod
    def dims(self) -> tuple[Any, ...]:
        """The sizes in the annotation, evaluated as far as they can be without a value."""

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is of this type, whatever its sizes. To pick from a union."""
        return describes(self.origin, value)

    @abstractmethod
    def check(self, value: Any) -> Iterable[Found]:
        """
        Raise if ``value`` is wrong by itself. Else give its sizes, to compare with those
        of other values: what the annotation says, the actual size, and the index of the
        dimension if it has several. For a TypeVarTuple, the size is a tuple.

        There are none for something else than this type, which is up to type checkers.
        """


type Reader = Callable[[Any], Parsed | None]

# By name, so that reloading a module replaces its reader
_readers: dict[tuple[str, str], Reader] = {}


def register_reader(reader: Reader) -> None:
    """
    Have ``reader`` called with each annotation that isn't a container. It returns None
    for those that it doesn't know.
    """
    function: Any = reader
    _readers[function.__module__, function.__qualname__] = reader


def _parse(annotation: Any) -> Parsed | None:
    if _is_container(annotation):
        return _Container(annotation)
    parsed = _ask_readers(annotation)
    if parsed is None and _is_numpy_array(annotation):
        # Nothing has imported this yet, which registers the reader for arrays
        importlib.import_module("typingkit.numpy")
        parsed = _ask_readers(annotation)
    return parsed


def _ask_readers(annotation: Any) -> Parsed | None:
    # A list, as another thread may register one meanwhile, also without the GIL
    for reader in list(_readers.values()):
        if (parsed := reader(annotation)) is not None:
            return parsed
    return None


def _is_numpy_array(annotation: Any) -> bool:
    """Whether ``annotation`` is ``np.ndarray[...]``, without importing NumPy."""
    ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
    return ndarray is not None and is_specialised(annotation, ndarray)


def _is_container(annotation: Any) -> bool:
    """Whether ``annotation`` is a ``Sized`` container or dataclass."""
    origin = get_origin(annotation)
    return (
        isinstance(origin, type)
        and issubclass(origin, RuntimeGeneric)
        and (
            origin._runtime_view_of_ is not None or issubclass(origin, CheckedDataclass)
        )
    )


class _Container(Parsed):
    """A ``Sized`` container or dataclass."""

    size_error: ClassVar[type[Exception]] = SizeError

    # Not made when reading the annotation either, see ``dims``
    annotation_without_defaults: Any = None

    @property
    @override
    def dims(self) -> tuple[Any, ...]:
        # Not when reading the annotation, as the fields of a dataclass may refer to
        # names defined later
        return _container_dims(self.annotation)

    known: KnownItems | None = None
    """The items accepted before, for ``quick_container``."""

    @override
    def quick_container(self) -> QuickContainer | None:
        # Others may do more when they are made, or have other options
        origin = self.origin
        if "__runtime_generic_quick_call__" not in vars(origin) or not (
            checks_everything(origin)
        ):
            return None
        (length,) = self.dims
        if is_computed(length):
            return None
        binding = _binding(self._annotation_for_checks())
        self.known = binding.known
        is_mapping = issubclass(origin, PairsContainer)
        builtin = dict if is_mapping else origin._runtime_view_of_
        types = frozenset({origin, builtin})
        return QuickContainer(types, length, binding.length, binding.known, is_mapping)

    @override
    def learn(self, value: Any) -> None:
        if self.known is not None:
            try:
                self._learn(self.origin.__runtime_generic_view__(value))
            except TypeError:  # Such as None
                pass

    def _learn(self, view: Any) -> None:
        if (
            self.known is not None
            and view.__runtime_generic_options__().validate_item_type
        ):
            self.known.learn(view._columns())

    def _annotation_for_checks(self) -> Any:
        if self.annotation_without_defaults is None:
            self.annotation_without_defaults = _without_defaults(self.annotation)
        return self.annotation_without_defaults

    @override
    def check(self, value: Any) -> Iterable[Found]:
        try:
            view = self.origin.__runtime_generic_view__(value)
        except TypeError:
            return ()
        options = view.__runtime_generic_options__()
        if not options.validate:
            return ()
        view.__runtime_generic_validate__(self._annotation_for_checks())
        self._learn(view)
        if not getattr(options, "validate_length", True):
            return ()
        sizes = view.__runtime_generic_sizes__(self.annotation)
        return ((dim, size, None) for dim, size in sizes)


def _without_defaults(annotation: Any) -> Any:
    """
    ``annotation`` with what its TypeVars can be, in place of those with a default. That
    is for a type without type arguments, but in a function they can be anything.
    """
    limits: dict[Any, Any] = {}
    for typevar in getattr(annotation, "__parameters__", ()):
        default = getattr(typevar, "__default__", NoDefault)
        if not isinstance(typevar, TypeVar) or default is NoDefault or default is Any:
            continue
        try:
            limits[typevar] = typevar_bound(typevar)
            check_is_type(limits[typevar])
        except (TypeError, NameError):  # In quotes, or defined later
            limits[typevar] = Any
    return _substitute(annotation, limits) if limits else annotation


def _container_dims(annotation: Any) -> tuple[Any, ...]:
    """The type arguments of a container or dataclass that are sizes."""
    if not is_specialised(annotation, CheckedDataclass):
        return (unwrap_annotation(get_runtime_args(annotation)[0]),)
    origin: Any = get_origin(annotation)
    return _arguments_for(annotation, _size_typevars(origin))


def _arguments_for(annotation: Any, typevars: set[Any]) -> tuple[Any, ...]:
    """The type arguments that ``annotation`` has for those ``typevars`` of its class."""
    arguments: dict[Any, Any] = mapping_from_alias(annotation, get_origin(annotation))
    found: list[Any] = []
    for typevar, argument in arguments.items():
        if typevar in typevars:
            is_several = isinstance(typevar, TypeVarTuple)
            found.extend(flat_dims(argument if is_several else (argument,)))
    return tuple(found)


def _size_typevars(cls: Any) -> set[Any]:
    """The TypeVars of a dataclass that are a size in one of its fields."""
    # Dataclasses may contain each other, or themselves with other type arguments. So
    # go over all of them until nothing is added.
    found: dict[Any, set[Any]] = {cls: set()}
    before, count = 0, 1
    while count != before:
        before = count
        for owner, sizes in tuple(found.items()):
            for member in _field_members(owner):
                if is_specialised(member, CheckedDataclass):
                    inner = found.setdefault(get_origin(member), set())
                    dims = _arguments_for(member, inner)
                else:
                    parsed = _parse(member)
                    dims = parsed.dims if parsed is not None else ()
                sizes.update(variables_in(dims))
        count = sum(1 + len(sizes) for sizes in found.values())
    return found[cls]


def _field_members(cls: Any) -> Iterable[Any]:
    """The types in the fields that may have sizes, also those inside of others."""
    hints = _hints_of(cls)
    todo, seen = [hints[field.name] for field in fields(cls)], list[Any]()
    while todo:
        tp = todo.pop()
        if any(tp is other for other in seen):  # Aliases may contain themselves
            continue
        seen.append(tp)
        tp = unwrap_annotation(tp)
        origin = get_origin(tp)
        if is_union_origin(origin) or origin in _LOOKED_INTO:
            todo.extend(get_args(tp))
        elif origin is not None:
            yield tp


@lru_cache(maxsize=1024)
def has_sizes(cls: type) -> bool:
    """Whether a dataclass has TypeVars that are the size of something in it."""
    return bool(_size_typevars(cls))

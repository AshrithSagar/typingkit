"""
CheckedDataclass
=======
Dataclasses whose fields share sizes.
"""
# src/typingkit/core/dataclass.py

# pyright: reportPrivateUsage = false

import sys
from collections.abc import Iterable, Iterator
from dataclasses import MISSING, fields, is_dataclass
from functools import lru_cache
from types import GenericAlias
from typing import (
    Annotated,
    Any,
    Final,
    Literal,
    TypeVarTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    override,
)

from typingkit._compat import subscript_origin
from typingkit.core._dims import (
    Broadcasting,
    CantBroadcast,
    Size,
    broadcast_all,
    is_variable,
    sizes_by_argument,
)
from typingkit.core._names import NamesAroundClass
from typingkit.core._validators import SizeError
from typingkit.core.generics import (
    RuntimeGeneric,
    _build_mapping,
    _declared_bases,
    _runtime_typevar_ctx,
    _substitute,
    alias_info,
    describes_generic,
    generic_member,
    mapping_from_alias,
)

__all__ = [
    "CheckedDataclass",
    "SizeError",
]

Ts = TypeVarTuple("Ts")

_LITERAL: Any = Literal  # For building Literals at runtime


class CheckedDataclass(RuntimeGeneric[Unpack[Ts]]):
    """
    The part of ``TypedDataclass`` that checks the fields with sizes. It is apart, as what
    checks the other fields needs it too.
    """

    _runtime_checks_bare_calls_: bool = False  # ``__post_init__`` does
    # For annotations of this class that are strings
    _names_around_: NamesAroundClass | None = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # With slots=True, @dataclass makes the class again, from its attributes
        if "_names_around_" not in vars(cls):
            cls._names_around_ = NamesAroundClass(cls)

    def __post_init__(self, *args: Any) -> None:
        if self.__runtime_generic_options__().validate:
            # The class's own TypeVars stay, to be bound to the sizes. So the arguments
            # of Batch[int](...) must not replace them here.
            token = _runtime_typevar_ctx.set({})
            try:
                self._check_own()
            finally:
                _runtime_typevar_ctx.reset(token)

    def _check_own(self) -> None:
        """Check the fields by what the class says, without type arguments."""
        self._check(_checked_fields(cast(Any, type(self))))

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        for name, annotation in _checked_fields(cast(Any, type(self))):
            if hasattr(self, name):
                yield getattr(self, name), _substitute(annotation, mapping)

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        self._check(_hashed_or_not(_checked_fields, type(self), alias))

    def _check(self, annotations: "_Fields", has_more_sizes: bool = False) -> None:
        """``has_more_sizes`` says that other fields are still to be checked."""
        checked = list(self._views(annotations))
        found, is_broadcast = self._bind_sizes(checked)
        sizes = tuple(
            (typevar, size)
            for typevar, size in found.items()
            # Those are only known once all fields are
            if not (has_more_sizes and typevar in is_broadcast)
        )
        for name, view, annotation in checked:
            try:
                view.__runtime_generic_validate__(
                    _hashed_or_not(_with_sizes, annotation, sizes)
                )
            except Exception as error:
                error.add_note(f"In field {name!r} of {type(self).__name__}")
                raise

    def _views(
        self, annotations: "_Fields"
    ) -> Iterator[tuple[str, RuntimeGeneric[Any], Any]]:
        """Yield the name, value and annotation of each field that has sizes."""
        for name, annotation in annotations:
            value = getattr(self, name, MISSING)
            if value is MISSING:  # Not in __init__, and not set yet
                continue
            annotation = generic_member(annotation, value)
            if annotation is None:
                continue
            try:
                origin: Any = get_origin(annotation)
                view = origin.__runtime_generic_view__(value)
            except TypeError as error:
                raise TypeError(f"Field {name!r} of {type(self).__name__}: {error}")
            yield name, view, annotation

    def _bind_sizes(
        self, checked: Iterable[tuple[str, RuntimeGeneric[Any], Any]]
    ) -> tuple[dict[Any, Size], set[Any]]:
        """
        The size of each TypeVar, which has to be the same in every field, and for which of
        them that is only what others are broadcast to.
        """
        bound = dict[Any, tuple[Size, str]]()
        broadcast = dict[Any, list[tuple[Size, str]]]()
        for name, view, annotation in checked:
            for dim, size in view.__runtime_generic_sizes__(annotation):
                if isinstance(dim, Broadcasting):
                    broadcast.setdefault(dim.variable, []).append((size, name))
                    continue
                if not is_variable(dim):
                    continue
                first, first_name = bound.setdefault(dim, (size, name))
                if first != size:
                    raise SizeError(
                        f"{type(self).__name__}: {dim.__name__} is {first} in"
                        + f" {first_name!r}, but {size} in {name!r}"
                    )
        sizes = {typevar: size for typevar, (size, _) in bound.items()}
        only_broadcast = broadcast.keys() - sizes.keys()
        for variable, found in broadcast.items():
            try:
                sizes[variable] = broadcast_all(
                    [size for size, _ in found], sizes.get(variable)
                )
            except CantBroadcast as error:
                raise SizeError(
                    f"{type(self).__name__}: {variable.__name__} is {error.size} in"
                    + f" {found[error.index][1]!r}, which {error}"
                ) from None
        return sizes, only_broadcast

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, Size]]:
        # For one inside another: its TypeVars, by what the outer one calls them
        cls: type = type(self)
        sizes, _ = self._bind_sizes(self._views(_checked_fields(cls)))
        for typevar, annotation in mapping_from_alias(alias, get_origin(alias)).items():
            if typevar in sizes:
                yield from sizes_by_argument(annotation, sizes[typevar])


type _Fields = tuple[tuple[str, Any], ...]


@lru_cache(maxsize=256)
def _checked_fields(cls: type[Any], alias: Any = None) -> _Fields:
    """
    The names and annotations of the fields that may have sizes. TypeVars are replaced
    by what ``alias`` binds them to. Without one, only those of the classes that ``cls``
    extends are, and its own stay.
    """
    if not is_dataclass(cls):
        raise TypeError(
            f"{cls.__name__} is a TypedDataclass, so it needs the @dataclass decorator"
        )
    hints = _hints_of(cls, alias)
    return tuple(
        (field.name, hints[field.name])
        for field in fields(cls)
        if describes_generic(hints[field.name])
    )


def _hints_of(
    cls: type[Any], alias: Any = None, include_extras: bool = False
) -> dict[str, Any]:
    """
    Like ``get_type_hints``, but strings also find the names around the class that has
    them, and TypeVars are replaced by what they stand for, see ``_checked_fields``.
    """
    bindings = _bindings_by_class(cls, alias)
    hints: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        if is_dataclass(base):
            for name, hint in _own_hints(base, include_extras).items():
                hint, _ = split_final(hint)
                hints[name] = _substitute(hint, bindings.get(base, {}))
    return hints


def split_final(hint: Any) -> tuple[Any, bool]:
    """The type in ``Final[...]``, and whether it was one. ``Any`` if it doesn't say."""
    if hint is Final:
        return Any, True
    origin = get_origin(hint)
    if origin is Final:
        return get_args(hint)[0], True
    if origin is Annotated:
        inside, is_final = split_final(hint.__origin__)
        if is_final:
            return subscript_origin(Annotated, (inside, *hint.__metadata__)), True
    return hint, False


@lru_cache(maxsize=256)
def final_fields(cls: Any) -> frozenset[str]:
    """The fields that can only be set once."""
    found: dict[str, bool] = {}
    for base in reversed(cls.__mro__):
        if is_dataclass(base):
            for name, hint in _own_hints(base, False).items():
                found[name] = split_final(hint)[1]
    return frozenset(field.name for field in fields(cls) if found[field.name])


def _bindings_by_class(cls: Any, alias: Any) -> dict[Any, dict[Any, Any]]:
    """
    What the TypeVars of ``cls``, and those of each class it extends, stand for. By class,
    as they may use the same one for something else, as in ``class Child(Parent[list[T]])``.
    """
    found: dict[Any, dict[Any, Any]] = {}
    if alias is not None:
        info = alias_info(alias)  # May be of a class that this one extends
        parameters = getattr(info.origin, "__parameters__", ())
        _add_bindings(found, info.origin, {p: info.mapping[p] for p in parameters})
    _add_bindings(found, cls, {p: p for p in getattr(cls, "__parameters__", ())})
    return found


def _add_bindings(
    found: dict[Any, dict[Any, Any]], cls: Any, bindings: dict[Any, Any]
) -> None:
    if cls in found:
        return
    found[cls] = bindings
    for base in _declared_bases(cls):
        origin: Any = get_origin(base) or base
        parameters = getattr(origin, "__parameters__", ())
        inherited = {p: p for p in parameters}  # If they aren't given
        if arguments := get_args(base):
            try:
                inherited, _ = _build_mapping(
                    parameters, tuple(_substitute(arg, bindings) for arg in arguments)
                )
            except TypeError:
                pass
        _add_bindings(found, origin, inherited)


def _own_hints(cls: Any, include_extras: bool) -> dict[str, Any]:
    names: dict[str, Any] = getattr(sys.modules.get(cls.__module__), "__dict__", {})
    local: dict[str, Any] = {}
    attributes: dict[str, Any] = dict(cast(Any, vars(cls)))
    around: NamesAroundClass | None = attributes.get("_names_around_")
    if around is not None:
        local = around.get_for(cls)
        if around.module is not None:
            names = around.module
    # Before 3.14, a class without annotations has those of the one that it extends
    token = _runtime_typevar_ctx.set({})
    try:
        own = (
            cls.__annotations__
            if sys.version_info >= (3, 14)
            else attributes.get("__annotations__", {})
        )
        # Only a class may have a ClassVar
        holder = type("Holder", (), {"__annotations__": own})
        return get_type_hints(holder, names, local, include_extras=include_extras)
    finally:
        _runtime_typevar_ctx.reset(token)


@lru_cache(maxsize=1024)
def _with_sizes(annotation: Any, sizes: tuple[tuple[Any, Size], ...]) -> Any:
    """``annotation`` with TypeVars replaced by their sizes."""
    return _substitute(
        annotation,
        {
            typevar: tuple(_LITERAL[n] for n in size)
            if isinstance(size, tuple)
            else _LITERAL[size]
            for typevar, size in sizes
        },
    )


def _hashed_or_not(cached: Any, *args: Any) -> Any:
    """Call an ``lru_cache`` function, without the cache if ``args`` can't be hashed."""
    try:
        hash(args)
    except TypeError:
        return cached.__wrapped__(*args)
    return cached(*args)

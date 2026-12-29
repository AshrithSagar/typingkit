"""
SizedDataclass
=======
Dataclasses whose fields share sizes.
"""
# src/typingkit/core/dataclass.py

# pyright: reportPrivateUsage = false

import sys
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import MISSING, fields, is_dataclass
from functools import lru_cache
from types import GenericAlias
from typing import (
    Any,
    Literal,
    TypeVarTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    override,
)

from typing_extensions import TypeVar, deprecated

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
    "SizedDataclass",
    "SizeError",
]

Ts = TypeVarTuple("Ts")

_LITERAL: Any = Literal  # For building Literals at runtime


class CheckedDataclass(RuntimeGeneric[Unpack[Ts]]):
    """
    What ``TypedDataclass`` and the deprecated ``SizedDataclass`` share: the checks of the
    fields that have sizes.
    """

    _runtime_checks_bare_calls_: bool = False  # ``__post_init__`` does
    _checks_every_field_: bool = False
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

    def _check(self, annotations: "_Fields") -> None:
        checked = list(self._views(annotations))
        sizes = tuple(self._bind_sizes(checked).items())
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
    ) -> dict[TypeVar, int]:
        """The size of each TypeVar, which has to be the same in every field."""
        bound = dict[TypeVar, tuple[int, str]]()
        for name, view, annotation in checked:
            for dim, size in view.__runtime_generic_sizes__(annotation):
                if not isinstance(dim, TypeVar):
                    continue
                first, first_name = bound.setdefault(dim, (size, name))
                if first != size:
                    raise SizeError(
                        f"{type(self).__name__}: {dim.__name__} is {first} in"
                        + f" {first_name!r}, but {size} in {name!r}"
                    )
        return {typevar: size for typevar, (size, _) in bound.items()}

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, int]]:
        # For one inside another: its TypeVars, by what the outer one calls them
        cls: type = type(self)
        sizes = self._bind_sizes(self._views(_checked_fields(cls)))
        for typevar, annotation in mapping_from_alias(alias, get_origin(alias)).items():
            if typevar in sizes:
                yield annotation, sizes[typevar]


# In one string, as Mypy doesn't read others. Warns below, only once for each class
@deprecated(
    "SizedDataclass will be removed in 0.6.0. Use TypedDataclass instead, or TypedDataclass with checker=None for the closest behaviour.",
    category=None,
)
class SizedDataclass(CheckedDataclass[Unpack[Ts]]):
    """
    Deprecated: use ``TypedDataclass``, which checks every field. With ``checker=None``, it
    is the closest to this one.

    Base for dataclasses whose fields share sizes. Sizes that use the same TypeVar have
    to be equal:

        @dataclass(frozen=True)
        class Batch(SizedDataclass[N]):
            obs: TypedNDArray[tuple[N, Literal[2]]]
            act: TypedNDArray[tuple[N]]

        Batch(np.zeros((4, 2)), np.zeros(4))  # Passes, N is 4
        Batch(np.zeros((4, 2)), np.zeros(5))  # SizeError

    This needs no type arguments. With them, as in ``Batch[Literal[4]](...)``, the sizes
    are checked against those too.

    Fields annotated with an array, a ``Sized`` container, another one of these, or one of
    these or None, are checked, and may hold the plain array or builtin. Checks run when
    an instance is created, not when a field is set, so prefer ``frozen=True``. A
    ``__post_init__`` has to call ``super().__post_init__()``.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Not for those that extend one of these, nor for the one that slots=True makes
        is_direct = SizedDataclass in cls.__bases__  # pyright: ignore[reportDeprecated]
        if is_direct and "_names_around_" not in vars(cls):
            warnings.warn(
                cast(Any, cls).__deprecated__,
                DeprecationWarning,
                stacklevel=2,
            )
        super().__init_subclass__(**kwargs)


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
            f"{cls.__name__} is a "
            + ("TypedDataclass" if cls._checks_every_field_ else "SizedDataclass")
            + ", so it needs the @dataclass decorator"
        )
    hints = _hints_of(cls, alias)
    return tuple(
        (field.name, hints[field.name])
        for field in fields(cls)
        if describes_generic(hints[field.name])
    )


def _hints_of(cls: type[Any], alias: Any = None) -> dict[str, Any]:
    """
    Like ``get_type_hints``, but strings also find the names around the class that has
    them, and TypeVars are replaced by what they stand for, see ``_checked_fields``.
    """
    bindings = _bindings_by_class(cls, alias)
    hints: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        if is_dataclass(base):
            for name, hint in _own_hints(base).items():
                hints[name] = _substitute(hint, bindings.get(base, {}))
    return hints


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


def _own_hints(cls: Any) -> dict[str, Any]:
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
        return get_type_hints(holder, names, local)
    finally:
        _runtime_typevar_ctx.reset(token)


@lru_cache(maxsize=1024)
def _with_sizes(annotation: Any, sizes: tuple[tuple[TypeVar, int], ...]) -> Any:
    """``annotation`` with TypeVars replaced by their sizes."""
    return _substitute(annotation, {typevar: _LITERAL[n] for typevar, n in sizes})


def _hashed_or_not(cached: Any, *args: Any) -> Any:
    """Call an ``lru_cache`` function, without the cache if ``args`` can't be hashed."""
    try:
        hash(args)
    except TypeError:
        return cached.__wrapped__(*args)
    return cached(*args)

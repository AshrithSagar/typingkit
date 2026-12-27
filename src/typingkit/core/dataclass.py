"""
SizedDataclass
=======
Dataclasses whose fields share sizes.
"""
# src/typingkit/core/dataclass.py

# pyright: reportPrivateUsage = false

from collections.abc import Iterable, Iterator
from dataclasses import fields, is_dataclass
from functools import lru_cache
from types import GenericAlias
from typing import (
    Any,
    Literal,
    TypeVarTuple,
    Unpack,
    get_origin,
    override,
)

from typing_extensions import TypeVar

from typingkit.core._validators import SizeError
from typingkit.core.generics import (
    RuntimeGeneric,
    _collect_inherited_bindings,
    _runtime_typevar_ctx,
    _substitute,
    describes_generic,
    generic_member,
    mapping_from_alias,
    read_annotations,
)

__all__ = [
    "SizedDataclass",
    "SizeError",
]

Ts = TypeVarTuple("Ts")

_LITERAL: Any = Literal  # For building Literals at runtime
_OWN: Any = object()


class SizedDataclass(RuntimeGeneric[Unpack[Ts]]):
    """
    Base for dataclasses whose fields share sizes. Sizes that use the same TypeVar have
    to be equal::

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

    _runtime_checks_bare_calls_: bool = False  # ``__post_init__`` does

    def __post_init__(self, *args: Any) -> None:
        if self.__runtime_generic_options__().validate:
            cls: type = type(self)
            # The class's own TypeVars stay, to be bound to the sizes. So the arguments
            # of Batch[int](...) must not replace them here.
            token = _runtime_typevar_ctx.set({})
            try:
                self._check(_checked_fields(cls))
            finally:
                _runtime_typevar_ctx.reset(token)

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
            value = getattr(self, name)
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
        sizes = self._bind_sizes(self._views(_checked_fields(cls, None)))
        for typevar, annotation in mapping_from_alias(alias, get_origin(alias)).items():
            if typevar in sizes:
                yield annotation, sizes[typevar]


type _Fields = tuple[tuple[str, Any], ...]


@lru_cache(maxsize=256)
def _checked_fields(cls: type[Any], alias: Any = _OWN) -> _Fields:
    """
    The names and annotations of the fields that may have sizes. TypeVars are replaced
    by what ``alias`` binds them to, by default only those of the classes that ``cls``
    extends. With None they all stay.
    """
    if not is_dataclass(cls):
        raise TypeError(
            f"{cls.__name__} is a SizedDataclass, so it needs the @dataclass decorator"
        )
    if alias is _OWN:
        bindings = dict(_collect_inherited_bindings(cls, ()))
    else:
        bindings = {} if alias is None else mapping_from_alias(alias, cls)
    hints = read_annotations(cls)
    return tuple(
        (field.name, _substitute(hints[field.name], bindings))
        for field in fields(cls)
        if describes_generic(hints[field.name])
    )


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

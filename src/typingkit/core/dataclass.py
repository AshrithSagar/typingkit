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
    get_args,
    get_origin,
    get_type_hints,
    override,
)

from typing_extensions import TypeVar

from typingkit._compat import is_union_origin
from typingkit.core._validators import SizeError
from typingkit.core.generics import (
    RuntimeGeneric,
    _collect_inherited_bindings,
    _runtime_typevar_ctx,
    _substitute,
    mapping_from_alias,
)

__all__ = [
    "SizedDataclass",
    "SizeError",
]

Ts = TypeVarTuple("Ts")

_LITERAL: Any = Literal  # For building Literals at runtime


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

    def __post_init__(self, *args: Any) -> None:
        if self.__runtime_generic_options__().validate:
            cls: type = type(self)
            # The class's own TypeVars stay, to be bound to the sizes. So the arguments
            # of Batch[int](...) must not replace them here.
            token = _runtime_typevar_ctx.set({})
            try:
                self._check(dict(_collect_inherited_bindings(cls, ())))
            finally:
                _runtime_typevar_ctx.reset(token)

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        self._check(mapping_from_alias(alias, type(self)))

    def _check(self, bindings: dict[Any, Any]) -> None:
        checked = list(self._checked_fields(bindings))
        sizes = {
            typevar: _LITERAL[size]
            for typevar, size in self._bind_sizes(checked).items()
        }
        for name, view, annotation in checked:
            try:
                view.__runtime_generic_validate__(_substitute(annotation, sizes))
            except Exception as error:
                error.add_note(f"In field {name!r} of {type(self).__name__}")
                raise

    def _checked_fields(
        self, bindings: dict[Any, Any]
    ) -> Iterator[tuple[str, RuntimeGeneric[Any], Any]]:
        """Yield the name, value and annotation of each field that has sizes."""
        cls = type(self)
        if not is_dataclass(self):
            raise TypeError(
                f"{cls.__name__} is a SizedDataclass, so it needs the @dataclass decorator"
            )
        hints = _type_hints(cls)
        for field in fields(self):
            value = getattr(self, field.name)
            annotation = _generic_member(hints[field.name], value)
            if annotation is None:
                continue
            try:
                view = get_origin(annotation).__runtime_generic_view__(value)
            except TypeError as error:
                raise TypeError(f"Field {field.name!r} of {cls.__name__}: {error}")
            yield field.name, view, _substitute(annotation, bindings)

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
        sizes = self._bind_sizes(self._checked_fields({}))
        for typevar, annotation in mapping_from_alias(alias, get_origin(alias)).items():
            if typevar in sizes:
                yield annotation, sizes[typevar]


@lru_cache(maxsize=256)
def _type_hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _generic_member(annotation: Any, value: Any) -> Any | None:
    """``annotation`` if it is a ``RuntimeGeneric``, or the one in ``X | None``."""
    if is_union_origin(get_origin(annotation)):
        if value is None:
            return None
        members = [arg for arg in get_args(annotation) if _is_generic(arg)]
        return members[0] if len(members) == 1 else None
    return annotation if _is_generic(annotation) else None


def _is_generic(annotation: Any) -> bool:
    origin = get_origin(annotation)
    return isinstance(origin, type) and issubclass(origin, RuntimeGeneric)

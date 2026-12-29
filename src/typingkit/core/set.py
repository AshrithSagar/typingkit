"""
SizedSet and SizedFrozenSet
=======
Set subclasses with runtime element-type and length enforcement.
"""
# src/typingkit/core/set.py

from collections.abc import Collection, Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, override

from typing_extensions import TypeVar

from typingkit.core._container import (
    MutableContainer,
    MutableSizedOptions,
    SizedContainer,
    SizedOptions,
    quick_container,
)
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_members,
)
from typingkit.core.generics import RuntimeGeneric

__all__ = [
    "SizedSet",
    "SizedSetOptions",
    "SizedFrozenSet",
    "SizedFrozenSetOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedSetOptions(MutableSizedOptions):
    """Options of ``SizedSet``."""


@dataclass(frozen=True)
class SizedFrozenSetOptions(SizedOptions):
    """Options of ``SizedFrozenSet``."""


class _Members(SizedContainer):
    """Items without an order, so errors name the item, not its index."""

    @override
    def _check_items(
        self, items: Collection[Any], item_types: tuple[Any, ...], start: int = 0
    ) -> None:
        validate_members(items, item_types[0])


class SizedSet(
    _Members,
    MutableContainer,
    RuntimeGeneric[Length, Item],
    set[Item],
    options=SizedSetOptions(),
):
    """
    A ``set`` subclass with runtime element-type and optional length enforcement. The
    length is the number of distinct items:

        SizedSet[Literal[2], int]([1, 2, 2])  # Passes
    """

    _runtime_view_of_: type | None = set
    _item_typevars_: tuple[Any, ...] = (Item,)  # type: ignore[misc]
    __runtime_generic_quick_call__: Any = staticmethod(quick_container)

    if TYPE_CHECKING:  # Else ``len`` would call Python code

        @override
        def __len__(self) -> Length: ...

    @property
    def length(self) -> Length:
        return self.__len__()

    # ── Changes ───────────────────────────────────────────────────────────────

    def _become(self, result: set[Any]) -> None:
        """Change into ``result``, after checking it."""
        self._check_change(len(result), result.difference(self))
        super().intersection_update(result)
        super().update(result)

    @override
    def add(self, element: Item, /) -> None:
        if element not in self:
            self._check_change(len(self) + 1, (element,))
            super().add(element)

    @override
    def discard(self, element: object, /) -> None:
        if element in self:
            self._check_change(len(self) - 1)
            super().discard(element)

    @override
    def remove(self, element: Item, /) -> None:
        if element in self:  # Otherwise let it raise the usual KeyError
            self._check_change(len(self) - 1)
        super().remove(element)

    @override
    def pop(self) -> Item:
        if len(self):  # Otherwise let it raise the usual KeyError
            self._check_change(len(self) - 1)
        return super().pop()

    @override
    def clear(self) -> None:
        self._check_change(0)
        super().clear()

    @override
    def update(self, *s: Iterable[Any]) -> None:
        self._become(set[Any](self).union(*s))

    @override
    def intersection_update(self, *s: Iterable[Any]) -> None:
        self._become(set[Any](self).intersection(*s))

    @override
    def difference_update(self, *s: Iterable[Any]) -> None:
        self._become(set[Any](self).difference(*s))

    @override
    def symmetric_difference_update(self, s: Iterable[Any], /) -> None:
        self._become(set[Any](self).symmetric_difference(s))

    @override
    def __ior__(self, value: AbstractSet[Any], /) -> Self:  # type: ignore[override, misc]
        self._become(set(set[Any](self) | value))
        return self

    @override
    def __iand__(self, value: AbstractSet[Any], /) -> Self:
        self._become(set(set[Any](self) & value))
        return self

    @override
    def __isub__(self, value: AbstractSet[Any], /) -> Self:
        self._become(set(set[Any](self) - value))
        return self

    @override
    def __ixor__(self, value: AbstractSet[Any], /) -> Self:  # type: ignore[override, misc]
        self._become(set(set[Any](self) ^ value))
        return self

    # ── Copying ───────────────────────────────────────────────────────────────

    @override
    def _dump(self) -> set[Item]:
        return set(self)

    @override
    def _load(self, contents: set[Item]) -> None:
        super().update(contents)

    @override
    def copy(self) -> Self:
        return self.__copy__()


class SizedFrozenSet(
    _Members,
    RuntimeGeneric[Length, Item],
    frozenset[Item],
    options=SizedFrozenSetOptions(),
):
    """
    A ``frozenset`` subclass with runtime element-type and optional length enforcement.

    Unlike a ``SizedSet``, it can't change after it is checked.
    """

    _runtime_view_of_: type | None = frozenset
    _item_typevars_: tuple[Any, ...] = (Item,)  # type: ignore[misc]
    __runtime_generic_quick_call__: Any = staticmethod(quick_container)

    if TYPE_CHECKING:  # Else ``len`` would call Python code

        @override
        def __len__(self) -> Length: ...

    @property
    def length(self) -> Length:
        return self.__len__()

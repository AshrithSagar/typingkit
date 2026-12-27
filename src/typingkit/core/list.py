"""
SizedList
=======
A list subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/list.py

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Self,
    cast,
    override,
)

from typing_extensions import TypeVar

from typingkit._deprecated import deprecated_names
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_items,
    validate_length,
)
from typingkit.core.generics import RuntimeGeneric, get_runtime_args

__all__ = [
    "SizedList",
    "SizedListOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedListOptions(RuntimeOptions):
    validate_length: bool = True
    validate_item_type: bool = True


_DEFAULT_LIST_OPTIONS = SizedListOptions()


class SizedList(
    RuntimeGeneric[Length, Item],
    list[Item],
    options=_DEFAULT_LIST_OPTIONS,
):
    """
    A ``list`` subclass with runtime element-type and optional length enforcement.

    Usage::

        SizedList[Literal[3], int]([1, 2, 3])   # length + element type checked
        SizedList[int]([1, 2, 3])               # element type only
    """

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        item_type = mapping.get(Item, Any)  # type: ignore[misc]
        for elem in self:
            yield elem, item_type

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        # get_runtime_args always returns a full-length tuple (defaults filled).
        # Safe to unpack directly against the class's parameter list.
        length, item_type = get_runtime_args(alias)

        opts = self.__runtime_generic_options__()
        # Narrow to SizedListOptions for the domain-specific flag.
        # Falls back gracefully if a subclass switched to a plain RuntimeOptions.
        if isinstance(opts, SizedListOptions) and opts.validate_length:
            validate_length(self, length)
        if isinstance(opts, SizedListOptions) and opts.validate_item_type:
            validate_items(self, item_type)

    @override
    def __len__(self) -> Length:
        return cast(Length, super().__len__())

    @override
    def copy(self) -> Self:
        return type(self)(super().copy())

    @property
    def length(self) -> Length:
        return self.__len__()

    @classmethod
    def full(cls, length: Length, fill_value: Item | Callable[[int], Item]) -> Self:
        """
        Create a SizedList of ``length`` elements filled by value or factory.

        Args:
            length: number of items
            fill_value: value OR value factory (index -> value)
        """

        # Generate values
        if callable(fill_value):
            data = [cast(Item, fill_value(index)) for index in range(length)]
        else:
            data = [cast(Item, copy.deepcopy(fill_value)) for _ in range(length)]

        return cls(data)


# Old names, to be removed in 0.3.0
if TYPE_CHECKING:
    TypedList = SizedList
    TypedListOptions = SizedListOptions
else:
    __getattr__ = deprecated_names(
        __name__,
        globals(),
        {"TypedList": "SizedList", "TypedListOptions": "SizedListOptions"},
    )

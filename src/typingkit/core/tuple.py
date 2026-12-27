"""
SizedTuple
=======
A tuple subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/tuple.py

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Self, cast, override

from typing_extensions import TypeVar

from typingkit.core._container import SizedContainer, SizedOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
)
from typingkit.core.generics import RuntimeGeneric

__all__ = [
    "SizedTuple",
    "SizedTupleOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedTupleOptions(SizedOptions):
    """Options of ``SizedTuple``."""


class SizedTuple(
    SizedContainer,
    RuntimeGeneric[Length, Item],
    tuple[Item, ...],
    options=SizedTupleOptions(),
):
    """
    A ``tuple`` subclass with runtime element-type and optional length enforcement.

    Unlike a ``SizedList``, it can't change after it is checked. All items share one
    type, as in ``tuple[Item, ...]``.

    Usage::

        SizedTuple[Literal[3], int]([1, 2, 3])  # length + element type checked
        SizedTuple[int, int]([1, 2, 3])         # element type only
    """

    _runtime_view_of_: type | None = tuple
    _item_typevars_: tuple[Any, ...] = (Item,)  # type: ignore[misc]

    @override
    def __len__(self) -> Length:
        return cast(Length, super().__len__())

    @property
    def length(self) -> Length:
        return self.__len__()

    @classmethod
    def full(cls, length: Length, fill_value: Item | Callable[[int], Item]) -> Self:
        """
        Create a SizedTuple of ``length`` elements filled by value or factory.

        Args:
            length: number of items
            fill_value: value OR value factory (index -> value)
        """
        if callable(fill_value):
            return cls(cast(Item, fill_value(index)) for index in range(length))
        return cls(cast(Item, copy.deepcopy(fill_value)) for _ in range(length))

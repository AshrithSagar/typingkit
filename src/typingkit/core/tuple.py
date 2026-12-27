"""
SizedTuple
=======
A tuple subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/tuple.py

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import GenericAlias
from typing import Any, Self, cast, override

from typing_extensions import TypeVar

from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_items,
    validate_length,
)
from typingkit.core.generics import RuntimeGeneric, get_runtime_args

__all__ = [
    "SizedTuple",
    "SizedTupleOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedTupleOptions(RuntimeOptions):
    validate_length: bool = True
    validate_item_type: bool = True


class SizedTuple(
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

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        item_type = mapping.get(Item, Any)  # type: ignore[misc]
        for elem in self:
            yield elem, item_type

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        length, item_type = get_runtime_args(alias)

        opts = self.__runtime_generic_options__()
        if isinstance(opts, SizedTupleOptions) and opts.validate_length:
            validate_length(self, length)
        if isinstance(opts, SizedTupleOptions) and opts.validate_item_type:
            validate_items(self, item_type)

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

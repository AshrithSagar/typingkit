"""
SizedDeque
=======
A deque subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/deque.py

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from types import GenericAlias
from typing import Any, Self, SupportsIndex, cast, override

from typing_extensions import TypeVar

from typingkit.core._container import Binding, MutableContainer, MutableSizedOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_items,
    validate_length,
)
from typingkit.core.generics import RuntimeGeneric, get_runtime_args

__all__ = [
    "SizedDeque",
    "SizedDequeOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedDequeOptions(MutableSizedOptions):
    """Options of ``SizedDeque``."""


class SizedDeque(
    MutableContainer,
    RuntimeGeneric[Length, Item],
    deque[Item],
    options=SizedDequeOptions(),
):
    """
    A ``deque`` subclass with runtime element-type and optional length enforcement.

    The highest length its type allows becomes its ``maxlen``. As with any deque that
    has one, adding to a full deque drops items from the other end::

        recent = SizedDeque[AtMost[Literal[2]], int]([1, 2])
        recent.append(3)  # deque([2, 3], maxlen=2)

    The initial items aren't dropped: too many of them raise ``LengthError``. With
    validation turned off the type has no effect, so ``maxlen`` isn't set either.
    """

    _runtime_view_of_: type | None = deque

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
        if getattr(opts, "validate_length", True):
            validate_length(self, length)
        if getattr(opts, "validate_item_type", True):
            validate_items(self, item_type)

    @override
    def _bind(self, binding: Binding) -> None:
        super()._bind(binding)
        highs = [high for _, high in binding.length or ((0, None),)]
        limits = [high for high in (*highs, self.maxlen) if high is not None]
        if None not in highs and self.maxlen != min(limits):
            super().__init__(list(self), min(limits))

    @override
    def __len__(self) -> Length:
        return cast(Length, super().__len__())

    @property
    def length(self) -> Length:
        return self.__len__()

    # ── Changes ───────────────────────────────────────────────────────────────

    def _length_with(self, added: int) -> int:
        length = len(self) + added
        return length if self.maxlen is None else min(length, self.maxlen)

    @override
    def append(self, x: Item, /) -> None:
        self._check_change(self._length_with(1), (x,), len(self))
        super().append(x)

    @override
    def appendleft(self, x: Item, /) -> None:
        self._check_change(self._length_with(1), (x,))
        super().appendleft(x)

    @override
    def extend(self, iterable: Iterable[Item], /) -> None:
        items = list(iterable)
        self._check_change(self._length_with(len(items)), items, len(self))
        super().extend(items)

    @override
    def extendleft(self, iterable: Iterable[Item], /) -> None:
        items = list(iterable)
        self._check_change(self._length_with(len(items)), items)
        super().extendleft(items)

    @override
    def insert(self, i: SupportsIndex, x: Item, /) -> None:
        # A full deque raises IndexError
        self._check_change(
            self._length_with(1), (x,), min(max(i.__index__(), 0), len(self))
        )
        super().insert(i.__index__(), x)

    @override
    def pop(self) -> Item:  # type: ignore[override]
        if len(self):  # Otherwise let it raise the usual IndexError
            self._check_change(len(self) - 1)
        return super().pop()

    @override
    def popleft(self) -> Item:
        if len(self):
            self._check_change(len(self) - 1)
        return super().popleft()

    @override
    def remove(self, value: Item, /) -> None:
        if len(self):  # Otherwise let it raise the usual ValueError
            self._check_change(len(self) - 1)
        super().remove(value)

    @override
    def clear(self) -> None:
        self._check_change(0)
        super().clear()

    @override
    def __setitem__(self, key: SupportsIndex, value: Item, /) -> None:  # type: ignore[override]
        self._check_change(None, (value,), key.__index__())
        super().__setitem__(key, value)

    @override
    def __delitem__(self, key: SupportsIndex, /) -> None:  # type: ignore[override]
        self._check_change(len(self) - 1)
        super().__delitem__(key)

    @override
    def __iadd__(self, value: Iterable[Item], /) -> Self:
        self.extend(value)
        return self

    @override
    def __imul__(self, value: SupportsIndex, /) -> Self:
        self._check_change(
            self._length_with(len(self) * (max(value.__index__(), 0) - 1))
        )
        return super().__imul__(value.__index__())

    # ── Copying ───────────────────────────────────────────────────────────────

    @override
    def _dump(self) -> deque[Item]:
        return deque(self, self.maxlen)

    @override
    def _load(self, contents: deque[Item]) -> None:
        super().__init__(contents, contents.maxlen)

    @override
    def copy(self) -> Self:
        return self.__copy__()

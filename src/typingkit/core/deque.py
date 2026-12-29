"""
SizedDeque
=======
A deque subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/deque.py

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, SupportsIndex, override

from typing_extensions import TypeVar

from typingkit.core._container import (
    Binding,
    MutableContainer,
    MutableSizedOptions,
    quick_container,
)
from typingkit.core._validators import (
    ItemError,
    LengthError,
)
from typingkit.core.generics import RuntimeGeneric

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


class SizedDeque(  # type: ignore[misc]
    MutableContainer,
    RuntimeGeneric[Length, Item],
    deque[Item],
    options=SizedDequeOptions(),
):
    """
    A ``deque`` subclass with runtime element-type and optional length enforcement.

    The highest length its type allows becomes its ``maxlen``. As with any deque that
    has one, adding to a full deque drops items from the other end:

        recent = SizedDeque[AtMost[Literal[2]], int]([1, 2])
        recent.append(3)  # deque([2, 3], maxlen=2)

    The initial items aren't dropped: too many of them raise ``LengthError``. With
    validation turned off the type has no effect, so ``maxlen`` isn't set either.
    """

    _runtime_view_of_: type | None = deque
    _item_typevars_: tuple[Any, ...] = (Item,)  # type: ignore[misc]
    __runtime_generic_quick_call__: Any = staticmethod(quick_container)

    @override
    def _bind(self, binding: Binding) -> None:
        super()._bind(binding)
        highs = [high for _, high in binding.length or ((0, None),)]
        if None in highs:
            return
        highest = max(high for high in highs if high is not None)
        if self.maxlen is None or self.maxlen > highest:
            super().__init__(list(self), highest)

    if TYPE_CHECKING:  # Else ``len`` would call Python code

        @override
        def __len__(self) -> Length: ...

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
        start = min(max(i.__index__(), 0), len(self))
        # A full deque raises IndexError
        call = "insert", i.__index__(), x
        self._check_change(self._length_with(1), (x,), start, call=call)
        super().insert(i.__index__(), x)

    @override
    def pop(self) -> Item:  # type: ignore[override]
        self._check_change(len(self) - 1, call=("pop",))
        return super().pop()

    @override
    def popleft(self) -> Item:
        self._check_change(len(self) - 1, call=("popleft",))
        return super().popleft()

    @override
    def remove(self, value: Item, /) -> None:
        self._check_change(len(self) - 1, call=("remove", value))
        super().remove(value)

    @override
    def clear(self) -> None:
        self._check_change(0)
        super().clear()

    @override
    def __setitem__(self, key: SupportsIndex, value: Item, /) -> None:  # type: ignore[override]
        call = "__setitem__", key.__index__(), value
        self._check_change(None, (value,), key.__index__(), call=call)
        super().__setitem__(key, value)

    @override
    def __delitem__(self, key: SupportsIndex, /) -> None:  # type: ignore[override]
        self._check_change(len(self) - 1, call=("__delitem__", key.__index__()))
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

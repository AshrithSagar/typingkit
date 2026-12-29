"""
SizedList
=======
A list subclass with runtime element-type and length enforcement.
"""
# src/typingkit/core/list.py

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Self,
    SupportsIndex,
    cast,
    overload,
    override,
)

from typing_extensions import TypeVar

from typingkit.core._container import (
    MutableContainer,
    MutableSizedOptions,
    quick_container,
)
from typingkit.core._validators import (
    ItemError,
    LengthError,
)
from typingkit.core.generics import RuntimeGeneric
from typingkit.core.sizes import AtLeast, AtMost, Between

__all__ = [
    "SizedList",
    "SizedListOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Item = TypeVar("Item", default=Any)


@dataclass(frozen=True)
class SizedListOptions(MutableSizedOptions):
    """Options of ``SizedList``."""


# Type checkers only allow these on a list whose length may change
_LIST: Any = list
_append: Any = _LIST.append
_pop: Any = _LIST.pop

_DEFAULT_LIST_OPTIONS = SizedListOptions()


if TYPE_CHECKING:
    # The lists whose length may change. ``Length`` is invariant, so type checkers
    # reject ``append`` and such on a ``SizedList[Literal[3], int]``.
    type _Resizable[T] = (
        SizedList[int, T]
        | SizedList[AtLeast[Any], T]
        | SizedList[AtMost[Any], T]
        | SizedList[Between[Any, Any], T]
    )


class SizedList(
    MutableContainer,
    RuntimeGeneric[Length, Item],
    list[Item],
    options=_DEFAULT_LIST_OPTIONS,
):
    """
    A ``list`` subclass with runtime element-type and optional length enforcement.

    Usage:

        SizedList[Literal[3], int]([1, 2, 3])   # length + element type checked
        SizedList[int, int]([1, 2, 3])          # element type only

    Changes are checked against the type too, before they are made:

        SizedList[int, int]([1]).append(2)              # any length is allowed
        SizedList[int, int]([1]).append("a")            # ItemError
        SizedList[Literal[1], int]([1]).append(2)       # LengthError
    """

    _runtime_view_of_: type | None = list
    _item_typevars_: tuple[Any, ...] = (Item,)  # type: ignore[misc]
    __runtime_generic_quick_call__: Any = staticmethod(quick_container)

    if TYPE_CHECKING:  # Else ``len`` would call Python code

        @override
        def __len__(self) -> Length: ...

    # ── Changes ───────────────────────────────────────────────────────────────

    # ``sort`` and ``reverse`` keep both the length and the items

    @override
    def append(self: "_Resizable[Item]", object: Item, /) -> None:  # type: ignore[override]
        self._check_change(len(self) + 1, (object,), len(self))
        _append(self, object)

    @override
    def extend(self: "_Resizable[Item]", iterable: Iterable[Item], /) -> None:  # type: ignore[override]
        items = list(iterable)
        self._check_change(len(self) + len(items), items, len(self))
        list[Item].extend(self, items)

    @override
    def insert(self: "_Resizable[Item]", index: SupportsIndex, object: Item, /) -> None:  # type: ignore[override]
        start = range(len(self) + 1)[slice(index, None)]
        self._check_change(len(self) + 1, (object,), start[0] if start else len(self))
        list[Item].insert(self, index, object)

    @override
    def pop(self: "_Resizable[Item]", index: SupportsIndex = -1, /) -> Item:  # type: ignore[override]
        self._check_change(len(self) - 1, call=("pop", index))
        item: Item = _pop(self, index)
        return item

    @override
    def remove(self: "_Resizable[Item]", value: Item, /) -> None:  # type: ignore[override]
        self._check_change(len(self) - 1, call=("remove", value))
        list[Item].remove(self, value)

    @override
    def clear(self: "_Resizable[Item]") -> None:  # type: ignore[override]
        self._check_change(0)
        list[Item].clear(self)

    @overload
    def __setitem__(self, key: SupportsIndex, value: Item, /) -> None: ...
    @overload
    def __setitem__(self, key: slice, value: Iterable[Item], /) -> None: ...
    @override
    def __setitem__(self, key: SupportsIndex | slice, value: Any, /) -> None:
        if isinstance(key, slice):
            value = list(value)
        call = "__setitem__", key, value
        if isinstance(key, slice):
            replaced = range(len(self))[key]
            # With a step, list itself raises if the length would change
            resizes = key.step is None or key.step == 1
            length = len(self) - len(replaced) + len(value) if resizes else None
            self._check_change(length, value, replaced.start, call=call)
        else:
            self._check_change(None, (value,), key.__index__(), call=call)
        super().__setitem__(cast(Any, key), value)

    @override
    def __delitem__(self, key: SupportsIndex | slice, /) -> None:
        removed = len(range(len(self))[key]) if isinstance(key, slice) else 1
        self._check_change(len(self) - removed, call=("__delitem__", key))
        super().__delitem__(key)

    @override
    def __iadd__(self, value: Iterable[Item], /) -> Self:  # type: ignore[misc, override]
        items = list(value)
        self._check_change(len(self) + len(items), items, len(self))
        return super().__iadd__(items)

    @override
    def __imul__(self, value: SupportsIndex, /) -> Self:
        self._check_change(len(self) * max(value.__index__(), 0))
        return super().__imul__(value)

    # ── Copying ───────────────────────────────────────────────────────────────

    @override
    def _dump(self) -> list[Item]:
        return list(self)

    @override
    def _load(self, contents: list[Item]) -> None:
        super().extend(contents)

    @override
    def copy(self) -> Self:
        return self.__copy__()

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

        fill: Any = fill_value
        if callable(fill_value):
            return cls(fill(index) for index in range(length))
        return cls(copy.deepcopy(fill) for _ in range(length))

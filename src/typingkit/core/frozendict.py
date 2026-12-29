"""
SizedFrozenDict
=======
An immutable mapping with runtime length, key and value type enforcement.
"""
# src/typingkit/core/frozendict.py

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Self, cast, override

from typing_extensions import TypeVar

from typingkit.core._container import PairsContainer, SizedOptions, quick_container
from typingkit.core._validators import (
    ItemError,
    LengthError,
)
from typingkit.core.generics import RuntimeGeneric

__all__ = [
    "SizedFrozenDict",
    "SizedFrozenDictOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Key = TypeVar("Key", default=Any)
Value = TypeVar("Value", default=Any)


@dataclass(frozen=True)
class SizedFrozenDictOptions(SizedOptions):
    """
    Options of ``SizedFrozenDict``. ``validate_item_type`` is for both keys and values.
    """


class SizedFrozenDict(
    PairsContainer,
    RuntimeGeneric[Length, Key, Value],
    Mapping[Key, Value],
    options=SizedFrozenDictOptions(),
):
    """
    An immutable mapping with runtime key and value type, and optional length,
    enforcement. It takes the same arguments as ``dict``, and is hashable if its values
    are:

        SizedFrozenDict[Literal[2], str, int](a=1, b=2)

    It is a ``Mapping``, but neither a ``dict`` nor the ``frozendict`` of Python 3.15,
    so that it is the same on every version.
    """

    _runtime_view_of_: type | None = Mapping
    _item_typevars_: tuple[Any, ...] = (Key, Value)  # type: ignore[misc]
    __runtime_generic_quick_call__: Any = staticmethod(quick_container)

    _data: dict[Key, Value]

    def __init__(self, /, *args: Any, **kwargs: Any) -> None:
        self._data = cast("dict[Key, Value]", dict(*args, **kwargs))

    @classmethod
    def fromkeys(cls, iterable: Iterable[Any], value: Any = None, /) -> Self:
        return cls(dict.fromkeys(iterable, value))

    @override
    def _contents(self) -> Collection[Any]:
        return self._data.items()

    @override
    def _columns(self) -> tuple[Iterable[Any], ...]:
        return self._data, self._data.values()

    # ── Mapping ───────────────────────────────────────────────────────────────

    @override
    def __getitem__(self, key: Key, /) -> Value:
        return self._data[key]

    @override
    def __iter__(self) -> Iterator[Key]:
        return iter(self._data)

    @override
    def __len__(self) -> Length:
        length: Any = len(self._data)
        return length  # type: ignore[no-any-return]

    @property
    def length(self) -> Length:
        return self.__len__()

    def __reversed__(self) -> Iterator[Key]:
        return reversed(self._data)

    def __or__(self, value: Mapping[Any, Any], /) -> "SizedFrozenDict[int, Any, Any]":
        if not isinstance(cast(Any, value), Mapping):
            return NotImplemented
        return SizedFrozenDict({**self, **value})

    @override
    def __hash__(self) -> int:
        return hash(frozenset(self._data.items()))

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"

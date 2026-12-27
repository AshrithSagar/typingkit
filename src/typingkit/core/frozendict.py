"""
SizedFrozenDict
=======
An immutable mapping with runtime length, key and value type enforcement.
"""
# src/typingkit/core/frozendict.py

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import GenericAlias
from typing import Any, Self, cast, override

from typing_extensions import TypeVar

from typingkit.core._container import SizedOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_length,
    validate_mapping,
)
from typingkit.core.generics import RuntimeGeneric, get_runtime_args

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
    RuntimeGeneric[Length, Key, Value],
    Mapping[Key, Value],
    options=SizedFrozenDictOptions(),
):
    """
    An immutable mapping with runtime key and value type, and optional length,
    enforcement. It takes the same arguments as ``dict``, and is hashable if its values
    are::

        SizedFrozenDict[Literal[2], str, int](a=1, b=2)

    It is a ``Mapping``, but neither a ``dict`` nor the ``frozendict`` of Python 3.15,
    so that it is the same on every version.
    """

    _runtime_view_of_: type | None = Mapping

    _data: dict[Key, Value]

    def __init__(self, /, *args: Any, **kwargs: Any) -> None:
        self._data = cast("dict[Key, Value]", dict(*args, **kwargs))

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        key_type = mapping.get(Key, Any)  # type: ignore[misc]
        value_type = mapping.get(Value, Any)  # type: ignore[misc]
        for key, value in self._data.items():
            yield key, key_type
            yield value, value_type

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        length, key_type, value_type = get_runtime_args(alias)

        opts = self.__runtime_generic_options__()
        if getattr(opts, "validate_length", True):
            validate_length(self, length)
        if getattr(opts, "validate_item_type", True):
            validate_mapping(self._data.items(), key_type, value_type)

    @classmethod
    def fromkeys(cls, iterable: Iterable[Any], value: Any = None, /) -> Self:
        return cls(dict.fromkeys(iterable, value))

    # ── Mapping ───────────────────────────────────────────────────────────────

    @override
    def __getitem__(self, key: Key, /) -> Value:
        return self._data[key]

    @override
    def __iter__(self) -> Iterator[Key]:
        return iter(self._data)

    @override
    def __len__(self) -> Length:
        return cast(Length, len(self._data))

    @property
    def length(self) -> Length:
        return self.__len__()

    def __reversed__(self) -> Iterator[Key]:
        return reversed(self._data)

    def __or__(self, value: Mapping[Any, Any], /) -> "SizedFrozenDict[int, Any, Any]":
        if not isinstance(value, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
            return NotImplemented
        return SizedFrozenDict({**self, **value})

    @override
    def __hash__(self) -> int:
        return hash(frozenset(self._data.items()))

    @override
    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"

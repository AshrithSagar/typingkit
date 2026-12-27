"""
SizedDict
=======
A dict subclass with runtime length, key and value type enforcement.
"""
# src/typingkit/core/dict.py

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from types import GenericAlias
from typing import TYPE_CHECKING, Any, Self, cast, overload, override

from typing_extensions import TypeVar

from typingkit._deprecated import deprecated_names
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_length,
    validate_mapping,
)
from typingkit.core.generics import RuntimeGeneric, get_runtime_args

__all__ = [
    "SizedDict",
    "SizedDictOptions",
    "ItemError",
    "LengthError",
]

Length = TypeVar("Length", bound=int, default=int)
Key = TypeVar("Key", default=Any)
Value = TypeVar("Value", default=Any)

IMMUTABLES = (int, float, str, bool, tuple, frozenset, bytes, type(None))


@dataclass(frozen=True)
class SizedDictOptions(RuntimeOptions):
    validate_length: bool = True
    validate_item_type: bool = True  # Of both keys and values


_DEFAULT_DICT_OPTIONS = SizedDictOptions()


class SizedDict(
    RuntimeGeneric[Length, Key, Value],
    dict[Key, Value],
    options=_DEFAULT_DICT_OPTIONS,
):
    """
    A ``dict`` subclass with runtime key and value type, and optional length,
    enforcement.

    Usage::

        SizedDict[Literal[2], str, int]({"a": 1, "b": 2})  # length and types checked
        SizedDict[int, str, int]({"a": 1})                 # unconstrained length
    """

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        key_type = mapping.get(Key, Any)  # type: ignore[misc]
        value_type = mapping.get(Value, Any)  # type: ignore[misc]
        for key, value in self.items():
            yield key, key_type
            yield value, value_type

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        # get_runtime_args always returns a full-length tuple (defaults filled).
        # Safe to unpack directly against the class's parameter list.
        length, key_type, value_type = get_runtime_args(alias)

        opts = self.__runtime_generic_options__()
        # A subclass may use a plain RuntimeOptions, without the specific flags
        if getattr(opts, "validate_length", True):
            validate_length(self, length)
        if getattr(opts, "validate_item_type", True):
            validate_mapping(self.items(), key_type, value_type)

    @override
    def __len__(self) -> Length:
        return cast(Length, super().__len__())

    @property
    def length(self) -> Length:
        return self.__len__()

    @overload
    @classmethod
    def full(
        cls,
        keys: Iterable[Key],
        fill_value: Value | Callable[[Key], Value],
        *,
        length: None = ...,
    ) -> Self: ...
    @overload
    @classmethod
    def full(
        cls,
        keys: Iterable[Key],
        fill_value: Value | Callable[[Key], Value],
        *,
        length: Length,
    ) -> Self: ...
    @overload
    @classmethod
    def full(
        cls,
        keys: Callable[[int], Key],
        fill_value: Value | Callable[[Key], Value],
        *,
        length: Length,
    ) -> Self: ...
    #
    @classmethod
    def full(
        cls,
        keys: Iterable[Key] | Callable[[int], Key],
        fill_value: Value | Callable[[Key], Value],
        *,
        length: Length | None = None,
    ) -> Self:
        """
        Create a SizedDict of ``length`` items.

        Args:
            keys: iterable of keys OR key factory (index -> key)
            fill_value: value OR value factory (key -> value)
            length: number of items (optional if keys is an iterable)
        """

        if length is not None and length < 0:
            raise ValueError(f"Length must be non-negative, got {length}")

        # Generate keys
        if callable(keys):
            if length is None:
                raise TypeError(
                    "Length must be provided when keys is a callable (index -> key)"
                )
            key_list = [keys(index) for index in range(length)]
        else:
            key_list = list(keys)
            if length is None:
                length = cast(Length, len(key_list))
            elif len(key_list) != length:
                raise LengthError(
                    f"Expected {length} keys, got {len(key_list)}: {key_list!r}"
                )

        # Generate values
        if callable(fill_value):
            data = {key: cast(Value, fill_value(key)) for key in key_list}
        else:
            if isinstance(fill_value, IMMUTABLES):
                data = {key: cast(Value, fill_value) for key in key_list}
            else:
                data = {key: cast(Value, copy.deepcopy(fill_value)) for key in key_list}

        return cls(data)


# Old names, to be removed in 0.3.0
if TYPE_CHECKING:
    TypedDict = SizedDict
    TypedDictOptions = SizedDictOptions
else:
    __getattr__ = deprecated_names(
        __name__,
        globals(),
        {"TypedDict": "SizedDict", "TypedDictOptions": "SizedDictOptions"},
    )

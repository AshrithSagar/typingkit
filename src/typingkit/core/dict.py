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
from typingkit.core._container import MutableContainer, MutableSizedOptions
from typingkit.core._validators import (
    ItemError,
    LengthError,
    validate_length,
    validate_mapping,
)
from typingkit.core.generics import (
    RuntimeGeneric,
    get_runtime_args,
    propagate_runtime,
)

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
class SizedDictOptions(MutableSizedOptions):
    """Options of ``SizedDict``. ``validate_item_type`` is for both keys and values."""


_DEFAULT_DICT_OPTIONS = SizedDictOptions()


class SizedDict(
    MutableContainer,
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

    _runtime_view_of_: type | None = dict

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

    # ── Changes ───────────────────────────────────────────────────────────────

    @override
    def _check_items(
        self, items: Iterable[Any], item_types: tuple[Any, ...], start: int
    ) -> None:
        validate_mapping(items, *item_types)

    @override
    def _propagate_items(
        self, items: Iterable[Any], item_types: tuple[Any, ...]
    ) -> None:
        for pair in items:
            for item, item_type in zip(pair, item_types):
                propagate_runtime(item, item_type)

    @override
    def __setitem__(self, key: Key, value: Value, /) -> None:
        self._check_change(len(self) + (key not in self), ((key, value),))
        super().__setitem__(key, value)

    @override
    def __delitem__(self, key: Key, /) -> None:
        if key in self:  # Otherwise let it raise the usual KeyError
            self._check_change(len(self) - 1)
        super().__delitem__(key)

    @override
    def update(self, *args: Any, **kwargs: Any) -> None:
        new = cast("dict[Key, Value]", dict(*args, **kwargs))
        added = sum(key not in self for key in new)
        self._check_change(len(self) + added, new.items())
        super().update(new)

    @override
    def __ior__(self, value: Any, /) -> Self:  # type: ignore[misc, override]
        self.update(value)
        return self

    @override
    def setdefault(self, key: Key, default: Any = None, /) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    @override
    def pop(self, key: Key, /, *default: Any) -> Any:
        if key in self:
            self._check_change(len(self) - 1)
        return super().pop(key, *default)

    @override
    def popitem(self) -> tuple[Key, Value]:
        if len(self):
            self._check_change(len(self) - 1)
        return super().popitem()

    @override
    def clear(self) -> None:
        self._check_change(0)
        super().clear()

    # ── Copying ───────────────────────────────────────────────────────────────

    @override
    def _dump(self) -> dict[Key, Value]:
        return dict(self)

    @override
    def _load(self, contents: dict[Key, Value]) -> None:
        super().update(contents)

    @override
    def copy(self) -> Self:
        return self.__copy__()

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

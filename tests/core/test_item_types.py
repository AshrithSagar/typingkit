"""
Item type tests
=======
Items are accepted by their types where possible, which has to agree with ``isinstance``.
"""
# tests/core/test_item_types.py

# pyright: reportPrivateUsage = false

from abc import ABC
from collections.abc import Hashable, Sized
from numbers import Number
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import ItemError
from typingkit.core._matching import DEFAULT_MATCHER
from typingkit.core._validators import validate_items, validate_mapping


class Meta(type):
    def __instancecheck__(cls, instance: object) -> bool:
        return instance == "special"


class ByValue(metaclass=Meta): ...


@runtime_checkable
class HasName(Protocol):
    name: str


class Named:
    def __init__(self) -> None:
        self.name = "a"


class Shape(ABC): ...


class Square: ...


Shape.register(Square)


class Pretender:
    """Says that it is an int, as mocks and proxies do."""

    @property  # type: ignore[misc]
    def __class__(self) -> Any:
        return int


T = TypeVar("T")
D = TypeVar("D", default=int)

TYPES: list[Any] = [
    Any,
    object,
    int,
    float,
    complex,
    bool,
    str,
    type,
    None,
    type(None),
    Number,
    Hashable,
    Sized,
    np.float64,
    np.integer,
    ByValue,
    HasName,
    Shape,
    T,
    D,
    int | str,
    int | None,
    Literal[1, "a"],
    Literal[1] | str,
    list[int],
    list[int] | None,
    dict[str, int],
    tuple[int, ...],
    ByValue | int,
]
VALUES: list[Any] = [
    1,
    True,
    1.5,
    1j,
    "a",
    "special",
    None,
    int,
    [],
    [1],
    ["a"],
    {},
    {"a": 1},
    {"a": "b"},
    (1, 2),
    np.float64(1),
    np.int32(1),
    np.bool(True),
    Named(),
    Square(),
    Pretender(),
    object(),
]


@pytest.mark.parametrize("item_type", TYPES, ids=str)
def test_agrees_with_checking_one_by_one(item_type: Any) -> None:
    for value in VALUES:
        for items in ([value], [value] * 3, [*VALUES, value]):
            wrong = [
                i
                for i, item in enumerate(items)
                if not DEFAULT_MATCHER.fits(item, item_type)
            ]
            if not wrong:
                validate_items(items, item_type)
                validate_mapping([(item, item) for item in items], item_type, item_type)
                continue
            with pytest.raises(ItemError, match=f"Item at index {wrong[0]}:"):
                validate_items(items, item_type)
            with pytest.raises(ItemError):
                validate_mapping([(0, item) for item in items], Any, item_type)
            with pytest.raises(ItemError):
                validate_mapping([(item, 0) for item in items], item_type, Any)

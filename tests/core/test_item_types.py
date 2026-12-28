"""
Item type tests
=======
Items are accepted by their types where possible, which has to agree with ``isinstance``.
"""
# tests/core/test_item_types.py

# pyright: reportPrivateUsage = false

import io
import sys
import tempfile
from abc import ABC
from collections.abc import Hashable, Sized
from numbers import Number
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Annotated,
    Any,
    AnyStr,
    BinaryIO,
    Generic,
    Literal,
    LiteralString,
    Never,
    NewType,
    NotRequired,
    Protocol,
    Required,
    TextIO,
    TypedDict,
    runtime_checkable,
)

import numpy as np
import pytest
import typing_extensions
from typing_extensions import ReadOnly, TypeVar

from typingkit.core import ItemError
from typingkit.core._matching import DEFAULT_MATCHER, Matcher
from typingkit.core._validators import validate_items, validate_mapping

if TYPE_CHECKING:
    from decimal import Decimal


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
B = TypeVar("B", bound=int)
C = TypeVar("C", int, str)
UserId = NewType("UserId", int)
type Numeric = int | float
type ListOf[X] = list[X]


class Movie(TypedDict):
    name: str
    year: NotRequired[int]


class Closer(Protocol):
    def close(self) -> None: ...


class Sequel(Movie, total=False):
    number: Required[ReadOnly[Annotated[int, "from 2"]]]
    rating: float


class Quoted(TypedDict):
    """Python takes both keys as required, as it doesn't evaluate the strings."""

    name: "str"
    year: "NotRequired[int]"


class Unreadable(TypedDict):
    price: "Decimal"


class Node(TypedDict):
    children: "list[Node]"


class Closed(typing_extensions.TypedDict, closed=True):  # type: ignore[call-arg]
    name: str


class ClosedChild(Closed): ...


class Extra(typing_extensions.TypedDict, extra_items=ReadOnly[int]):  # type: ignore[call-arg]
    name: str


class ExtraChild(Extra): ...


class Box(TypedDict, Generic[D]):
    item: D


class StrBox(Box[str]): ...


class ListBox(Box[list[D]], Generic[D]):
    other: D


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
    LiteralString,
    Closer,
    Movie,
    Movie | int,
    Box[str],
    type[int],
    type[float],
    type[Any],
    type[int] | None,
    list[float],
    list[int | str],
    float | str,
    bool | str,
    UserId,
    Never,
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
    bool,
    str,
    list[int],
    [True],
    {"name": "a"},
    {"name": 1},
    {"item": "a"},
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


@pytest.mark.parametrize("int_as_float", [True, False])
@pytest.mark.parametrize("bool_as_int", [True, False])
@pytest.mark.parametrize("item_type", TYPES, ids=str)
def test_rules_agree_with_checking_one_by_one(
    item_type: Any, bool_as_int: bool, int_as_float: bool
) -> None:
    matcher = Matcher(int_as_float=int_as_float, bool_as_int=bool_as_int)
    for value in VALUES:
        fits = matcher.fits(value, item_type)
        assert matcher.all_fit([value] * 3, item_type) is fits, value
        assert matcher.fits([value], list[item_type]) is fits, value
        assert not (fits and not DEFAULT_MATCHER.fits(value, item_type)), value


@pytest.mark.parametrize(
    ("value", "expected", "fits"),
    [
        ({"name": "a"}, Movie, True),
        ({"name": "a", "year": 1}, Movie, True),
        ({"name": 1}, Movie, False),
        ({}, Movie, False),
        ({"name": "a", "other": 1}, Movie, True),  # May be from a class that extends it
        ("a", LiteralString, True),
        (1, LiteralString, False),
        (object(), Closer, True),  # Can't be checked
        (int, type[int], True),
        (bool, type[int], True),
        (str, type[int], False),
        (str, type[int | str], True),
        (str, type[Any], True),
        (1, type[int], False),
        # More of TypedDict
        ([("name", "a")], Movie, False),
        ({"name": "a", "year": "b"}, Movie, False),
        ([{"name": "a"}, {}], list[Movie], False),
        ({"name": "a", "number": 2}, Sequel, True),
        ({"name": "a"}, Sequel, False),
        ({"name": "a", "number": "b"}, Sequel, False),
        ({"name": "a", "number": 2, "rating": 1}, Sequel, True),
        ({"name": "a", "number": 2, "rating": "b"}, Sequel, False),
        ({"name": "a"}, Quoted, True),
        ({"year": 1}, Quoted, False),
        ({"name": "a", "year": "b"}, Quoted, False),
        ({"price": 1}, Unreadable, True),
        (1, Unreadable, False),
        ({"children": [{"children": []}]}, Node, True),
        ({"children": [{"children": [1]}]}, Node, False),
        ({"name": "a"}, Closed, True),
        ({"name": "a", "other": 1}, Closed, False),
        ({"name": "a", "other": 1}, ClosedChild, False),
        ({"name": "a", "other": 1}, Extra, True),
        ({"name": "a", "other": "b"}, Extra, False),
        ({"name": "a", "other": 1}, ExtraChild, True),
        ({"name": "a", "other": "b"}, ExtraChild, False),
        ({"item": 1}, Box, True),
        ({"item": "a"}, Box, False),
        ({"item": "a"}, Box[str], True),
        ({"item": 1}, Box[str], False),
        ({"item": "a"}, Box[Annotated[str, []]], True),  # Not hashable
        ({"item": 1}, Box[Annotated[str, []]], False),
        ({"item": "a"}, StrBox, True),
        ({"item": 1}, StrBox, False),
        ({"item": ["a"], "other": "a"}, ListBox[str], True),
        ({"item": "a", "other": "a"}, ListBox[str], False),
        # More of type[...]
        (int, type[float], True),
        (str, type[float], False),
        (list, type[list[int]], True),
        (list[int], type[list[int]], True),
        (list[int], type[int], False),
        (list[int], type, True),
        (int | str, type, False),
        (UserId, type[int], True),
        (int, type[UserId], True),
        (int, type[Annotated[int, []]], True),
        (str, type[Annotated[int, []]], False),
        (float, type[Numeric], True),
        (str, type[Numeric], False),
        (list, type[ListOf[int]], True),
        (str, type[ListOf[int]], False),
        (str, type[T], True),
        (bool, type[B], True),
        (str, type[B], False),
        (str, type[C], True),
        (float, type[C], False),
        (type(None), type[None], True),
        (int, type[None], False),
        (int, type[Closer], True),
        (int, type[HasName], True),
        (Square, type[Shape], True),
        # Others
        (1, Never, False),
        ([], list[Never], True),
        (1, "int", True),  # Not resolved, so it can't be checked
    ],
)
def test_special_types(value: Any, expected: Any, fits: bool) -> None:
    assert DEFAULT_MATCHER.fits(value, expected) is fits


@pytest.mark.parametrize(
    ("matcher", "value", "expected", "fits"),
    [
        (Matcher(int_as_float=False), 1, float, False),
        (Matcher(int_as_float=False), 1.5, float, True),
        (Matcher(int_as_float=False), 1, complex, False),
        (Matcher(int_as_float=False), [1], list[float], False),
        (Matcher(bool_as_int=False), True, int, False),
        (Matcher(bool_as_int=False), True, float, False),
        (Matcher(bool_as_int=False), True, bool, True),
        (Matcher(bool_as_int=False), True, int | str, False),
        (Matcher(bool_as_int=False), {"a": True}, dict[str, int], False),
        (Matcher(int_as_float=False), 1.5, complex, True),
        (Matcher(int_as_float=False), np.int32(1), float, False),
        (Matcher(int_as_float=False), np.float64(1), float, True),
        (Matcher(int_as_float=False), True, float, False),
        (Matcher(int_as_float=False), True, int, True),
        (Matcher(int_as_float=False), 1, object, True),
        (Matcher(int_as_float=False), 1, Hashable, True),
        (Matcher(bool_as_int=False), 1, float, True),
        (Matcher(bool_as_int=False), True, complex, False),
        (Matcher(bool_as_int=False), True, Any, True),
        (Matcher(bool_as_int=False), True, object, True),
        (Matcher(bool_as_int=False), True, T, True),
        (Matcher(bool_as_int=False), True, B, False),
        (Matcher(bool_as_int=False), {"name": "a", "year": True}, Movie, False),
        (Matcher(bool_as_int=False), bool, type[int], False),
        (Matcher(int_as_float=False), int, type[float], False),
    ],
)
def test_rules(matcher: Matcher, value: Any, expected: Any, fits: bool) -> None:
    assert matcher.fits(value, expected) is fits


TEXT, BINARY, ANY_FILE = "text", "binary", "file"


class Log:
    """Like a file, without saying of what."""

    def write(self, text: Any) -> None: ...


@pytest.mark.parametrize(
    ("expected", "kind"),
    [
        (TextIO, TEXT),
        (IO[str], TEXT),
        (BinaryIO, BINARY),
        (IO[bytes], BINARY),
        (IO, ANY_FILE),
        (IO[Any], ANY_FILE),
        (IO[AnyStr], ANY_FILE),  # type: ignore[valid-type]
        (IO[str] | None, TEXT),
        (list[TextIO], TEXT),
    ],
    ids=str,
)
def test_files(expected: Any, kind: str, tmp_path: Path) -> None:
    def fits(value: Any) -> bool:
        return DEFAULT_MATCHER.fits(
            [value] if expected == list[TextIO] else value, expected
        )

    path = tmp_path / "file"
    with (
        path.open("w") as text,
        path.open("rb") as buffered,
        path.open("rb", buffering=0) as raw,
        path.open("r+b") as both,
        tempfile.NamedTemporaryFile("w") as named,
        tempfile.SpooledTemporaryFile() as spooled,
    ):
        value: Any
        for value in (text, io.StringIO(), sys.__stdout__):
            assert fits(value) is (kind != BINARY)
        for value in (buffered, raw, both, io.BytesIO()):
            assert fits(value) is (kind != TEXT)
        for value in (named, spooled, Log()):  # Can't be told
            assert fits(value)
    for value in (1, "a", b"a", object()):
        assert not fits(value)


def test_error_shows_what_is_wrong_inside_a_typed_dict() -> None:
    with pytest.raises(ItemError, match=r"expected '.*Movie', got \{'name': 1\}"):
        validate_items([{"name": 1}], Movie)
    with pytest.raises(ItemError, match=r"expected '.*Movie', got 'int'"):
        validate_items([1], Movie)

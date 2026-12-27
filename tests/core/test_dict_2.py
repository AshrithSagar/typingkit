"""
Tests for SizedDict core functionality - 2
"""
# tests/core/test_dict_2.py

# pyright: reportGeneralTypeIssues = false
# pyright: reportInvalidTypeArguments = false

from typing import Any, Literal, TypeVar

import pytest

from typingkit.core.dict import ItemError, LengthError, SizedDict, SizedDictOptions
from typingkit.core.list import SizedList


class TestDeferredBinding:
    def test_progressive_length_binding(self) -> None:
        N = TypeVar("N", bound=int)

        DictN = SizedDict[N]

        Dict3 = DictN[Literal[3]]

        d = Dict3({"a": 1, "b": 2, "c": 3})

        assert len(d) == 3

    def test_bind_length_key_value(self) -> None:
        N = TypeVar("N", bound=int)

        DictNStrInt = SizedDict[N, str, int]

        Dict2 = DictNStrInt[Literal[2]]

        d = Dict2({"a": 1, "b": 2})

        assert len(d) == 2

    def test_too_many_arguments(self) -> None:
        DictN = SizedDict[int]

        with pytest.raises(TypeError):
            DictN[int, int, int, int]  # type: ignore


class TestLengthProperty:
    def test_length_property(self) -> None:
        Dict3 = SizedDict[Literal[3]]

        d = Dict3({"a": 1, "b": 2, "c": 3})

        assert d.length == 3


class TestErrorMessages:
    def test_length_error_message(self) -> None:
        Dict2 = SizedDict[Literal[2]]

        with pytest.raises(LengthError) as exc:
            Dict2({"a": 1})

        msg = str(exc.value)

        assert "expected 2" in msg
        assert "got 1" in msg


class TestEdgeCases:
    def test_empty_dict_literal_zero(self) -> None:
        Dict0 = SizedDict[Literal[0]]

        d = Dict0({})

        assert len(d) == 0

    def test_any_length(self) -> None:
        DictAny = SizedDict[Any]

        d = DictAny({"a": 1, "b": 2, "c": 3})

        assert len(d) == 3

    def test_nested_typeddict(self) -> None:
        Inner = SizedDict[Literal[1]]
        Outer = SizedDict[Literal[2], str, Inner]

        d = Outer(
            {
                "x": Inner({"a": 1}),
                "y": Inner({"b": 2}),
            }
        )

        assert len(d) == 2


class TestFullThroughAlias:
    """``SizedDict[...].full`` validates like ``SizedDict[...](...)`` does."""

    def test_valid(self) -> None:
        Dict2: Any = SizedDict[Literal[2], str, int]
        assert Dict2.full(["a", "b"], 0) == {"a": 0, "b": 0}

    def test_wrong_length(self) -> None:
        Dict2: Any = SizedDict[Literal[2], str, int]
        with pytest.raises(LengthError):
            Dict2.full(["a", "b", "c"], 0)


class TestItemTypes:
    """Keys and values are checked like the items of a ``SizedList``."""

    Scores: Any = SizedDict[int, str, int | None]

    def test_valid(self) -> None:
        assert self.Scores({"a": 1, "b": None}) == {"a": 1, "b": None}
        assert self.Scores(a=1) == {"a": 1}

    def test_wrong_key(self) -> None:
        with pytest.raises(ItemError, match="Key 1: expected 'str', got 'int'"):
            self.Scores({1: 1})

    def test_wrong_value(self) -> None:
        with pytest.raises(ItemError, match="Value of key 'b'.* got 'str'"):
            self.Scores({"a": 1, "b": "x"})

    def test_nested_values(self) -> None:
        Rows: Any = SizedDict[int, str, SizedList[Literal[2], int]]
        assert Rows({"a": SizedList([1, 2])}) == {"a": [1, 2]}
        with pytest.raises(LengthError):
            Rows({"a": SizedList([1])})

    def test_can_be_turned_off(self) -> None:
        with SizedDictOptions.scoped(validate_item_type=False):
            assert self.Scores({1: "x"}) == {1: "x"}

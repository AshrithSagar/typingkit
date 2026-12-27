"""
Extended Tests for SizedList - 2
"""
# tests/core/test_list_2.py

# pyright: reportArgumentType = false
# pyright: reportGeneralTypeIssues = false
# pyright: reportInvalidTypeArguments = false

from typing import Any, Literal, Union

import pytest
from typing_extensions import TypeVar

from typingkit.core import RuntimeOptions
from typingkit.core.list import ItemError, LengthError, SizedList


class TestDeferredBinding:
    def test_progressive_length_binding(self) -> None:
        N = TypeVar("N", bound=int)
        ListN = SizedList[N]

        List5 = ListN[Literal[5]]
        lst = List5([1, 2, 3, 4, 5])
        assert len(lst) == 5

    def test_bind_length_and_item(self) -> None:
        N = TypeVar("N", bound=int)
        ListNInt = SizedList[N, int]

        List3Int = ListNInt[Literal[3]]
        lst = List3Int([1, 2, 3])
        assert len(lst) == 3

    def test_too_many_arguments(self) -> None:
        ListN = SizedList[int]
        with pytest.raises(TypeError):
            ListN[int, int, int]  # type: ignore


class TestFullConstructor:
    def test_full_with_constant(self) -> None:
        List3 = SizedList[Literal[3], int]
        lst = List3.full(3, 42)
        assert lst == [42, 42, 42]

    def test_full_with_callable(self) -> None:
        List5 = SizedList[Literal[5], int]
        lst = List5.full(5, lambda i: i * 2)
        assert lst == [0, 2, 4, 6, 8]


class TestCopyAndLengthProperty:
    def test_copy_preserves_type(self) -> None:
        List3 = SizedList[Literal[3], int]
        lst = List3([1, 2, 3])
        copied = lst.copy()

        assert isinstance(copied, SizedList)
        assert copied == lst

    def test_length_property(self) -> None:
        List4 = SizedList[Literal[4]]
        lst = List4([1, 2, 3, 4])
        assert lst.length == 4


class TestErrorMessages:
    def test_length_error_message(self) -> None:
        List3 = SizedList[Literal[3]]
        with pytest.raises(LengthError) as exc:
            List3([1, 2])

        msg = str(exc.value)
        assert "expected 3" in msg
        assert "got 2" in msg

    def test_item_error_message(self) -> None:
        ListInt = SizedList[int, int]
        with pytest.raises(ItemError) as exc:
            ListInt([1, "a", 3])  # type: ignore

        msg = str(exc.value)
        assert "expected 'int'" in msg
        assert "got 'str'" in msg
        assert "index 1" in msg


class TestEdgeCases:
    def test_empty_list_literal_zero(self) -> None:
        List0 = SizedList[Literal[0]]
        lst = List0([])
        assert len(lst) == 0

    def test_any_length(self) -> None:
        ListAny = SizedList[Any]
        lst = ListAny([1, 2, 3, 4])
        assert len(lst) == 4

    def test_nested_typedlist(self) -> None:
        Inner = SizedList[Literal[2], int]
        Outer = SizedList[Literal[2], Inner]

        lst = Outer([Inner([1, 2]), Inner([3, 4])])
        assert len(lst) == 2


T = TypeVar("T")
IntByDefault = TypeVar("IntByDefault", default=int)


class TestItemTypeForms:
    """Item types that aren't plain classes."""

    @pytest.mark.parametrize(
        ("item_type", "good", "bad"),
        [
            (int | str, [1, "a"], [1.5]),
            (Union[int, str], [1, "a"], [1.5]),  # noqa: UP007
            (int | None, [1, None], ["a"]),
            (float | str, [1, 1.5, "a"], [None]),
            (list[int] | int, [[1], 1], ["a"]),
            (int | Any, [1, "a"], None),
            (None, [None], [1]),
            (Literal[1, 2], [1, 2], [3]),
            (Literal["a"], ["a"], ["b"]),
            (Literal[1], [1], [True]),
            (Literal[1] | str, [1, "a"], [2]),
            (T, [1, "a"], None),
            (int | T, [1, "a"], None),
            (IntByDefault, [1], ["a"]),
        ],
        ids=str,
    )
    def test_item_type(self, item_type: Any, good: list[Any], bad: Any) -> None:
        List: Any = SizedList[int, item_type]
        assert List(good) == good
        if bad is not None:
            with pytest.raises(ItemError, match="Item at index 0"):
                List(bad)

    def test_error_names_the_expected_type(self) -> None:
        List: Any = SizedList[int, Literal[1, 2]]
        with pytest.raises(ItemError, match=r"Literal\[1, 2\]"):
            List([3])


class TestFullThroughAlias:
    """``SizedList[...].full`` validates like ``SizedList[...](...)`` does."""

    def test_valid(self) -> None:
        List3: Any = SizedList[Literal[3], int]
        assert List3.full(3, 0) == [0, 0, 0]

    def test_wrong_length(self) -> None:
        List3: Any = SizedList[Literal[3], int]
        with pytest.raises(LengthError):
            List3.full(5, 0)

    def test_wrong_item_type(self) -> None:
        List3: Any = SizedList[Literal[3], int]
        with pytest.raises(ItemError):
            List3.full(3, "x")

    def test_unspecialised_is_unconstrained(self) -> None:
        assert SizedList.full(2, "x") == ["x", "x"]

    def test_respects_scoped_options(self) -> None:
        List3: Any = SizedList[Literal[3], int]
        with RuntimeOptions.scoped(validate=False):
            assert len(List3.full(5, "x")) == 5

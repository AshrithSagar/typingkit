"""
Annotation tests
=======
The kinds of annotations that type arguments may use.
"""
# tests/test_annotations_1.py

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pytest

from typingkit.core import LengthError, RuntimeGeneric, SizedDict, SizedList
from typingkit.numpy import DimensionError, TypedNDArray

# Type checkers don't follow what is only decided at runtime
S: Any = SizedList
D: Any = SizedDict
A: Any = TypedNDArray
z = np.zeros


class TestNestedContainers:
    """A container inside another is checked against the part that describes it."""

    @pytest.mark.parametrize(
        "item_type", [Any, object, list[int], Sequence[int], SizedList, S[int, int]]
    )
    def test_accepted(self, item_type: Any) -> None:
        inner = SizedList([1])
        assert S[int, item_type]([inner])[0] is inner
        S[int, item_type]([]).append(inner)

    def test_optional(self) -> None:
        Pair = S[Literal[2], int]
        S[int, Pair | None]([S([1, 2]), None])
        with pytest.raises(LengthError):
            S[int, Pair | None]([S([1])])
        with pytest.raises(LengthError):
            S[int, Pair | None]([]).append(S([1]))
        with pytest.raises(LengthError):
            D[int, str, Pair | None]({"a": S([1])})

    def test_arrays_in_a_union(self) -> None:
        Pair = A[tuple[Literal[2]]]
        S[int, Pair | int]([A(z(2)), 1])
        with pytest.raises(DimensionError):
            S[int, Pair | int]([A(z(3))])

    def test_attribute(self) -> None:
        class Box[T](RuntimeGeneric[T]):
            items: "SizedList[Literal[2], T] | None"

            def __init__(self, items: Any) -> None:
                self.items = items

        Box[int](None)
        Box[int](S([1, 2]))

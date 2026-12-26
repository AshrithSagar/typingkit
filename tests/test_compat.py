"""
Cross-version behaviour
=======
Behaviour that differs between Python versions unless typingkit evens it out.

Before 3.14, unions come in two flavours: ``int | str`` is a ``types.UnionType``,
while ``Union[int, str]`` and ``Literal[2] | Literal[3]`` are ``typing.Union``.
"""
# tests/test_compat.py

# pyright: reportPrivateUsage = false

import typing
from typing import Any, Generic, Union, get_args

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core.generics import (
    RuntimeGeneric,
    get_runtime_args,
    resolve_runtime_annotation,
)
from typingkit.core.list import TypedList
from typingkit.numpy._typed.ndarray import DTypeError, TypedNDArray

T = TypeVar("T")
D = TypeVar("D", default=int)

PIPE_UNION: Any = int | list[T]  # type: ignore[valid-type]
TYPING_UNION: Any = Union[int, list[T]]  # type: ignore[valid-type]  # noqa: UP007
NESTED_UNION: Any = dict[str, int | list[T]]  # type: ignore[valid-type]


class Box(RuntimeGeneric[T]): ...


class Outer(RuntimeGeneric[T]):
    def __init__(self) -> None:
        self.inner_type: Any = Box[int | list[T]]


class Defaulted(RuntimeGeneric[T, D]): ...


class TestUnionSubstitution:
    def test_pipe_union(self) -> None:
        assert resolve_runtime_annotation(PIPE_UNION, Box[str]) == int | list[str]

    def test_typing_union(self) -> None:
        resolved = resolve_runtime_annotation(TYPING_UNION, Box[str])
        assert resolved == int | list[str]

    def test_nested_pipe_union(self) -> None:
        resolved = resolve_runtime_annotation(NESTED_UNION, Box[str])
        assert resolved == dict[str, int | list[str]]

    def test_pipe_union_during_construction(self) -> None:
        assert get_args(Outer[str]().inner_type) == (int | list[str],)


class TestUnionDType:
    @pytest.mark.parametrize(
        "scalars",
        [np.float32 | np.float64, Union[np.float32, np.float64]],  # noqa: UP007
        ids=["pipe", "typing"],
    )
    def test_union_dtype(self, scalars: Any) -> None:
        Array: Any = TypedNDArray[tuple[int], np.dtype[scalars]]
        assert Array([1.0], dtype=np.float32).dtype == np.float32
        with pytest.raises(DTypeError):
            Array([1], dtype=np.int64)


class TestTypeVarDefaults:
    def test_default_fills_missing_argument(self) -> None:
        assert get_runtime_args(Defaulted[str]) == (str, int)

    def test_default_fills_during_progressive_binding(self) -> None:
        alias: Any = Defaulted
        assert get_runtime_args(alias[T][str]) == (str, int)

    def test_no_default_raises(self) -> None:
        with pytest.raises(TypeError, match="Missing type argument"):
            get_runtime_args(Box)

    def test_partially_bound_container(self) -> None:
        N = TypeVar("N", bound=int, default=int)
        Item = TypeVar("Item", default=Any)
        alias: Any = TypedList
        assert list(alias[N, Item][int]([1, 2])) == [1, 2]


def test_diagnostic_accepts_stdlib_typevar() -> None:
    # Before 3.13, ``typing.TypeVar`` instances have no ``__default__``.
    pytest.importorskip("rich")
    from typingkit.core._debug import diagnostic

    assert diagnostic(typing.TypeVar("S")).children


def test_plain_generic_mixin() -> None:
    class Plain(Generic[T]): ...

    class Mixed(RuntimeGeneric[T], Plain[T]): ...

    assert get_runtime_args(Mixed[int]) == (int,)

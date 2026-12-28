"""
Binding tests
=======
How annotations are read for sizes, without needing NumPy.
"""
# tests/core/test_binding.py

import importlib
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    SizedDataclass,
    SizedDict,
    SizedList,
    SizeError,
    _binding,
)
from typingkit.core._binding import Checked, Function, with_checks
from typingkit.numpy import DimensionError, TypedNDArray, enforce_shapes
from typingkit.numpy._typed import context
from typingkit.numpy.dims import Add

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
T = TypeVar("T", default=Any)
A: Any = TypedNDArray


type Columns[X] = TypedNDArray[tuple[X]] | None  # type: ignore[type-var]


@dataclass
class Table(SizedDataclass[M, N, T]):
    rows: SizedDict[M, str, T]
    columns: Columns[N]
    child: "Table[M, N, T] | None" = None


class Triple(SizedList[Literal[3], T]): ...


@pytest.mark.parametrize(
    ("annotation", "dims"),
    [
        (SizedList[N, int], (N,)),  # type: ignore[valid-type]
        (Triple[int], (Literal[3],)),
        (Table[Literal[2], N, T], (Literal[2], N)),  # type: ignore[valid-type]
        (A[tuple[M, Add[Literal[1], Literal[2]]]], (M, 3)),  # type: ignore[valid-type]
        (np.ndarray[tuple[N, ...]], (N, ...)),  # type: ignore[valid-type]
    ],
    ids=str,
)
def test_sizes_in_annotations(annotation: Any, dims: tuple[Any, ...]) -> None:
    parsed = Checked(annotation).parsed
    assert parsed is not None
    assert parsed.dims == dims


def test_works_without_numpy() -> None:
    code = """
import sys
sys.modules["numpy"] = None
from typing_extensions import TypeVar
from typingkit.core import SizedList, SizeError
from typingkit.core._binding import with_checks

N = TypeVar("N", bound=int)

@with_checks
def f(a: SizedList[N, int], b: SizedList[N, int]) -> None: ...

f([1], [2])
try:
    f([1], [2, 3])
except SizeError as error:
    print(error)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.stdout == (
        "In f(...), parameter `b` [~N] expected 1 (method-level binding), got 2\n"
    ), result.stderr


def test_reader_is_registered_once() -> None:
    before = len(_binding._readers)
    importlib.reload(context)
    assert len(_binding._readers) == before

    @enforce_shapes
    def f(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...

    f(A(np.ones(2)), A(np.ones(2)))
    with pytest.raises(DimensionError):
        f(A(np.ones(2)), A(np.ones(3)))


class NoNegatives(Function):
    """Refuses negative numbers, after the sizes are checked."""

    def check_arguments(
        self, call: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        super().check_arguments(call, args, kwargs)
        self.refuse(*args)

    def check_result(self, call: Any, result: Any, checked: Any) -> None:
        super().check_result(call, result, checked)
        self.refuse(result)

    def refuse(self, *values: Any) -> None:
        if any(isinstance(value, int) and value < 0 for value in values):
            raise ValueError("negative")


def with_no_negatives(func: Any) -> Any:
    return with_checks(func, NoNegatives)


class Model(RuntimeGeneric[N]):
    @with_no_negatives
    def fit(self, a: SizedList[N, int], number: int) -> int:
        return number - 1


def test_more_checks_after_the_sizes() -> None:
    model: Any = Model()
    with pytest.raises(ValueError, match="negative"):
        model.fit([1], -1)
    with pytest.raises(ValueError, match="negative"):
        Model().fit([1], 0)
    assert model.fit([1, 2], 1) == 0  # The call that failed didn't bind N
    with pytest.raises(SizeError):
        model.fit([1], -1)

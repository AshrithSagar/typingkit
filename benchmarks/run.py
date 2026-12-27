"""
Benchmarks
=======
Times what checks cost, in microseconds, next to the same thing without them::

    uv run python benchmarks/run.py
    uv run python benchmarks/run.py array  # Only those with "array" in the name
"""
# benchmarks/run.py

import sys
import timeit
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from typing_extensions import TypeVar

from typingkit.core import (
    RuntimeGeneric,
    RuntimeOptions,
    SizedDataclass,
    SizedDict,
    SizedList,
)
from typingkit.numpy import TypedNDArray, enforce_shapes

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

# Type checkers don't need to look at what is only timed
A: Any = TypedNDArray
L: Any = SizedList
D: Any = SizedDict

raw = np.ones(3)
vector: Any = A(raw)
matrix: Any = A(np.ones((2, 3)))
result: Any = A(np.ones(2))
numbers = list(range(1000))
mapping = {str(number): number for number in numbers}
rows = [[1, 2, 3]] * 100

Vector = A[tuple[N]]
Vector3 = A[tuple[Literal[3]], np.dtype[np.float64]]
Numbers = L[int, int]
Triple = L[Literal[3], int]
growing = Numbers([])


@enforce_shapes
def add(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> None: ...


@enforce_shapes
def matvec(
    a: TypedNDArray[tuple[M, N]], x: TypedNDArray[tuple[N]]
) -> TypedNDArray[tuple[M]]:
    return result  # type: ignore[no-any-return]


class Model(RuntimeGeneric[N]):
    @enforce_shapes
    def method(self, a: TypedNDArray[tuple[N]]) -> None: ...


@dataclass
class Batch(SizedDataclass[N]):
    a: TypedNDArray[tuple[N]]
    b: TypedNDArray[tuple[N]]


model = Model[int]()
B: Any = Batch


def grow() -> None:
    growing.append(1)
    growing.pop()


def unchecked() -> None:
    with RuntimeOptions.scoped(validate=False):
        Vector3(raw)


BENCHMARKS: dict[str, Callable[[], object]] = {
    "plain array": lambda: np.array(raw),
    "array, bare": lambda: A(raw),
    "array, TypeVar": lambda: Vector(raw),
    "array, Literal and dtype": lambda: Vector3(raw),
    "array, subscripted each time": lambda: A[tuple[Literal[3]]](raw),
    "array, checks off": unchecked,
    "enforce_shapes, two arrays": lambda: add(vector, vector),
    "enforce_shapes, matvec": lambda: matvec(matrix, vector),
    "enforce_shapes, method": lambda: model.method(vector),
    "dataclass, two arrays": lambda: B(vector, vector),
    "plain list, 1000 items": lambda: list(numbers),
    "list, 3 items": lambda: Triple([1, 2, 3]),
    "list, 1000 items": lambda: Numbers(numbers),
    "list, 100 nested lists": lambda: L[int, list[int]](rows),
    "list, append and pop": grow,
    "dict, 1000 items": lambda: D[int, str, int](mapping),
}


def main() -> None:
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    for name, benchmark in BENCHMARKS.items():
        if wanted not in name:
            continue
        number, _ = timeit.Timer(benchmark).autorange()
        number = max(number // 10, 1)
        best = min(timeit.repeat(benchmark, number=number, repeat=15)) / number
        print(f"{name:30} {best * 1e6:8.2f} us")


if __name__ == "__main__":
    main()

# Arrays

`TypedNDArray` is a NumPy array that checks its shape and dtype when it is made.
The examples on this page use these imports:

```python
from typing import Literal, reveal_type

import numpy as np
import numpy.typing as npt
from typing_extensions import TypeVar  # or from typing, on Python 3.13+

from typingkit.core import RuntimeGeneric
from typingkit.numpy import TypedNDArray, enforce_types
```

## Basic usage

A shape is a tuple of sizes, and each size is a TypeVar, a `Literal` or `int`:

```python
# Shape variables are regular TypeVars
N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)

# Create aliases for common array types
Vector = TypedNDArray[tuple[N]]
Matrix = TypedNDArray[tuple[M, N]]

Vector([1, 2, 3])  # Passes
Vector([4, 5, 6, 7])  # Passes, as N has no size yet
Vector([[8, 9]])  # Raises: RankError, as it has 2 dimensions

Vector[Literal[3]]([1, 2, 3])  # Passes
Vector[Literal[3]]([4, 5, 6, 7])  # Raises: DimensionError
Vector[Literal[3, 4]]([4, 5, 6, 7])  # Passes, as either size will do
```

`TypedNDArray` subclasses `numpy.ndarray`, so it works wherever NumPy arrays are expected.

## Binding sizes step by step

An alias can fix some sizes and leave others open:

```python
NumPoints = TypeVar("NumPoints", bound=int, default=int)
Dim = TypeVar("Dim", bound=int, default=int)

Points = TypedNDArray[tuple[NumPoints, Dim]]
Points2D = Points[NumPoints, Literal[2]]

points = Points2D([[1, 2], [3, 4], [5, 6]])  # Passes
reveal_type(points)  # TypedNDArray[tuple[int, Literal[2]], dtype[Any]]

Points2D([[1, 2, 3], [4, 5, 6]])  # Raises: DimensionError
```

### In classes

Classes can do the same.
Inherit from `RuntimeGeneric` instead of `Generic`, so that the sizes are enforced at runtime:

```python
class Curve(RuntimeGeneric[NumPoints, Dim]):
    def __init__(self, points: npt.ArrayLike) -> None:
        self.points = Points[NumPoints, Dim](points)


class Curve2D(Curve[NumPoints, Literal[2]]): ...


class Curve3D(Curve[NumPoints, Literal[3]]): ...


curve = Curve2D[int](np.zeros((5, 2)))  # Passes
reveal_type(curve.points)  # TypedNDArray[tuple[int, Literal[2]], dtype[Any]]

Curve3D[int](np.zeros((5, 2)))  # Raises: DimensionError
Curve2D(np.zeros((5, 3)))  # Raises: DimensionError
Curve(np.zeros((5, 3)))  # Passes, as nothing is known about its sizes
```

Type checkers show these sizes, but at runtime the type of an array is always `TypedNDArray`.

To write checks of your own, see [Runtime generics](runtime-generics.md).

## Functions that check shapes

`enforce_types` checks that sizes agree between the arguments and the result of a function:

```python
@enforce_types
def multiply(matrix: Matrix[M, N], vector: Vector[N]) -> Vector[M]:
    return Vector[M](matrix @ vector)

matrix = Matrix(np.ones((2, 3)))

multiply(matrix, Vector(np.ones(3)))  # Passes: M is 2, and N is 3
multiply(matrix, Vector(np.ones(4)))  # Raises: DimensionError, as N is 3 already
```

It checks every other annotation too.
See [Checking functions](checking-functions.md).

## Abstract dtypes

`np.dtype[np.floating]` accepts any float, and `np.dtype[np.integer]` any integer.

```python
Floats = TypedNDArray[tuple[N], np.dtype[np.floating]]

Floats(np.zeros(3, np.float32))  # Passes
Floats(np.zeros(3, np.int64))  # Raises: DTypeError
```

So does a TypeVar with a bound, as in `np.dtype[F]` with `F = TypeVar("F", bound=np.floating)`.

## Computed dimensions

`typingkit.numpy.dims` has operators for dimensions that depend on others.

```python
from typingkit.numpy.dims import Add, Sub

Padded = TypedNDArray[tuple[Add[Literal[3], Literal[2]]]]

padded = Padded(np.zeros(5))  # Passes
Padded(np.zeros(3))  # Fails: expected 5
```

With a TypeVar, they are checked once its size is known:

```python
@enforce_types
def edges(centres: Vector[N]) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
    return TypedNDArray(np.zeros(len(centres) + 2))  # One too many

edges(Vector(np.zeros(3)))  # Fails: expected 4, got 5
```

They are evaluated at runtime.
Python's type system has no integer arithmetic, so type checkers treat these dimensions as `Any` and don't check them.

To define an operator, subclass `UnaryOp` or `BinaryOp` and implement `expr`.

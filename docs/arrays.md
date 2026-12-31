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

## Any number of dimensions

`*Batch` stands for any number of dimensions, also none.
It is a `TypeVarTuple`, which is a TypeVar for several types at once:

```python
from typing import TypeVarTuple

Batch = TypeVarTuple("Batch")
D = TypeVar("D", bound=int)

@enforce_types
def dot(
    a: TypedNDArray[tuple[*Batch, D]], b: TypedNDArray[tuple[*Batch, D]]
) -> TypedNDArray[tuple[*Batch]]:
    return TypedNDArray((a * b).sum(axis=-1))

dot(TypedNDArray(np.ones(3)), TypedNDArray(np.ones(3)))  # Passes: Batch is ()

images = TypedNDArray(np.ones((8, 5, 3)))

dot(images, images)  # Passes: Batch is (8, 5)
dot(images, TypedNDArray(np.ones((8, 4, 3))))  # Raises: DimensionError
dot(images, TypedNDArray(np.ones((5, 3))))  # Raises: DimensionError
```

As with a TypeVar, all of its sizes have to be the same everywhere in a call.
So `*Batch` doesn't allow for [broadcasting](#broadcasting), as in the last line.

If the sizes don't matter, use `*tuple[int, ...]`:

```python
Colours = TypedNDArray[tuple[*tuple[int, ...], Literal[3]]]

Colours(np.ones(3))  # Passes
Colours(np.ones((8, 5, 3)))  # Passes
Colours(np.ones((8, 5, 4)))  # Raises: DimensionError
```

- They can be anywhere, as in `tuple[N, *Batch, N]`, but only one of them in each shape.
- `*tuple[N, ...]` is any number of dimensions of the same size `N`.
- An alias takes any number of sizes for `*Batch`: `Images[Literal[8], Literal[5], Literal[3]]` for `Images = TypedNDArray[tuple[*Batch, D]]`.
- The TypeVars after `*Batch` can't have a default, which is a rule of Python.
- With the syntax of Python 3.12, that is `def dot[*Batch, D: int](...)`.
- Classes can have them too, as in `class Model(RuntimeGeneric[*Batch, D])`, and so can a `TypedDataclass`.

Type checkers know the shape of the result, such as `tuple[Literal[8], Literal[5]]` for `dot`.
See [Limitations](limitations.md#type-checkers-differ) for those that can't in some cases.

### Adding dimensions to a type

A type of your own can take the dimensions in front, which type checkers follow too:

```python
type Image[*Batch] = TypedNDArray[tuple[*Batch, Literal[28], Literal[28]], np.dtype[np.uint8]]


@enforce_types
def crop(single: Image[()], batch: Image[N], any_number: Image[*Batch]) -> Image[N]:
    return batch


crop(np.zeros((28, 28), np.uint8), np.zeros((5, 28, 28), np.uint8), np.zeros((2, 3, 28, 28), np.uint8))  # Passes
```

For a type that has a fixed shape, such as one from another package, use `Batched`:

```python
from typingkit.numpy import Batched

Mask = TypedNDArray[tuple[Literal[28], Literal[28]], np.dtype[np.bool]]

Batched[Mask, Literal[5]](np.zeros((5, 28, 28), np.bool))  # Passes
Batched[Mask, Literal[5]](np.zeros((28, 28), np.bool))  # Raises: RankError
```

It takes any number of dimensions, as in `Batched[Mask, N, *Batch]`, and works for arrays of every library.
Type checkers see `Any` for it.

## Broadcasting

NumPy stretches dimensions of size 1, and adds missing ones at the front.
To allow for that, write `N | Literal[1]` for one dimension, and `*Broadcast[*Batch]` for any number of them:

```python
from typingkit.numpy.dims import Broadcast

@enforce_types
def scale(
    images: TypedNDArray[tuple[*Batch, D]],
    by: TypedNDArray[tuple[*Broadcast[*Batch], D | Literal[1]]],
) -> TypedNDArray[tuple[*Batch, D]]:
    return TypedNDArray(images * by)

scale(images, TypedNDArray(np.ones((8, 1, 3))))  # Passes, as images are (8, 5, 3)
scale(images, TypedNDArray(np.ones(1)))  # Passes
scale(images, TypedNDArray(np.ones((4, 3))))  # Raises: DimensionError
scale(TypedNDArray(np.ones(3)), images)  # Raises: DimensionError, as Batch is ()
```

`Batch` is always the shape after broadcasting, in whatever order the arguments are.
If every argument may be broadcast, it is what NumPy makes of all of them:

```python
@enforce_types
def add(
    a: TypedNDArray[tuple[*Broadcast[*Batch]]], b: TypedNDArray[tuple[*Broadcast[*Batch]]]
) -> TypedNDArray[tuple[*Batch]]:
    return TypedNDArray(a + b)

add(TypedNDArray(np.ones((8, 1))), TypedNDArray(np.ones(5)))  # Passes: Batch is (8, 5)
add(TypedNDArray(np.ones(4)), TypedNDArray(np.ones(5)))  # Raises: DimensionError
```

`*Broadcast[M, N]` works too, for an array that can be broadcast to `(M, N)`.

To type checkers, `*Broadcast[...]` is any shape, so they don't report one that can't be broadcast.
They know the shape of the result if an argument has it without `Broadcast`, as for `scale`.

## Abstract dtypes

`np.dtype[np.floating]` accepts any float, and `np.dtype[np.integer]` any integer.

```python
Floats = TypedNDArray[tuple[N], np.dtype[np.floating]]

Floats(np.zeros(3, np.float32))  # Passes
Floats(np.zeros(3, np.int64))  # Raises: DTypeError
```

### The same dtype

In a function with [`enforce_types`](checking-functions.md), a TypeVar stands for one dtype in a call, as it does for a size:

```python
from typingkit.core import enforce_types

F = TypeVar("F", bound=np.floating)

@enforce_types
def middle(
    a: TypedNDArray[tuple[N], np.dtype[F]], b: TypedNDArray[tuple[N], np.dtype[F]]
) -> TypedNDArray[tuple[N], np.dtype[F]]:
    return TypedNDArray((a + b) / 2)

single = np.ones(3, np.float32)

middle(single, single)  # Passes, and the result has to be float32 too
middle(single, np.ones(3))  # Raises: DTypeError, as F is float32 already
```

This finds a result that became `float64` by accident, which NumPy does without a word.
If the dtypes may differ, use a TypeVar for each, or `np.dtype[np.floating]`.

- The byte order isn't part of the dtype, nor is the length of a string.
- It works the same for `npt.NDArray[F]`, and for the arrays of other libraries.
- A TypeVar of a class is one dtype in each call too, but the instance doesn't keep it.

Type checkers accept different dtypes for `F`, as for them it can be several types at once.
To have Mypy, Pyright and others report those too, list the dtypes instead of giving a bound:

```python
Float = TypeVar("Float", np.float32, np.float64)  # One of these, and not a mix

@enforce_types
def total(
    a: TypedNDArray[tuple[N], np.dtype[Float]], b: TypedNDArray[tuple[N], np.dtype[Float]]
) -> None: ...

total(single, np.ones(3))  # Raises: DTypeError, and type checkers report it
```

Then only the listed dtypes are allowed.
Pyrefly doesn't report a mix yet.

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

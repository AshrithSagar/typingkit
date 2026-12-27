# Using `typingkit.numpy`

`typingkit.numpy` provides runtime shape validation for NumPy arrays with static type hints.
Define your array shapes using TypeVars and get both IDE autocomplete and runtime checks.

<details>

<summary>Imports</summary>

The following imports are assumed wherever required.

```python
from typing import Literal, TypeAlias, reveal_type

import numpy as np
import numpy.typing as npt
from typing_extensions import TypeVar  # or from typing, on Python 3.13+

from typingkit.core import RuntimeGeneric
from typingkit.numpy import TypedNDArray, enforce_shapes
```

</details>

## Basic usage

```python
# Shape variables are just regular TypeVar's
N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)

# Create aliases for common array types
Vector = TypedNDArray[tuple[N]]
Matrix = TypedNDArray[tuple[M, N]]

v1 = Vector([1, 2, 3])  # Passes
reveal_type(v1)  # TypedNDArray[tuple[N], dtype[Any]]

v2 = Vector([4, 5, 6, 7])
# Also passes, since N is not bound, so only rank checks happen

v3 = TypedNDArray[tuple[int]]([[8, 9]])
# Fails at runtime: expected 1D array but passed 2D
# Raises: RankError: Rank mismatch: expected 1, got 2
```

`TypedNDArray` subclasses `numpy.ndarray`, so instances of `TypedNDArray` work wherever NumPy numpy arrays are expected.

## Progressive type binding

The real power comes from progressively binding TypeVars to create specialised types:

```python
DimSpace = TypeVar("DimSpace", bound=int, default=int)
"""TypeVar denoting dimension of the space"""

NumPoints = TypeVar("NumPoints", bound=int, default=int)
"""TypeVar denoting number of points"""

TwoD: TypeAlias = Literal[2]
ThreeD: TypeAlias = Literal[3]

# Generic aliases with unbound TypeVars
Point: TypeAlias = TypedNDArray[tuple[DimSpace]]
Vector: TypeAlias = TypedNDArray[tuple[DimSpace]]
RotationMatrix: TypeAlias = TypedNDArray[tuple[DimSpace, DimSpace]]
Points: TypeAlias = TypedNDArray[tuple[NumPoints, DimSpace]]

# Partially bound alias: NumPoints is still generic, but second dim is fixed to 2
ArrayNx2: TypeAlias = TypedNDArray[tuple[NumPoints, TwoD]]

# Usage:
arr1 = ArrayNx2([[1, 2], [3, 4], [5, 6]])  # 3x2 array => Passes
reveal_type(arr1)  # "TypedNDArray[tuple[int, Literal[2]], dtype[Any]]"

arr2 = ArrayNx2([[1, 2, 3], [4, 5, 6], [7, 8, 9]])  # 3x3 array => Fails
# Raises: ShapeError: Shape mismatch: expected (None, 2), got (3, 3)
```

### Binding TypeVars in classes

You can bind TypeVars progressively through class hierarchies.
Inherit from `RuntimeGeneric` instead of `Generic` to have the bindings enforced at runtime:

```python
class Curve(RuntimeGeneric[NumPoints, DimSpace]):
    def __init__(self, points: npt.ArrayLike) -> None:
        # Bind both TypeVars using bracket notation
        self.points = Points[NumPoints, DimSpace](points)
        # self.points: TypedNDArray[tuple[NumPoints@Curve, DimSpace@Curve], dtype[Any]]

class Curve2D(Curve[NumPoints, TwoD]):
    """DimSpace is now bound to Literal[2]"""
    pass
    # self.points: TypedNDArray[tuple[NumPoints@Curve, Literal[2]], dtype[Any]]


class Curve3D(Curve[NumPoints, ThreeD]):
    """DimSpace is now bound to Literal[3]"""
    pass
    # self.points: TypedNDArray[tuple[NumPoints@Curve, Literal[3]], dtype[Any]]


# Any Nx2 array-like passes in Curve2D:
curve_1 = Curve2D[int]([[1, 2], [3, 4], [5, 6]])  # Passes
curve_2 = Curve2D[int](np.random.random((5, 2)))  # Passes

# Shape mismatches fail at runtime:
curve_3 = Curve2D[int]([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
# ShapeError: 3x3 doesn't match Nx2

curve_4 = Curve2D[int](np.random.random((5, 3)))
# ShapeError: 5x3 doesn't match Nx2

reveal_type(curve_2.points)  # "TypedNDArray[tuple[int, Literal[2]], dtype[Any]]"
```

**Note:** A bare `Curve2D(...)` is checked too, as it fixes one of the sizes.
A bare `Curve(...)` accepts any shape, as nothing is known about it.

To write checks of your own, see [Runtime generics](docs/runtime-generics.md).

**Note:** The runtime type is always `TypedNDArray`, but static type checkers (mypy, Pylance) show the specialized generic types.

## Common patterns

### Fixed shapes with Literal types

```python
Image256x256 = TypedNDArray[tuple[Literal[256], Literal[256], Literal[3]]]

img = Image256x256(np.random.random((256, 256, 3)))  # Passes
```

### Matching dimensions across arrays

```python
# Both vectors must have the same dimension N
@enforce_shapes
def dot_product(a: Vector[N], b: Vector[N]) -> float:
    return float(np.dot(a, b))
```

### Matrix-vector multiplication with shape constraints

```python
# N must match between matrix columns and vector length
@enforce_shapes
def mat_vec_multiply(
    matrix: Matrix[M, N],
    vector: Vector[N]
) -> Vector[M]:
    return Vector[M](matrix @ vector)
```

### What `enforce_shapes` checks

It checks parameters and return values annotated with an array, a `Sized` container or a `SizedDataclass`, or with one of these or `None`.
TypeVars have to be the same size in all of them, and dtypes and item types are checked too.

```python
from typingkit.core import SizedList

@enforce_shapes
def score(
    points: TypedNDArray[tuple[N, Literal[2]], np.dtype[np.floating]],
    names: SizedList[N, str],
    weights: Vector[N] | None = None,
) -> None: ...

points = TypedNDArray(np.zeros((2, 2)))

score(points, SizedList(["a", "b"]))  # Passes
score(points, SizedList(["a"]))  # Raises: SizeError
score(points, SizedList(["a", "b"]), Vector(np.zeros(3)))  # Raises: DimensionError
score(TypedNDArray(np.zeros((2, 2), int)), SizedList(["a", "b"]))  # Raises: DTypeError
```

- In a method, the TypeVars of the class keep their sizes between calls on the same instance.
  Other TypeVars, and those of a plain function, are bound anew in each call.
- An `async` function is checked when it is awaited.
- An annotation on `*args` or `**kwargs` describes each of those arguments.
- A value in a union is checked against the type that it is of.
  It isn't checked if several fit, such as in a union of two arrays.
- A value of another type, such as a list where an array is expected, isn't checked.
- Checking takes a few microseconds per call.
  Turn it off with `RuntimeOptions.scoped(validate=False)`.

Arrays and containers in a tuple are checked too, such as when a function returns several:

```python
@enforce_shapes
def split(matrix: Matrix[M, N]) -> tuple[Vector[M], Vector[N]]:
    return Vector(matrix[:, 0]), Vector(matrix[:, 0])  # The second should be a row

split(Matrix(np.zeros((2, 3))))  # Raises: DimensionError
```

### Shapes in type checkers

Type checkers follow shapes through common operations, without running the code:

```python
a = TypedNDArray[tuple[Literal[2], Literal[3]], np.dtype[np.float64]](np.ones((2, 3)))

reveal_type(a.T)  # TypedNDArray[tuple[Literal[3], Literal[2]], dtype[float64]]
reveal_type(a * 2 + a)  # TypedNDArray[tuple[Literal[2], Literal[3]], dtype[float64]]
reveal_type(a @ a.T)  # TypedNDArray[tuple[Literal[2], Literal[2]], dtype[float64]]
reveal_type(a.mean(axis=0))  # TypedNDArray[tuple[Literal[3]], dtype[float64]]
reveal_type(a > 0)  # TypedNDArray[tuple[Literal[2], Literal[3]], dtype[bool]]
```

| Operation                                       | What is known                                                               |
| ----------------------------------------------- | --------------------------------------------------------------------------- |
| Arithmetic, comparisons, `&`, `\|` and `^`      | The shape, with a number or an array of the same shape                      |
| The same, when broadcasting                     | The number of dimensions, if both have 1 or both have 2                     |
| `@`                                             | The shape, for 1 and 2 dimensions                                           |
| `T`, `mT` and `transpose()`                     | The shape, for up to 3 dimensions                                           |
| `sum`, `mean`, `max` and others, with an `axis` | The shape, for 2 and 3 dimensions                                           |
| Functions such as `np.exp`, and `reshape`       | Not the shape. Wrap the result in the type you expect, which also checks it |

Without an `axis`, reductions give a scalar, such as `np.float64`.

Type checkers report products of sizes that can't match, such as `a @ a`.
Mypy's message mentions `ndarray[tuple[Never, ...]]`, but means that the sizes differ.

A size that is an `int` could be any, so it is never reported.
Where Python's type system can't express the result, the types say less rather than guess.

### Abstract dtypes

`np.dtype[np.floating]` accepts any float, and `np.dtype[np.integer]` any integer.

```python
Floats = TypedNDArray[tuple[N], np.dtype[np.floating]]

Floats(np.zeros(3, np.float32))  # Passes
Floats(np.zeros(3, np.int64))  # Raises: DTypeError
```

So does a TypeVar with a bound, as in `np.dtype[F]` with `F = TypeVar("F", bound=np.floating)`.

### Computed dimensions

`typingkit.numpy.dims` has operators for dimensions that depend on others.

```python
from typingkit.numpy.dims import Add, Sub

Padded = TypedNDArray[tuple[Add[Literal[3], Literal[2]]]]

padded = Padded(np.zeros(5))  # Passes
Padded(np.zeros(3))  # Fails: expected 5
```

With a TypeVar, they are checked once its size is known:

```python
@enforce_shapes
def edges(centres: Vector[N]) -> TypedNDArray[tuple[Add[N, Literal[1]]]]:
    return TypedNDArray(np.zeros(len(centres) + 2))  # One too many

edges(Vector(np.zeros(3)))  # Fails: expected 4, got 5
```

They are evaluated at runtime.
Python's type system has no integer arithmetic, so type checkers treat these dimensions as `Any` and don't check them.

To define an operator, subclass `UnaryOp` or `BinaryOp` and implement `expr`.

#### Mypy plugin (experimental)

`typingkit.mypy_plugin` evaluates the built-in operators in mypy.
Avoid it unless your project uses mypy only: other type checkers can't do the same, so they won't agree with it.
It may change or be removed in any release.

```toml
[tool.mypy]
plugins = ["typingkit.mypy_plugin"]
```

## Sized containers

`typingkit.core` has containers that check their length and item types.
Each one is a subclass of its builtin, except `SizedFrozenDict`.

| Type                                  | Builtin                                                        |
| ------------------------------------- | -------------------------------------------------------------- |
| `SizedList[Length, Item]`             | `list`                                                         |
| `SizedTuple[Length, Item]`            | `tuple`                                                        |
| `SizedDict[Length, Key, Value]`       | `dict`                                                         |
| `SizedDeque[Length, Item]`            | `collections.deque`                                            |
| `SizedSet[Length, Item]`              | `set`                                                          |
| `SizedFrozenSet[Length, Item]`        | `frozenset`                                                    |
| `SizedFrozenDict[Length, Key, Value]` | A read-only `Mapping`, as `frozendict` is only in Python 3.15+ |

```python
from typingkit.core import SizedDict, SizedList, SizedTuple

SizedList[Literal[3], int]([1, 2, 3])  # Passes
SizedList[Literal[3], int]([1, 2])  # Raises: LengthError
SizedList[Literal[2], int]([1, "a"])  # Raises: ItemError

SizedTuple[Literal[2], int | str]([1, "a"])  # Passes
SizedDict[Literal[1], str, int]({"a": 1})  # Passes
SizedDict[Literal[1], str, int]({1: "a"})  # Raises: ItemError
```

Items that are builtin containers are checked inside too:

```python
SizedList[int, list[int]]([[1, 2], [3]])  # Passes
SizedList[int, list[int]]([[1, "a"]])  # Raises: ItemError
SizedDict[int, str, tuple[int, ...]]({"a": (1, 2)})  # Passes
```

Every item is looked at, so this takes longer for large nested data.
Iterators, and containers other than the builtin ones, aren't looked into.

### Type aliases

Sizes, items, shapes and dtypes can use `type` statements, `Annotated` and `NewType`.

```python
from typing import Annotated

type Triple = Literal[3]
type Name = Annotated[str, "Shown to users"]

SizedList[Triple, Name](["a", "b", "c"])  # Passes
SizedList[Triple, Name](["a"])  # Raises: LengthError
TypedNDArray[tuple[Triple]](np.zeros(4))  # Raises: DimensionError
```

A `type` alias of a whole class works as an annotation, such as in `enforce_shapes`, but can't be called.
To call it, make it with a plain assignment, as in `Vector = TypedNDArray[tuple[N]]`.

### Changing a container

The type decides which changes are allowed.
A change that doesn't fit raises an error, and leaves the container as it was.

```python
# Any length: grows like a list, but only with the right items
numbers = SizedList[int, int]([1, 2])
numbers.append(3)  # Passes
numbers.append("a")  # Raises: ItemError

# Fixed length: items can be replaced, but not added or removed
point = SizedList[Literal[2], int]([1, 2])
point[0] = 5  # Passes
point.append(3)  # Raises: LengthError

# Without type arguments, it behaves like a list
anything = SizedList([1, 2])
anything.append("a")  # Passes
```

Type checkers also report `append` and the other resizing methods on a list with a fixed length.

### Limits on the length

```python
from typingkit.core import AtLeast, AtMost, Between

NonEmpty = SizedList[AtLeast[Literal[1]], int]
NonEmpty([1, 2])  # Passes
NonEmpty([])  # Raises: LengthError

top3 = SizedList[AtMost[Literal[3]], int]([1, 2])
top3.append(3)  # Passes
top3.append(4)  # Raises: LengthError

SizedTuple[Between[Literal[2], Literal[4]], int]([1, 2, 3])  # Passes
SizedTuple[Literal[2, 4], int]([1, 2, 3])  # Raises: LengthError
```

They work as array dimensions too, as in `TypedNDArray[tuple[AtLeast[Literal[1]], Literal[2]]]`.
Type checkers treat them as `Any`, so only the runtime checks them.

A `SizedDeque` with a highest length drops old items when it is full, like `deque(maxlen=...)`:

```python
from typingkit.core import SizedDeque

recent = SizedDeque[AtMost[Literal[2]], int]([1, 2])
recent.append(3)  # Passes, and drops the 1
assert list(recent) == [2, 3]
```

### Fields that share a size

Sizes that use the same TypeVar have to be equal in a dataclass that extends `SizedDataclass`.
This needs no type arguments.

```python
from dataclasses import dataclass

from typingkit.core import SizedDataclass

@dataclass(frozen=True)
class Batch(SizedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: TypedNDArray[tuple[N]]

obs = TypedNDArray(np.zeros((4, 2)))

Batch(obs, TypedNDArray(np.zeros(4)))  # Passes, N is 4
Batch(obs, TypedNDArray(np.zeros(5)))  # Raises: SizeError
Batch[Literal[3]](obs, TypedNDArray(np.zeros(4)))  # Fails: N is 4, not 3
```

Fields are checked when an instance is created, not when they are set later.
So prefer `frozen=True`, and `dataclasses.replace` to make a changed copy.
A `__post_init__` of your own has to call `super().__post_init__()`.

### Older names

These were named `TypedList`, `TypedDict`, `TypedSequence` and `TypedMapping` before 0.2.11.
The old names still work, with a `DeprecationWarning`, and will be removed in 0.3.0.

### Turning checks off

```python
from typingkit.core import RuntimeOptions, SizedListOptions

with SizedListOptions.scoped(validate_length=False):  # For lists only
    SizedList[Literal[3], int]([1, 2])

with SizedListOptions.scoped(validate_mutation=False):  # Only check new lists
    SizedList[Literal[2], int]([1, 2]).append(3)

with RuntimeOptions.scoped(validate=False):  # For everything
    SizedList[Literal[3], int](["a"])
```

### What checks cost

A check adds a few microseconds to creating an array or a small container, or to calling a function under `enforce_shapes`.
For arrays it doesn't depend on their size.
Containers take longer with more items, mostly for nested ones such as `list[int]`.

Two things help in a hot loop:

- Make an alias once, outside of the loop, as in `Vector3 = TypedNDArray[tuple[Literal[3]]]`.
  Subscripting the type each time makes it about 1.5 times slower.
- Enter `scoped(validate=False)` once, around the loop.

`benchmarks/run.py` in the repository times all of these.

---
name: typingkit
description: Write Python code with typingkit, which checks NumPy array shapes and dtypes, container lengths and item types, and the arguments of functions, at runtime from type hints. Use when code imports typingkit, or when adding shape-typed arrays or fixed-length containers to a project that has it.
---

# Using typingkit

Put sizes in the type, then call the type to check a value.

```python
from dataclasses import dataclass
from typing import Literal

import numpy as np
from typing_extensions import TypeVar

from typingkit.core import (
    AtLeast,
    SizedList,
    SizedTuple,
    TypedDataclass,
)
from typingkit.numpy import TypedNDArray, enforce_types

# Sizes are TypeVars, with this bound and default
N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)
```

## Which type to use

| Need                                          | Use                                                                                    |
| --------------------------------------------- | -------------------------------------------------------------------------------------- |
| An array with a known shape                   | `TypedNDArray[tuple[N, Literal[3]]]`                                                   |
| Any number of leading dimensions              | `TypedNDArray[tuple[*Batch, D]]`, or `tuple[*tuple[int, ...], D]` if they don't matter |
| Its dtype too                                 | `TypedNDArray[tuple[N], np.dtype[np.float64]]`                                         |
| Arguments and results of a function           | `@enforce_types`                                                                       |
| Fields of a dataclass, which may share a size | `TypedDataclass`, or `TypedDataclass[T]`                                               |
| A list, dict, set or deque with checks        | `SizedList`, `SizedDict`, `SizedSet`, `SizedDeque`                                     |
| The same, but immutable                       | `SizedTuple`, `SizedFrozenDict`, `SizedFrozenSet`                                      |
| A range of sizes                              | `AtLeast`, `AtMost`, `Between`                                                         |

A size is `Literal[3]` for exactly 3, `Literal[3, 4]` for either, and `int` or a TypeVar for any.

## Arrays

```python
Points = TypedNDArray[tuple[N, Literal[2]], np.dtype[np.float64]]

points = Points(np.zeros((5, 2)))  # Passes
Points(np.zeros((5, 3)))  # Raises: ShapeError


@enforce_types
def matvec(
    a: TypedNDArray[tuple[M, N]], x: TypedNDArray[tuple[N]]
) -> TypedNDArray[tuple[M]]:
    return TypedNDArray(a @ x)


a = TypedNDArray(np.ones((2, 3)))
matvec(a, TypedNDArray(np.ones(3)))  # Passes
matvec(a, TypedNDArray(np.ones(4)))  # Raises: DimensionError
```

`*Batch` is any number of dimensions, the same in the whole call.
The TypeVars after it can't have a default:

```python
from typing import TypeVarTuple

Batch = TypeVarTuple("Batch")
D = TypeVar("D", bound=int)


@enforce_types
def mean(x: TypedNDArray[tuple[*Batch, D]]) -> TypedNDArray[tuple[*Batch]]:
    return TypedNDArray(x.mean(axis=-1))


mean(TypedNDArray(np.ones((8, 5, 3))))  # Passes
```

For sizes that may be broadcast, write `D | Literal[1]`, and `*Broadcast[*Batch]` with `Broadcast` from `typingkit.numpy.dims`.

Use `np.dtype[np.floating]` or `np.dtype[np.integer]` to accept any float or integer.
With a TypeVar, as in `np.dtype[F]`, all arrays in a call have the same dtype, and so has the result.

For PyTorch and JAX, use `TypedTensor` from `typingkit.torch` and `TypedArray` from `typingkit.jax` in the same way.
They check a tensor and return that same object.
Type checkers follow shapes through operations on them, as they do for `TypedNDArray`.
Dtypes are NumPy's: `np.dtype[np.float32]` for `torch.float32`.

## Functions

`@enforce_types` checks every annotation, of parameters and the result:

```python
@enforce_types
def zeros(n: N, name: str) -> TypedNDArray[tuple[N]]:
    return TypedNDArray(np.zeros(n))


zeros(3, "a")  # Passes
zeros(3, 4)  # Raises: AnnotationError
```

- Sizes with the same TypeVar have to agree, in arrays, `Sized` containers and dataclasses, also inside a `list`, `tuple` or `dict`.
  `n: N` has to be the size `N` too.
- In a method, the TypeVars of the class keep their sizes for the instance.
- To check a class, decorate its methods.
- `checker` says what checks the types that aren't typingkit's: `"builtin"`, `"beartype"`, `"typeguard"`, a function, or `None` for nothing.
  `rules=Rules(bool_as_int=False)`, from `typingkit.checkers`, says what it accepts.
- For a whole project, set `runtime-type-checker` and `rules` under `[tool.typingkit]` in `pyproject.toml`, or in a `typingkit.toml`.
  A published library has to call `typingkit.checkers.configure(__name__, runtime_type_checker=...)` in its `__init__.py` instead.

## Containers

```python
xs = SizedList[int, int]([1, 2])
xs.append(3)  # Passes
xs.append("a")  # Raises: ItemError
SizedList[int, "int"]([1])  # Raises: TypeError, so write types without quotes

SizedTuple[Literal[2], str](["a"])  # Raises: LengthError
SizedList[AtLeast[Literal[1]], int]([])  # Raises: LengthError
```

Items such as `list[int]` or `dict[str, int]` are checked inside too.
A list with a fixed length can't grow or shrink, but its items can be replaced.

## Dataclasses

```python
@dataclass(frozen=True)
class Batch(TypedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: TypedNDArray[tuple[N]]


Batch(TypedNDArray(np.zeros((4, 2))), TypedNDArray(np.zeros(4)))  # Passes
Batch(TypedNDArray(np.zeros((4, 2))), TypedNDArray(np.zeros(5)))  # Raises: SizeError
```

Fields without a size are checked too:

```python
@dataclass(frozen=True)
class Config(TypedDataclass):
    rate: float
    name: str = ""


Config(0.1, "a")  # Passes
Config("a")  # Raises: AnnotationError
```

## Common mistakes

- An annotation alone checks nothing.
  `x: Points = array` runs no check, but `x = Points(array)` does.
- Sizes are types, not numbers: write `tuple[Literal[3]]`, not `tuple[3]`.
- Type checkers know the shape after operators, `T`, `@` and reductions such as `sum(axis=0)`.
  They don't after functions such as `np.exp`, or `reshape`, so wrap those results in the type you expect.
- Results of NumPy operations aren't checked at runtime, unless wrapped, given to `check_type`, or returned from an `@enforce_types` function.
- A class of your own that extends `RuntimeGeneric` is checked when subscripted, as in `Curve[int](...)`.
  A bare `Curve2D(...)` is checked only if it fixes a type argument, as in `class Curve2D(Curve[Literal[2]])`.
- `TypedDataclass` needs the `@dataclass` decorator.
  Setting a field later checks its type, but doesn't compare its size to other fields.
- An alias made with `type Vector[N] = ...` works in annotations, but can't be called.
  Use `Vector = TypedNDArray[tuple[N]]` for that.
- Computed sizes such as `Add[N, Literal[1]]`, from `typingkit.numpy.dims`, are checked only at runtime.
- `TypedList` and `TypedDict` were the names of `SizedList` and `SizedDict` before 0.3.0.
  They are gone now.
  Don't use them.
- `enforce_shapes` and `SizedDataclass` were removed.
  Use `enforce_types` and `TypedDataclass`.
  Use `enforce_types`, or `enforce_types(checker=None)` to check only arrays, `Sized` containers and sizes.
- Under `jax.jit`, numbers are tracers, so put `@enforce_types` above `@jax.jit`.
- To check a whole package without decorators, call `install_import_hook("my_package")` from `typingkit.checkers` before it is imported, or run `pytest --typingkit-packages=my_package`.
- To check a value inside of a function, use `check_type(value, TypedNDArray[tuple[N]])` from `typingkit.core`, which returns the value.
  With `@enforce_types` on the function, sizes are compared to its arguments, and new ones are kept for the rest of the call.
  `fits_type` gives a `bool` instead.
  Don't use `isinstance`, which fails for such types.
- For TensorFlow and MLX there are `typingkit.tensorflow` and `typingkit.mlx`.
  For another library, subclass `ArrayCheck[ShapeT, DTypeT]` from `typingkit.arrays`, with `array_type = library.Array`.
- To reuse a shape with more dimensions in front, write `type Image[*Batch] = TypedNDArray[tuple[*Batch, H, W]]`, or `Batched[Image, N]` for a type that you can't change.
- In `typingkit.jax`, `Key[()]` is a random key, and `ScalarLike` a number that `jax.jit` may trace.
- For nested containers of arrays, such as parameters and gradients, use `PyTree[Leaf, S]` from `typingkit.core`.
  Those with the same `S` have the same structure, and `TypedNDArray[tuple[*PerLeaf[*Shape]]]` gives each leaf a shape of its own.
- To limit a value, use `Positive`, `Positive[int]`, `NonNegative`, `Probability` or `NonEmpty[str]` from `typingkit.values`, which needs `typingkit[annotated-types]`.
  For others, write `Annotated[int, Ge(1), Le(9)]` with the rules of `annotated_types`.
  For the numbers in an array, use `AllFinite[Vector[N]]`, `AllPositive`, `Probabilities`, or `Annotated[Vector[N], All(Ge(0))]`.
  Those read the whole array in each call.
- A generator is checked while it runs.
  A `TypeVar` is one size in all items of `Iterator[...]`, so write `int` for one that differs.
- A function that is given for `Callable[[int], str]` has to take that many arguments, and its annotations have to fit.
- Put `@enforce_types` on the implementation of a function with `@overload`, not on the overloads.
  The result then has to be what the overload that was called says.
- To test a function with random arguments that fit its types, use `@given(arguments(func))` from `typingkit.strategies`, which needs `typingkit[hypothesis]`.
  Write `AllFinite[...]` if it isn't for `NaN` and infinity.
- To see which sizes are known in a function, print `current_sizes()` from `typingkit.core`.
- Checks cost time.
  In a hot loop, use plain arrays, or `with RuntimeOptions.scoped(validate=False):`.
  `TYPINGKIT_DISABLE=1` in the environment turns everything off.

Errors come from `typingkit.core` (`LengthError`, `ItemError`, `SizeError`, `AnnotationError`) and `typingkit.numpy` (`ShapeError`, `RankError`, `DimensionError`, `DTypeError`).

See the [full guide](https://ashrithsagar.github.io/typingkit/) for more.

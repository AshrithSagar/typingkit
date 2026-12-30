# Coming from jaxtyping

[jaxtyping](https://docs.kidger.site/jaxtyping/) checks the same things as typingkit, but writes shapes as strings.
Here is one function in both:

```py
from beartype import beartype
from jaxtyping import Float, jaxtyped

@jaxtyped(typechecker=beartype)
def project(x: Float[np.ndarray, "batch n"], w: Float[np.ndarray, "n k"]) -> Float[np.ndarray, "batch k"]:
    return x @ w
```

```python
from typing import Any, Literal, TypeVarTuple

import numpy as np
from typing_extensions import TypeVar

from typingkit.core import enforce_types
from typingkit.numpy import TypedNDArray

Batch = TypeVar("Batch", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
K = TypeVar("K", bound=int, default=int)

Matrix = TypedNDArray[tuple[Batch, N], np.dtype[np.floating]]


@enforce_types
def project(x: Matrix[Batch, N], w: Matrix[N, K]) -> Matrix[Batch, K]:
    return Matrix[Batch, K](x @ w)


project(np.ones((2, 3)), np.ones((3, 4)))  # Passes
project(np.ones((2, 3)), np.ones((5, 4)))  # Raises: DimensionError
```

The result needs its sizes too.
`Matrix(x @ w)` alone is `Matrix[Batch, N]`, and `N` is 3 in the first call, not 4.

## Which one to use

typingkit is for you if you want:

- Type checkers that see the shapes, and find a wrong one [before the code runs](type-checkers.md).
  To them, `Float[Array, "n"]` is only an `Array`.
- Shapes that are ordinary types, which can be named, reused and renamed by an editor.
- Checks that take less time, [about a tenth in most functions](performance.md#next-to-jaxtyping).
- More than arrays: [lists and dicts with a length](containers.md), and [generators](checking-functions.md#generators) that are checked while they run.

jaxtyping is the better choice if you want:

- A library that is stable and widely used.
  typingkit is still experimental, and its names may change.
- Short annotations, without a `TypeVar` for each size.
- To return `x @ w` as it is.
  With typingkit, type checkers want `Matrix[Batch, K](x @ w)`, as NumPy doesn't say what shape that has.
- Sizes from a value, as in `"{self.width}"`, or arrays of `Any` library in one annotation, which typingkit doesn't have.
- Python 3.11, as typingkit needs 3.12.

If all of your code runs inside of `jax.jit`, speed is no reason to change.
Both only check while JAX traces a function, and compiled code has no checks at all.

They can be used in the same project, so you can move one module at a time.

## Shapes

`N`, `M` and `K` are each a `TypeVar`, and `Batch` in `*Batch` a `TypeVarTuple`.
The type of the array comes first, such as `TypedNDArray[tuple[...]]` or `TypedTensor[tuple[...]]`.

| jaxtyping           | typingkit                                       |                                                                             |
| ------------------- | ----------------------------------------------- | --------------------------------------------------------------------------- |
| `"n"`               | `tuple[N]`                                      | The same size everywhere in the call                                        |
| `"3"`, `"rgb=3"`    | `tuple[Literal[3]]`                             | A fixed size. A name for it can be a `type` alias                           |
| `""`                | `tuple[()]`                                     | No dimensions                                                               |
| `"_"`, `"_n"`       | `tuple[int]`                                    | Any size                                                                    |
| `"..."`             | `tuple[int, ...]`                               | Any shape                                                                   |
| `"... n"`           | `tuple[*tuple[int, ...], N]`                    | Any dimensions before it                                                    |
| `"*batch n"`        | `tuple[*Batch, N]`                              | The same ones everywhere                                                    |
| `"#n"`              | `tuple[N \| Literal[1]]`                        | [May be broadcast](arrays.md#broadcasting)                                  |
| `"*#batch"`         | `tuple[*Broadcast[*Batch]]`                     | From `typingkit.numpy.dims`                                                 |
| `"n+1"`, `"m*n"`    | `tuple[Add[N, Literal[1]]]`, `tuple[Mul[M, N]]` | [Computed](arrays.md#computed-dimensions)                                   |
| `"?n"`              | `tuple[*PerLeaf[N]]`                            | One for [each leaf of a PyTree](pytrees.md#sizes-of-each-leaf)              |
| `Float[Image, "n"]` | `Batched[Image, N]`                             | [More dimensions](arrays.md#adding-dimensions-to-a-type) in front of a type |
| `"{self.width}"`    |                                                 | Doesn't exist. Compare it in the function                                   |

## Dtypes

They are the second argument, and those of NumPy for every library:

| jaxtyping               | typingkit                                                    |
| ----------------------- | ------------------------------------------------------------ |
| `Shaped`                | Leave it out                                                 |
| `Float`                 | `np.dtype[np.floating]`                                      |
| `Float32`, `Int64`, ... | `np.dtype[np.float32]`, ...                                  |
| `Int`, `UInt`           | `np.dtype[np.signedinteger]`, `np.dtype[np.unsignedinteger]` |
| `Integer`               | `np.dtype[np.integer]`                                       |
| `Real`                  | `np.dtype[np.floating \| np.integer]`                        |
| `Num`                   | `np.dtype[np.number]`                                        |
| `Inexact`, `Complex`    | `np.dtype[np.inexact]`, `np.dtype[np.complexfloating]`       |
| `Bool`                  | `np.dtype[np.bool]`                                          |

## PyTrees

| jaxtyping                | typingkit                      |
| ------------------------ | ------------------------------ |
| `PyTree[float]`          | `PyTree[float]`                |
| `PyTree[float, "S"]`     | `PyTree[float, S]`             |
| `PyTree[float, "S T"]`   | `PyTree[float, tuple[S, T]]`   |
| `PyTree[float, "S ..."]` | `PyTree[float, tuple[S, Any]]` |
| `PyTree[float, "... S"]` | `PyTree[float, tuple[Any, S]]` |

[Those of typingkit](pytrees.md) also work without JAX.

## JAX

[`typingkit.jax`](pytorch-and-jax.md#random-keys) has these too:

| jaxtyping                         | typingkit                      |
| --------------------------------- | ------------------------------ |
| `Key[Array, ""]`                  | `Key[()]`                      |
| `PRNGKeyArray`                    | `AnyKey[()]`                   |
| `Scalar`, `ScalarLike`            | `Scalar`, `ScalarLike`         |
| `ArrayLike`                       | `jax.typing.ArrayLike`         |

## Checks

| jaxtyping                                             | typingkit                                     |
| ----------------------------------------------------- | --------------------------------------------- |
| `@jaxtyped(typechecker=beartype)`                     | `@enforce_types`                              |
| The same on a dataclass                               | [`TypedDataclass`](containers.md) as its base |
| `isinstance(x, Float[Array, "n"])`                    | `fits_type(x, Vector[N])`                     |
| `assert isinstance(...)`                              | `check_type(x, Vector[N])`                    |
| `install_import_hook("package", "beartype.beartype")` | `install_import_hook("package")`              |
| `pytest --jaxtyping-packages=...`                     | `pytest --typingkit-packages=...`             |
| `%load_ext jaxtyping`                                 | `%load_ext typingkit`                         |
| `print_bindings()`                                    | `print(current_sizes())`                      |
| `JAXTYPING_DISABLE=1`                                 | `TYPINGKIT_DISABLE=1`                         |

typingkit has a checker of its own, so it doesn't need another library.
`enforce_types(checker="beartype")` uses [beartype for ordinary types](checking-functions.md#choosing-a-checker).

What else is different:

- All items of a list are checked.
  beartype looks at one of them, so `list[int]` with a wrong item in it may pass.
- Each mistake has an error of its own, such as `DimensionError`, `RankError` and `DTypeError`, rather than one `TypeCheckError`.
- In a class, a `TypeVar` can be [a size of the instance](checking-functions.md#in-methods), which all of its methods share.

The tables of shapes, dtypes and PyTrees are [tested](https://github.com/AshrithSagar/typingkit/blob/main/tests/other_libraries/test_jaxtyping.py) with jaxtyping 0.3: both accept and refuse the same arrays.

# Other array libraries

These work like [`typingkit.torch` and `typingkit.jax`](pytorch-and-jax.md): calling a type checks an array and returns that same one, and `enforce_types` knows the type too.

| Library    | Import                                            |
| ---------- | ------------------------------------------------- |
| TensorFlow | `from typingkit.tensorflow import TypedTensor`    |
| MLX        | `from typingkit.mlx import TypedArray`            |
| Any other  | [Your own type](#any-other-library), in two lines |

Install them with `pip install "typingkit[tensorflow]"` or `"typingkit[mlx]"`.
On Linux, MLX also needs `mlx[cpu]` or `mlx[cuda]`.
For any other library, install that yourself.

Dtypes are those of NumPy, so `np.dtype[np.float32]` stands for `tf.float32` and `mx.float32`.
`np.dtype[np.floating]` includes `bfloat16`.

Type checkers see the shape you write, but don't follow it through operations as they do for PyTorch and JAX.

## TensorFlow

```py
import tensorflow as tf

from typingkit.tensorflow import TypedTensor, enforce_types

@tf.function
@enforce_types
def project(x: TypedTensor[tuple[M, N]], weights: TypedTensor[tuple[N]]) -> TypedTensor[tuple[M]]:
    return tf.linalg.matvec(x, weights)
```

In a `tf.function`, this runs while TensorFlow traces it.
A size may not be known then, such as with `tf.TensorSpec([None, 3])`.
It isn't checked, but the others are.
Put `@enforce_types` above `@tf.function` to check each call instead.

A `tf.Variable` isn't a `tf.Tensor`.

## Any other library

Say what the class of the arrays is:

```python
from typing import Literal

import numpy as np

from typingkit.arrays import ArrayCheck, DTypeT, ShapeT


class Buffer:  # Stands for the array of a library, such as cupy.ndarray
    def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
        self.shape = shape
        self.dtype = dtype


class TypedBuffer(ArrayCheck[ShapeT, DTypeT]):
    array_type = Buffer


Points = TypedBuffer[tuple[int, Literal[2]], np.dtype[np.float32]]

Points(Buffer((5, 2), "float32"))  # Passes
Points(Buffer((5, 3), "float32"))  # Raises: DimensionError
Points(Buffer((5, 2), "int8"))  # Raises: DTypeError
```

Arrays need a `shape` and a `dtype`.
A dtype that isn't one of NumPy goes by its name, such as `library.float32`.
If yours has these in another way, override `shape_of` or `numpy_dtype`:

```python
class Lazy:
    def __init__(self, sizes: list[int | None]) -> None:
        self.sizes = sizes


class TypedLazy(ArrayCheck[ShapeT, DTypeT]):
    array_type = Lazy

    @classmethod
    def shape_of(cls, array: Lazy) -> tuple[int | None, ...]:
        return tuple(array.sizes)  # None for a size that isn't known yet


TypedLazy[tuple[Literal[2], Literal[3]]](Lazy([2, None]))  # Passes
TypedLazy[tuple[Literal[2], Literal[3]]](Lazy([4, None]))  # Raises: DimensionError
```

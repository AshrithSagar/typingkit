# typingkit.numpy

Checks for NumPy arrays.
For an introduction, see [Arrays](../arrays.md).

## Arrays

::: typingkit.numpy.TypedNDArray

::: typingkit.numpy.enforce_shapes

`enforce_types` is that of [typingkit.core](core.md#functions).

### `Shaped`

Makes an array with sizes written as plain numbers, and an optional dtype.

```python
import numpy as np

from typingkit.numpy import Shaped

Shaped[2, 3].float64([[1, 2, 3], [4, 5, 6]])  # Passes, and converts to float64
Shaped[2, 3](np.zeros((3, 2)))  # Raises: DimensionError
```

## Dimensions

`typingkit.numpy.dims` has these, for [computed dimensions](../arrays.md#computed-dimensions):

| Operator                              | Size                                                 |
| ------------------------------------- | ---------------------------------------------------- |
| `Add[A, B]`, `Sub[A, B]`, `Mul[A, B]` | `A + B`, `A - B`, `A * B`                            |
| `Pow[A, B]`, `Squared[A]`, `Cubed[A]` | `A ** B`, `A ** 2`, `A ** 3`                         |
| `Log[A, B]`, `Log2[A]`, `Log10[A]`    | The logarithm of `A`, which has to be a whole number |
| `Neg[A]`, `PlusOne[A]`, `MinusOne[A]` | `-A`, `A + 1`, `A - 1`                               |

To define an operator, subclass `UnaryOp` or `BinaryOp` and implement `expr`:

```python
from typingkit.numpy.dims import Arg1, UnaryOp

class Half(UnaryOp[Arg1]):
    @classmethod
    def expr(cls, args: tuple[Arg1]) -> int:
        return args[0] // 2
```

## Options

::: typingkit.numpy.NDArrayOptions

## Errors

::: typingkit.numpy.ShapeError

::: typingkit.numpy.RankError

::: typingkit.numpy.DimensionError

::: typingkit.numpy.DTypeError

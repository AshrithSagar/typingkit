# Testing

If a function has types, a test can make up its arguments.
`typingkit.strategies` does that with [Hypothesis](https://hypothesis.readthedocs.io), which tries many random values and shows the simplest ones that fail:

```shell
pip install "typingkit[hypothesis]"
```

```python
from typing import Any

import numpy as np
from hypothesis import given
from typing_extensions import TypeVar

from typingkit.core import enforce_types
from typingkit.numpy import TypedNDArray
from typingkit.strategies import arguments
from typingkit.values import AllFinite

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

@enforce_types
def center(x: TypedNDArray[tuple[M, N]]) -> TypedNDArray[tuple[M, N]]:
    return TypedNDArray(x - x.mean(axis=1))  # Should have keepdims=True

@given(arguments(center))
def test_center(arguments: dict[str, Any]) -> None:
    center(**arguments)

test_center()  # Raises: ValueError or DimensionError, for an x of shape (2, 1)
```

There is nothing to compare the result to here.
The types say what it has to be, and `enforce_types` checks that.
Your test can check more, such as that `center(**arguments).mean(axis=1)` is close to 0.

## Arguments

`arguments(func)` makes a `dict` of the arguments of `func`, by name, which go together:

- The same TypeVar is the same size everywhere, so `matrix: Matrix[M, N], vector: Vector[N]` can be multiplied, and `n: N` is that size.
  It is the same [dtype](arrays.md#the-same-dtype) too.
- A parameter with a default is left out sometimes, and `*args` and `**kwargs` always.
- If there are [overloads](checking-functions.md#overloads), the arguments are for one of them.
- `arguments(model.fit)` is for a method, and follows the sizes that `model` has already.

For parameters that need something else, give strategies of your own:

```python
from hypothesis import strategies as st

def train(x: AllFinite[TypedNDArray[tuple[M, N]]], rate: float, name) -> None: ...

@given(arguments(train, {"rate": st.floats(0, 1), "name": st.just("a")}))
def test_train(arguments: dict[str, Any]) -> None:
    train(**arguments)

test_train()
```

## Values

`from_type` makes values of one type:

```python
from typing import Literal

from typingkit.strategies import from_type

@given(from_type(TypedNDArray[tuple[N, N, Literal[3]], np.dtype[np.uint8]]))
def test_image(image: Any) -> None:
    assert image.shape[0] == image.shape[1]

test_image()
```

It knows arrays, `Sized` containers, dataclasses, and any of those inside of others.
Everything else comes from [`hypothesis.strategies.from_type`](https://hypothesis.readthedocs.io/en/latest/reference/strategies.html).
Arrays can be of NumPy, PyTorch, JAX, TensorFlow or MLX.

## Which numbers

Arrays have any number that their dtype has.
For a float, that includes `NaN`, infinity and very large ones, as the type allows them.
If your function isn't for those, let its type [say so](values.md#arrays), as `AllFinite` does above, or `Annotated[..., All(Ge(0), Le(255))]`.

Sizes that can be anything are from 1 to 5.
To try others, such as empty arrays, give a strategy for them:

```python
@given(arguments(center, sizes=st.integers(0, 3)))
def test_empty(arguments: dict[str, Any]) -> None: ...

test_empty()
```

## What it can't make

These raise a `TypeError`, unless you give a strategy for the parameter:

- A parameter without an annotation, or one that can only be given by position.
- A `PyTree`, and a `tuple` such as `tuple[int, *tuple[str, ...]]`.
- Arrays of other libraries, and dtypes that NumPy doesn't have, such as `bfloat16`.

If a [rule](values.md#your-own) is hard to meet by chance, such as a `Predicate` of your own, Hypothesis says that it can't find enough values.

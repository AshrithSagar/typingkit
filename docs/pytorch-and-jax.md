# PyTorch and JAX

`typingkit.torch` and `typingkit.jax` check the shapes and dtypes of tensors and arrays, with the same types as for NumPy.
Install them with `pip install "typingkit[torch]"` or `"typingkit[jax]"`.

```python
from typing import Literal

import numpy as np
import torch
from typing_extensions import TypeVar

from typingkit.torch import TypedTensor, enforce_types

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

Points = TypedTensor[tuple[N, Literal[2]], np.dtype[np.float32]]

points = Points(torch.zeros(5, 2))  # Passes
Points(torch.zeros(5, 3))  # Raises: DimensionError
Points(torch.zeros(5, 2, dtype=torch.float64))  # Raises: DTypeError
```

## You get your own tensor back

Unlike `TypedNDArray`, there is no new kind of tensor.
Calling `Points(x)` checks `x`, and returns that same object:

```python
x = torch.zeros(5, 2, requires_grad=True)

assert Points(x) is x
```

So nothing else changes: gradients, devices and speed are those of PyTorch.
A list or NumPy array isn't converted, but raises a `TypeError`.

It also means that `isinstance(x, TypedTensor)` is `False`.
Use `torch.Tensor` for that.

## Functions and dataclasses

[`enforce_types`](checking-functions.md) and [`TypedDataclass`](containers.md#dataclasses) work as they do for NumPy, and can mix all of these:

```python
class Linear(torch.nn.Module):
    @enforce_types
    def forward(
        self, x: TypedTensor[tuple[N]], weights: TypedTensor[tuple[M, N]]
    ) -> TypedTensor[tuple[M]]:
        return weights @ x

Linear()(torch.ones(3), torch.ones(2, 3))  # Passes
Linear()(torch.ones(4), torch.ones(2, 3))  # Raises: DimensionError
```

## Type checkers

Type checkers follow the shapes of a `TypedTensor` or `TypedArray` through operations on it:

```python
from typing import reveal_type

a = TypedTensor[tuple[Literal[2], Literal[3]], np.dtype[np.float32]](torch.ones(2, 3))

reveal_type(a * 2 + a)  # TypedTensor[tuple[Literal[2], Literal[3]], dtype[float32]]
reveal_type(a @ a.T)  # TypedTensor[tuple[Literal[2], Literal[2]], dtype[float32]]
reveal_type(a.mean(dim=0))  # TypedTensor[tuple[Literal[3]], dtype[float32]]
reveal_type(a.unsqueeze(0).softmax(dim=-1))  # TypedTensor[tuple[Literal[1], Literal[2], Literal[3]], ...]
```

They report products of sizes that can't match, such as `a @ a`.
The [table for NumPy](type-checkers.md#shapes-in-type-checkers) applies here too, with these differences:

- Reductions without a `dim` or `axis` give a tensor with the shape `()`.
- In PyTorch, `max`, `min` and `median` with a `dim` give both `values` and `indices` a shape.
- In PyTorch, the shape also stays known through `clone`, `detach`, `to`, `float`, `exp`, `relu`, `softmax` and others like them.
- `reshape` and `view` only tell the number of dimensions.

Anything else gives a plain `torch.Tensor` or `jax.Array`: functions such as `torch.cat` and `jnp.exp`, indexing, modules, or an operation with a plain tensor.
Wrap the result in the type you expect, which also checks it.

## Dtypes

PyTorch has no types for its dtypes, so use those of NumPy: `np.dtype[np.float32]` stands for `torch.float32`.
`np.dtype[np.floating]` accepts any float, `torch.bfloat16` included.
For only that one, there is `np.dtype[bfloat16]`, with `bfloat16` from `typingkit.torch`.

JAX uses NumPy's dtypes anyway.
For `bfloat16`, use `np.dtype[jnp.bfloat16]`.

## JAX

```python
import jax
import jax.numpy as jnp

from typingkit.jax import TypedArray

Vector3 = TypedArray[tuple[Literal[3]]]

@jax.jit
def normalize(x: jax.Array) -> jax.Array:
    x = Vector3(x)
    return x / jnp.linalg.norm(x)

normalize(jnp.ones(3))  # Passes
normalize(jnp.ones(4))  # Raises: DimensionError
```

Under `jax.jit`, the check runs while JAX traces the function, which is once for each shape.
The compiled function has no trace of it.
Under `jax.vmap`, it sees the shape of one example.

`jax.jit` also traces plain numbers, so a function inside of it doesn't get a `float`:

```python
from typingkit.jax import enforce_types

@jax.jit
@enforce_types
def scale(x: TypedArray[tuple[N]], by: float) -> TypedArray[tuple[N]]:
    return x * by

scale(jnp.ones(3), 2.0)  # Raises: AnnotationError
```

Annotate it as `ScalarLike` instead, which is a number, or an array without dimensions:

```python
from typingkit.jax import ScalarLike

@jax.jit
@enforce_types
def scale_by(x: TypedArray[tuple[N]], by: ScalarLike) -> TypedArray[tuple[N]]:
    return x * by

scale_by(jnp.ones(3), 2.0)  # Passes
```

Or put `@enforce_types` above `@jax.jit`, which checks each call.
`Scalar` is only an array without dimensions, and `Scalar[np.dtype[np.float32]]` also says its dtype.
For numbers and arrays of any shape, there is `jax.typing.ArrayLike`.

### Random keys

`Key` stands for the keys of `jax.random.key`, with the dimensions that there are of them:

```python
from typingkit.jax import Key

@enforce_types
def noise(key: Key[()], x: TypedArray[tuple[N]]) -> TypedArray[tuple[N]]:
    return x + jax.random.normal(key, x.shape)

key = jax.random.key(0)

noise(key, jnp.ones(3))  # Passes
noise(jax.random.split(key, 2), jnp.ones(3))  # Raises: RankError, as that is a Key[N]
```

`AnyKey` also takes those of the older `jax.random.PRNGKey`, which are arrays of numbers.

## What doesn't work

- `torch.compile` runs the check, but outside of the compiled code, so `fullgraph=True` raises an error.
  Check the tensors around the compiled function instead, as in `enforce_types(torch.compile(f, fullgraph=True))`.

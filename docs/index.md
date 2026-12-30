# typingkit

Array shapes and container sizes in Python types, checked at runtime and by type checkers.

```python
from typing import Literal

import numpy as np
from typing_extensions import TypeVar

from typingkit.numpy import TypedNDArray, enforce_types

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

Vector = TypedNDArray[tuple[N]]
Matrix = TypedNDArray[tuple[M, N]]


@enforce_types
def apply(matrix: Matrix[M, N], vector: Vector[N]) -> Vector[M]:
    return Vector[M](matrix @ vector)


rotation = Matrix[Literal[2], Literal[2]]([[0, -1], [1, 0]])

apply(rotation, Vector([1, 2]))  # Passes
apply(rotation, Vector([1, 2, 3]))  # Raises: DimensionError
```

A `TypedNDArray` is a NumPy array.
Apart from the checks, operations on it give the same results, and it works in other libraries that take arrays.

typingkit is experimental, so any release may change behaviour.
The [changelog](changelog.md) marks changes that may break code.

## Installation

Requires Python 3.12 or later.

```shell
pip install "typingkit[numpy]"
```

Or, with [uv](https://docs.astral.sh/uv/):

```shell
uv add "typingkit[numpy]"
```

Each part that needs another library has an extra, which installs a version that works:

| Install                      | For                                                                                                                                  |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `typingkit[numpy]`           | [Arrays](arrays.md): `typingkit.numpy`                                                                                               |
| `typingkit[torch]`           | [Tensors](pytorch-and-jax.md): `typingkit.torch`                                                                                     |
| `typingkit[jax]`             | [JAX arrays](pytorch-and-jax.md#jax): `typingkit.jax`                                                                                |
| `typingkit[tensorflow]`      | [TensorFlow](other-arrays.md#tensorflow): `typingkit.tensorflow`                                                                     |
| `typingkit[mlx]`             | [MLX](other-arrays.md): `typingkit.mlx`                                                                                              |
| `typingkit[annotated-types]` | [Values](values.md), such as `Positive`: `typingkit.values`                                                                          |
| `typingkit[beartype]`        | [Checking functions](checking-functions.md#choosing-a-checker) with beartype                                                         |
| `typingkit[typeguard]`       | The same with typeguard                                                                                                              |
| `typingkit`                  | [Containers](containers.md), [checking functions](checking-functions.md), [your own generics](runtime-generics.md): `typingkit.core` |

To use several, write them as `typingkit[numpy,beartype]`.

## Coding agents

The package includes a [skill](https://github.com/AshrithSagar/typingkit/blob/main/src/typingkit/.agents/skills/typingkit/SKILL.md) that teaches coding agents to use it.
To add it to your project, run this where typingkit is installed:

```shell
uvx library-skills
```

For Claude Code, add `--claude`.

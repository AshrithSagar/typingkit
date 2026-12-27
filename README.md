# typingkit

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Python strong typing suite, along with Typed NumPy: Static shape typing and runtime shape validation.

> [!WARNING]
> Experimental & WIP.
> See the [documentation](https://ashrithsagar.github.io/typingkit/) for more details.

## Installation

<details>

<summary>Install uv (optional, recommended)</summary>

Install [`uv`](https://docs.astral.sh/uv/), if not already.
See its [installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

It is recommended to use `uv`, as it will automatically install the dependencies in a virtual environment.
If you don't want to use `uv`, skip to the next step.

**TL;DR:** Just run

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

</details>

<details>

<summary>Install the package</summary>

Requires Python 3.12+.
Each part that needs another library has an extra, which installs a version that works:

| Install              | For                                                                          |
| -------------------- | ---------------------------------------------------------------------------- |
| `typingkit[numpy]`   | `typingkit.numpy`: `TypedNDArray`, `enforce_shapes`                          |
| `typingkit[torch]`   | `typingkit.torch`: `TypedTensor`                                             |
| `typingkit[jax]`     | `typingkit.jax`: `TypedArray`                                                |
| `typingkit`          | `typingkit.core`: `SizedList` and other containers, and your own generics    |

```shell
# Using uv
uv add "typingkit[numpy]"

# Or with pip
pip3 install "typingkit[numpy]"
```

To install from the latest commit:

```shell
uv add "typingkit[numpy] @ git+https://github.com/AshrithSagar/typingkit.git@main"
```

</details>

## Usage

```python
from typing import Any, Literal, TypeAlias

import numpy as np
from typing_extensions import TypeVar  # or from typing, on Python 3.13+
from typingkit.numpy import TypedNDArray as NDArray

# Shape variables are just regular TypeVars
N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)

# Create aliases such as these, or use TypedNDArray directly
Vector: TypeAlias = NDArray[tuple[N], np.dtype[Any]]
Matrix: TypeAlias = NDArray[tuple[M, N], np.dtype[Any]]

v1 = Vector([1, 2, 3])  # Passes
v2 = Vector([4, 5, 6, 7])  # Also passes

v3 = NDArray[tuple[int]]([[8, 9]])
# Fails, since expected 1D array but passed in a 2D array

# Literal types also work
v4 = Vector[Literal[3]]([1, 2, 3])  # Passes
v5 = Vector[Literal[3]]([4, 5, 6, 7])  # Fails

v6 = Vector[Literal[3, 4]]([4, 5, 6, 7])  # Passes
# Allowed shapes are either (3,) or (4,)
```

Apart from the checks, a `TypedNDArray` is a drop-in replacement for a NumPy array.
Operations on it give the same results, and it works in other libraries that take arrays.

See the [documentation](https://ashrithsagar.github.io/typingkit/) for more, such as [containers](https://ashrithsagar.github.io/typingkit/containers/), [PyTorch and JAX](https://ashrithsagar.github.io/typingkit/pytorch-and-jax/), and [what isn't checked](https://ashrithsagar.github.io/typingkit/limitations/).

### With coding agents

The package includes a [skill](https://github.com/AshrithSagar/typingkit/blob/main/src/typingkit/.agents/skills/typingkit/SKILL.md) that teaches coding agents to use it.
To add it to your project, run this where typingkit is installed:

```shell
uvx library-skills
```

For Claude Code, add `--claude`.

## License

This project falls under the [MIT License](https://github.com/AshrithSagar/typingkit/blob/main/LICENSE).

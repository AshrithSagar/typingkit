# typingkit

[![PyPI](https://img.shields.io/pypi/v/typingkit)](https://pypi.org/project/typingkit/) [![Python](https://img.shields.io/pypi/pyversions/typingkit)](https://pypi.org/project/typingkit/) [![Tests](https://github.com/AshrithSagar/typingkit/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/AshrithSagar/typingkit/actions/workflows/tests.yml) [![Docs](https://img.shields.io/badge/docs-website-blue)](https://ashrithsagar.github.io/typingkit/) [![License](https://img.shields.io/github/license/AshrithSagar/typingkit)](https://github.com/AshrithSagar/typingkit/blob/main/LICENSE)

[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![basedpyright](https://img.shields.io/badge/basedpyright-checked-42b983)](https://docs.basedpyright.com) [![Mypy](https://img.shields.io/badge/mypy-strict-2a6db2)](https://mypy-lang.org)

Python strong typing suite, along with Typed NumPy: Static shape typing and runtime shape validation.

**[Documentation](https://ashrithsagar.github.io/typingkit/)** · [PyPI](https://pypi.org/project/typingkit/) · [Changelog](https://ashrithsagar.github.io/typingkit/changelog/)

> [!WARNING]
> Experimental & WIP.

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

| Install                                 | For                                                                                                                                                  |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `typingkit[numpy]`                      | `typingkit.numpy`: `TypedNDArray`                                                                                                                    |
| `typingkit[torch]`                      | `typingkit.torch`: `TypedTensor`                                                                                                                     |
| `typingkit[jax]`                        | `typingkit.jax`: `TypedArray`                                                                                                                        |
| `typingkit[tensorflow]`                 | `typingkit.tensorflow`: `TypedTensor`                                                                                                                |
| `typingkit[mlx]`                        | `typingkit.mlx`: `TypedArray`                                                                                                                        |
| `typingkit[annotated-types]`            | `typingkit.values`: `Positive`, `Probability` and others                                                                                             |
| `typingkit[hypothesis]`                 | `typingkit.strategies`: random values from types, for tests                                                                                          |
| `typingkit[beartype]`                   | `enforce_types(checker="beartype")`                                                                                                                  |
| `typingkit[typeguard]`                  | `enforce_types(checker="typeguard")`                                                                                                                 |
| `typingkit[pyrefly]`, `typingkit[mypy]` | [More static checks](https://ashrithsagar.github.io/typingkit/type-checkers/#support-for-one-type-checker), for those who use only this type checker |
| `typingkit`                             | `typingkit.core`: `SizedList` and other containers, `enforce_types`, and your own generics                                                           |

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

`enforce_types` checks the arguments and the result of a function, and that their sizes agree:

```python
from typingkit.core import enforce_types

@enforce_types
def multiply(matrix: Matrix[M, N], vector: Vector[N], name: str = "") -> Vector[M]:
    return Vector[M](matrix @ vector)

matrix = Matrix([[1, 2, 3], [4, 5, 6]])

multiply(matrix, v1)  # Passes
multiply(matrix, v2)  # Fails, since the matrix has 3 columns but the vector 4 items
multiply(matrix, v1, 5)  # Fails, since the name should be a str
```

Apart from the checks, a `TypedNDArray` is a drop-in replacement for a NumPy array.
Operations on it give the same results, and it works in other libraries that take arrays.

See the [documentation](https://ashrithsagar.github.io/typingkit/) for more, such as [containers](https://ashrithsagar.github.io/typingkit/containers/), [checking functions](https://ashrithsagar.github.io/typingkit/checking-functions/), [PyTorch and JAX](https://ashrithsagar.github.io/typingkit/pytorch-and-jax/), and [what isn't checked](https://ashrithsagar.github.io/typingkit/limitations/).

### A whole package

Check every function of a package, without a decorator on each:

```python
from typingkit.checkers import install_import_hook

install_import_hook("my_package")  # Before it is imported
```

Or only while its tests run, with `pytest --typingkit-packages=my_package`.

### Tests

Types can make up the arguments for a test too, with sizes that go together:

```python
from hypothesis import given
from typingkit.strategies import arguments

@given(arguments(multiply))
def test_multiply(arguments):
    multiply(**arguments)  # Any matrix, and a vector that it can be multiplied with
```

See [testing](https://ashrithsagar.github.io/typingkit/testing/).

### Speed

Checking a call with two arrays takes about 1 µs, the same for ten numbers as for a billion, and nothing is skipped.
That is as fast as checks written by hand, and about 10 times faster than jaxtyping with beartype for most functions.
See [performance](https://ashrithsagar.github.io/typingkit/performance/) for a comparison, and for when checks aren't worth it.
If you use jaxtyping now, there is [a page about moving](https://ashrithsagar.github.io/typingkit/coming-from-jaxtyping/).

### With coding agents

The package includes a [skill](https://github.com/AshrithSagar/typingkit/blob/main/src/typingkit/.agents/skills/typingkit/SKILL.md) that teaches coding agents to use it.
To add it to your project, run this where typingkit is installed:

```shell
uvx library-skills
```

For Claude Code, add `--claude`.

## License

This project falls under the [MIT License](https://github.com/AshrithSagar/typingkit/blob/main/LICENSE).

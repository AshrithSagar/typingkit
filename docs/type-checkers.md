# Type checkers

The same types that are checked at runtime also work in static type checkers.
Mypy, Pyright, basedpyright, ty, Pyrefly and zuban agree on them, and are all tested.

## Shapes in type checkers

Type checkers follow shapes through common operations, without running the code:

```python
from typing import Literal, reveal_type

import numpy as np

from typingkit.numpy import TypedNDArray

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
| `@`                                             | The shape, for up to 3 dimensions                                           |
| `T`, `mT` and `transpose()`                     | The shape, for up to 3 dimensions                                           |
| `sum`, `mean`, `max` and others, with an `axis` | The shape, for 2 and 3 dimensions                                           |
| Functions such as `np.exp`, and `reshape`       | Not the shape. Wrap the result in the type you expect, which also checks it |

Without an `axis`, reductions give a scalar, such as `np.float64`.

Type checkers report products of sizes that can't match, which also fail at runtime:

```python
a @ a  # Raises: ValueError
```

Mypy's message mentions `ndarray[tuple[Never, ...]]`, but means that the sizes differ.

A size that is an `int` could be any, so it is never reported.
Where Python's type system can't express the result, the types say less rather than guess.

## Support for one type checker

Everything above works in every type checker, and is what typingkit recommends.
Some can do more with shapes, but in a way that others don't understand.
typingkit works with these too, if you choose to:

|                                     | Pyrefly                                                   | Mypy                                                  |
| ----------------------------------- | --------------------------------------------------------- | ----------------------------------------------------- |
| What you get                        | Sizes such as `N * 4`, which Pyrefly and typingkit check  | `Add[N, Literal[1]]` and others are evaluated by mypy |
| Install                             | `typingkit[pyrefly]`                                      | `typingkit[mypy]`                                     |
| Turn on                             | `type-checker = "pyrefly"` in the settings of typingkit   | `plugins` in the settings of mypy                     |
| In other type checkers              | Errors for these annotations                              | These sizes are `Any`, as without the plugin          |
| Checked at runtime                  | NumPy arrays, in functions with `enforce_types`           | Yes, also without the plugin                          |

Both are experimental, and may change or be removed in any release.
Installing an extra turns nothing on.

### Pyrefly

[Pyrefly](https://pyrefly.org/en/docs/tensor-shapes/) can compute with sizes, in annotations of its own.
It does so without running the code.
With this setting, `enforce_types` checks the same annotations at runtime:

```toml
[tool.typingkit]
type-checker = "pyrefly"
```

A published library calls `configure("my_library", type_checker="pyrefly")` instead, as for [other settings](checking-functions.md#in-a-library).

```py
from __future__ import annotations

import numpy as np
from shape_extensions import Int, IntVar

from typingkit.core import enforce_types

@enforce_types
def windows[N: IntVar, K: IntVar](x: np.ndarray[[N]], k: Int[K]) -> np.ndarray[[N - K + 1, K]]:
    return np.lib.stride_tricks.sliding_window_view(x, k)
```

For Pyrefly itself to follow the shapes, also install `pyrefly-numpy-stubs` where you run it.
Without the setting, `enforce_types` warns about a function with sizes such as `N: IntVar`.

- `N * 2` needs `from __future__ import annotations`, or Python 3.14.
  Else write `IntVar[N] * 2`.
- `*S`, for an `S: IntTuple`, always needs the former.
  Else write `*Elements[S]`.
- Only NumPy arrays are checked.
  `shape_extensions` drops the shape from `Tensor[[N, 3]]` and `jax.Array[[N, 3]]` at runtime, so typingkit can't see it.
- `check_type`, and the fields of a `TypedDataclass`, don't know them yet.
- An `Int[N * 2]` takes any `int`, while `Int[N]` is compared to `N`.
- With `pyrefly-numpy-stubs`, Pyrefly loses the dtype of a new `TypedNDArray`.
  So use one style or the other in a project for now.

### Mypy

`typingkit.mypy_plugin` evaluates the [operators for dimensions](arrays.md#computed-dimensions) in mypy.
Avoid it unless your project uses mypy only: other type checkers can't do the same, so they won't agree with it.

```toml
[tool.mypy]
plugins = ["typingkit.mypy_plugin"]
```

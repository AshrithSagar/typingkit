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

## Mypy plugin (experimental)

`typingkit.mypy_plugin` evaluates the [operators for dimensions](arrays.md#computed-dimensions) in mypy.
Avoid it unless your project uses mypy only: other type checkers can't do the same, so they won't agree with it.
It may change or be removed in any release.

```toml
[tool.mypy]
plugins = ["typingkit.mypy_plugin"]
```

# Limitations

What typingkit doesn't check, or can't, and what to do about it.

```python
from typing import Annotated, Any, Literal

import numpy as np

from typingkit.core import SizedList
from typingkit.numpy import TypedNDArray

Vector3 = TypedNDArray[tuple[Literal[3]]]
Pair = SizedList[Literal[2], int]
```

## At runtime

### Only calls are checked

An annotation checks nothing by itself:

```python
unchecked: Vector3 = np.ones(4)  # Passes: this is only for type checkers

checked = Vector3(np.ones(4))  # Raises: DimensionError
```

Neither does a class that has no type arguments, such as `TypedNDArray(...)` or `SizedList(...)`.
Those that it gives to the class it extends do count:

```python
class Point(TypedNDArray[tuple[Literal[3]]]): ...

Point(np.ones(4))  # Raises: DimensionError
```

### Results of operations aren't checked

Arrays are checked when they are made.
Slices, views and the results of NumPy functions are not, and can have any shape.
They may also be plain arrays.
Wrap the result, or return it from a function with `@enforce_shapes`:

```python
v = Vector3(np.ones(3))

v[:2]  # Passes: a TypedNDArray of another shape
Vector3(v[:2])  # Raises: DimensionError
```

### Containers become builtins again

Changes to a container are checked, such as `append`.
Slices and `+` give a plain `list`, as for any class that extends it:

```python
pair = Pair([1, 2])

assert type(pair[:1]) is list
assert type(pair + [3]) is list
```

Calling the method of the builtin class goes around the checks, as in `list.append(pair, 3)`.

### Checks of items look into builtin containers only

`SizedList[int, list[int]]` checks every item of each list.
Iterators, and classes other than the builtin containers, are only checked to be of the right class.
What can't be told at runtime is accepted, such as whether an object fits a `Protocol` without `@runtime_checkable`.

## In type checkers

### There is no arithmetic on sizes

Python's type system can't add integers.
So sizes such as `Add[N, Literal[1]]` or `AtLeast[Literal[1]]` are `Any` to type checkers, and are checked only at runtime.
For the same reason, they can't follow shapes through `reshape` or concatenation.

### NumPy functions lose the shape

Operators and methods of a `TypedNDArray` have types of their own, as listed in [Type checkers](type-checkers.md#shapes-in-type-checkers).
Functions such as `np.exp` have those of NumPy, which don't keep the shape.

### Type checkers differ

The rules for operations are tested with Mypy, Pyright, basedpyright, ty, Pyrefly and zuban, which agree on them.
They may still word a type or an error differently.
Pycroscope can't follow them yet.

## How it is built

`X[int](...)` works because `RuntimeGeneric` returns its own kind of alias from `__class_getitem__`.
Python documents that method for making types only, and not for changing what calling them does.
It works on every supported version, and the tests run on each of them, but a future version of Python could change it.

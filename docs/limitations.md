# Limitations

What typingkit doesn't check, or can't, and what to do about it.

```python
from typing import Annotated, Any, Literal

import numpy as np

from typing_extensions import TypeVar

from typingkit.core import SizedList, enforce_types
from typingkit.numpy import TypedNDArray

N = TypeVar("N", bound=int, default=int)

Vector3 = TypedNDArray[tuple[Literal[3]]]
Vector = TypedNDArray[tuple[N]]
Pair = SizedList[Literal[2], int]
```

## At runtime

### Only calls are checked

An annotation checks nothing by itself:

```python
unchecked: Vector3 = np.ones(4)  # Passes: this is only for type checkers

checked = Vector3(np.ones(4))  # Raises: DimensionError
```

[`check_type`](checking-functions.md#inside-a-function) does the same for any type.

A class that has no type arguments checks nothing either, such as `TypedNDArray(...)` or `SizedList(...)`.
Those that it gives to the class it extends do count:

```python
class Point(TypedNDArray[tuple[Literal[3]]]): ...

Point(np.ones(4))  # Raises: DimensionError
```

### Results of operations aren't checked

Arrays are checked when they are made.
Slices, views and the results of NumPy functions are not, and can have any shape.
They may also be plain arrays.
Wrap the result, or return it from a function with `@enforce_types`:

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
What can't be told at runtime is accepted.

For a `Protocol`, an object needs all of its methods and attributes, also without `@runtime_checkable`.
Their types aren't compared, nor what the methods take:

```python
from typing import Protocol

class HasArea(Protocol):
    def area(self) -> float: ...

class Named:
    def area(self) -> str:
        return "large"

@enforce_types
def paint(shape: HasArea) -> None: ...

paint(Named())  # Passes, though its area is a str
paint(3)  # Raises: AnnotationError, as an int has no method `area`
```

### Types in quotes work in annotations only

A container can't tell what a type in quotes stands for when it is made, so it raises a `TypeError`:

```python
SizedList[int, "int"]([1])  # Raises: TypeError
```

Write it without quotes.
For a type that is only defined later, or that refers to itself, use a `type` statement, which isn't evaluated until it is needed:

```python
type Item = Node

class Nodes(SizedList[int, Item]): ...

class Node: ...

Nodes([Node()])  # Passes
Nodes([1])  # Raises: ItemError
```

In the annotations of a function with `@enforce_types`, quotes are fine.

### Names that don't exist at runtime

`enforce_types` reads the annotations on the first call.
It raises a `NameError` if one of them isn't there, such as a class that is imported under `if TYPE_CHECKING`.
Import it outside of that, or with a `lazy import` on Python 3.15 or later.
In a `TypedDict`, such a name turns off the checks of its keys and values instead.

Annotations in quotes, and all of them with `from __future__ import annotations`, can use the same names as others: those of the module, of the functions and classes around the function, and the type parameters of those classes.
One thing is missing: a name that is defined later in a function, if that has returned before the first call.

```python
def make():
    @enforce_types
    def func(x: "Later") -> None: ...

    class Later: ...

    return func

make()(1)  # Raises: NameError
```

Define it before the function, or leave out the quotes on Python 3.14 or later.
A class can always be used in its own methods.

Quotes inside a `type` alias, or in the bound of a `TypeVar`, can only use the names of the module.

### Sizes that an instance is made with

Python keeps the type arguments of `Model[Literal[3]]()` on the instance, but only after its `__init__`.
For classes that extend `Generic` and not `RuntimeGeneric`, this means:

- A wrong size in `__init__` raises an error in the next method that is called, and not in `__init__`.
- Frozen dataclasses, and classes with `__slots__`, don't have them, so their methods accept any size at first.
- The default of a TypeVar isn't used for `Model()`.

A copy of an instance has the size that this was made with, but not one that a method has set.

A class that gives its parent more than `*Batch`, as in `class Child(Parent[Literal[2], *Batch])`, keeps the sizes of its own methods apart from those of the parent.

### Rules about values

[Rules](values.md) such as `Gt(0)` are for a single value, and raise a `TypeError` for an array, where `All(Gt(0))` is needed.
The numbers in an array aren't checked while JAX or TensorFlow compiles a function.
Type checkers ignore them.
In place of a size, as in `SizedList[Annotated[int, Gt(0)], int]`, they do nothing.
Use `AtLeast[Literal[1]]` there.

### Dataclasses

`dataclasses.replace(pair, right="a")` makes a new object without type arguments, also if `pair` was made by `Pair[int](...)`.
So `right` may have any type that the class allows.

An `InitVar` isn't checked, as it isn't a field.

### What `enforce_types` doesn't check

It checks what a function is given and returns, but not:

- The items of iterators that a function is given, as looking at them would use them up.
  Those that a [generator](checking-functions.md#generators) yields are checked.
- The result of a function whose decorator returns something else, such as `@contextmanager`.
- Sizes in a tuple of varying length, as in `tuple[Vector[N], *tuple[int, ...]]`.
  So `shape: tuple[*Batch, N]` takes any numbers.
- Whether an `int` is the size in `Add[N, Literal[1]]` or `AtMost[Literal[3]]`.
  A parameter with such an annotation takes any `int`.
- Overloads with another decorator, such as `@deprecated`, apart from `@classmethod` and `@staticmethod`.
  Python may forget some of those.
- `P.args` and `P.kwargs`.
- `Self` in the field of a dataclass, or in `check_type`.
  In the annotations of a [method](checking-functions.md#self), it is checked.
- `SizedSequence` and `SizedMapping`, which are for type checkers.
- The sizes of arrays and containers inside a `TypedDict`.
  A plain array is refused there, so make it a `TypedNDArray`.
- A recursive type alias below its first level, if it is written as a string or has types of typingkit in it.
  Sizes are still compared at any depth in the latter.

```python
@enforce_types
def first(values: tuple[Vector[N], *tuple[int, ...]], other: Vector[N]) -> None: ...

first((np.ones(2), 1), np.ones(3))  # Passes, though N is 2 and 3
```

### Functions that look at who called them

`enforce_types` puts a function of its own around yours.
So a function that looks at its caller, such as with `sys._getframe(1)`, sees typingkit instead, as with most decorators.
With `install_import_hook`, use `@typing.no_type_check` for those.

### `@beartype` doesn't check shapes

`@beartype` by itself only checks that a value is a `TypedNDArray`, and not its shape or dtype.
Use [`enforce_types(checker="beartype")`](checking-functions.md#choosing-a-checker) for both.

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

For [`*Batch`](arrays.md#any-number-of-dimensions):

- ty reports an error for `@enforce_types` on a function with a `TypeVarTuple`.
- Pyrefly doesn't take `*Batch` as the argument of an alias, as in `Images[*Batch, N]`.
  Write the shape in full, as in `TypedNDArray[tuple[*Batch, N]]`.
- A `TypeVarTuple` can't be limited to integers.
  So type checkers no longer report a shape such as `tuple[str]`, which raises a `TypeError` at runtime.

## How it is built

`X[int](...)` works because `RuntimeGeneric` returns its own kind of alias from `__class_getitem__`.
Python documents that method for making types only, and not for changing what calling them does.
It works on every supported version, and the tests run on each of them, but a future version of Python could change it.

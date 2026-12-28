# Runtime generics

`RuntimeGeneric` is what the arrays and containers in typingkit are built on.
Extend it to make your own classes check themselves against their type arguments.

`typing.Generic` forgets the type arguments of a class: `Box[int]("a")` runs without a complaint.
With `RuntimeGeneric`, the class gets to see them:

```python
from typing import Any, Literal

from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric, get_runtime_args

T = TypeVar("T")


class Box(RuntimeGeneric[T]):
    def __init__(self, value: T) -> None:
        self.value = value

    def __runtime_generic_validate__(self, alias: Any) -> None:
        (item_type,) = get_runtime_args(alias)
        if isinstance(item_type, type) and not isinstance(self.value, item_type):
            raise TypeError(f"expected {item_type.__name__}, got {self.value!r}")


Box[int](1)  # Passes
Box[int]("a")  # Raises: TypeError
Box("a")  # Passes, as there are no type arguments to check against
```

## How it works

`Box[int]` is an alias, which remembers `int`.
Calling it does the following:

1. Creates the object, with `__new__` and `__init__`.
   Inside of those, the TypeVars of the class stand for the type arguments, so `SizedList[int, T]` is a list of `int` there.
2. Calls `__runtime_generic_validate__` with the alias.
3. Does the same for the children: attributes that are a `RuntimeGeneric` too, and have an annotation in the class.

Before that, the type arguments themselves are checked against the bounds and constraints of the TypeVars.
So `SizedList[str, int]([1])` raises a `TypeError`, as a length has to be an `int`.

An object is only checked once.
If a check raises, the caller never gets the object.

## Hooks

| Method                                       | Override it to                                                      |
| -------------------------------------------- | ------------------------------------------------------------------- |
| `__runtime_generic_validate__(alias)`        | Check the object, and raise if it is wrong                          |
| `__runtime_generic_iter_children__(mapping)` | Yield `(value, type)` for children that aren't annotated attributes |

`mapping` has the type argument of each TypeVar.
Most classes need only the first one.

Here, the children are the items of a list, which the default doesn't look into:

```python
class Stack(RuntimeGeneric[T]):
    def __init__(self, *boxes: Box[T]) -> None:
        self.boxes = boxes

    def __runtime_generic_iter_children__(self, mapping: Any) -> Any:
        for box in self.boxes:
            yield box, Box[mapping[T]]


Stack[int](Box(1), Box(2))  # Passes
Stack[int](Box(1), Box("a"))  # Raises: TypeError
```

## Reading type arguments

`typing.get_args` only returns what is between the brackets.
`get_runtime_args` also follows the classes that a class extends, and fills in defaults:

```python
from typingkit.core import SizedDict, get_runtime_mapping, resolve_runtime_annotation


class IntBox(Box[int]): ...


assert get_runtime_args(IntBox) == (int,)
assert get_runtime_args(SizedDict[Literal[2], str]) == (Literal[2], str, Any)

assert get_runtime_mapping(Box[int])[T] is int
assert resolve_runtime_annotation(list[T], Box[int]) == list[int]
```

`is_runtime_specialised` tells whether every TypeVar has been given a type.

## Options

A class can have options, which the classes that extend it inherit.
Extend `RuntimeOptions` to add your own:

```python
from dataclasses import dataclass

from typingkit.core import RuntimeOptions


@dataclass(frozen=True)
class RangeOptions(RuntimeOptions):
    allow_empty: bool = False


class Range(RuntimeGeneric[T], options=RangeOptions()):
    def __init__(self, low: int, high: int) -> None:
        self.low, self.high = low, high

    def __runtime_generic_validate__(self, alias: Any) -> None:
        options = self.__runtime_generic_options__()
        if self.low == self.high and not options.allow_empty:
            raise ValueError("empty range")


class LooseRange(Range[T], options=RangeOptions(allow_empty=True)): ...


Range[int](1, 1)  # Raises: ValueError
LooseRange[int](1, 1)  # Passes

with RangeOptions.scoped(allow_empty=True):
    Range[int](1, 1)  # Passes
```

Every class has these two:

- `validate`: turns all checks off if `False`.
- `propagate`: leaves the children alone if `False`.

From strongest to weakest, options come from:

1. `scoped()`, for a block of code.
   It only affects classes with that kind of options, so `RuntimeOptions.scoped()` affects all of them.
   Other threads and async tasks aren't affected.
2. `set_global_default_runtime_options()`, which can only turn things off.
3. `options=` of the class.

## See also

- [Limitations](limitations.md) lists what isn't checked.
- [Arrays](arrays.md) and [Containers](containers.md) cover what is built on this.
- [Checking functions](checking-functions.md#in-methods) shows how the methods of such a class are checked.

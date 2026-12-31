# Containers

`typingkit.core` has containers that check their length and item types.
Each one is a subclass of its builtin, except `SizedFrozenDict`.

| Type                                  | Builtin                                                        |
| ------------------------------------- | -------------------------------------------------------------- |
| `SizedList[Length, Item]`             | `list`                                                         |
| `SizedTuple[Length, Item]`            | `tuple`                                                        |
| `SizedDict[Length, Key, Value]`       | `dict`                                                         |
| `SizedDeque[Length, Item]`            | `collections.deque`                                            |
| `SizedSet[Length, Item]`              | `set`                                                          |
| `SizedFrozenSet[Length, Item]`        | `frozenset`                                                    |
| `SizedFrozenDict[Length, Key, Value]` | A read-only `Mapping`, as `frozendict` is only in Python 3.15+ |

```python
from typing import Literal

from typingkit.core import SizedDict, SizedList, SizedTuple

SizedList[Literal[3], int]([1, 2, 3])  # Passes
SizedList[Literal[3], int]([1, 2])  # Raises: LengthError
SizedList[Literal[2], int]([1, "a"])  # Raises: ItemError

SizedTuple[Literal[2], int | str]([1, "a"])  # Passes
SizedDict[Literal[1], str, int]({"a": 1})  # Passes
SizedDict[Literal[1], str, int]({1: "a"})  # Raises: ItemError
```

Items that are builtin containers are checked inside too:

```python
SizedList[int, list[int]]([[1, 2], [3]])  # Passes
SizedList[int, list[int]]([[1, "a"]])  # Raises: ItemError
SizedDict[int, str, tuple[int, ...]]({"a": (1, 2)})  # Passes
```

Every item is looked at, so this takes longer for large nested data.
The keys and values of a `TypedDict` are checked too.
Iterators, and containers other than the builtin ones, aren't looked into.

## Type aliases

Sizes, items, shapes and dtypes can use `type` statements, `Annotated` and `NewType`.

```python
from typing import Annotated

import numpy as np

from typingkit.numpy import TypedNDArray

type Triple = Literal[3]
type Name = Annotated[str, "Shown to users"]

SizedList[Triple, Name](["a", "b", "c"])  # Passes
SizedList[Triple, Name](["a"])  # Raises: LengthError
TypedNDArray[tuple[Triple]](np.zeros(4))  # Raises: DimensionError
```

A `type` alias of a whole class works as an annotation, such as in a function under `enforce_types`, but can't be called.
To call it, make it with a plain assignment, as in `Vector = TypedNDArray[tuple[N]]`.

## Changing a container

The type decides which changes are allowed.
A change that doesn't fit raises an error, and leaves the container as it was.

```python
# Any length: grows like a list, but only with the right items
numbers = SizedList[int, int]([1, 2])
numbers.append(3)  # Passes
numbers.append("a")  # Raises: ItemError

# Fixed length: items can be replaced, but not added or removed
point = SizedList[Literal[2], int]([1, 2])
point[0] = 5  # Passes
point.append(3)  # Raises: LengthError

# Without type arguments, it behaves like a list
anything = SizedList([1, 2])
anything.append("a")  # Passes
```

Type checkers also report `append` and the other resizing methods on a list with a fixed length.

## Limits on the length

```python
from typingkit.core import AtLeast, AtMost, Between

NonEmpty = SizedList[AtLeast[Literal[1]], int]
NonEmpty([1, 2])  # Passes
NonEmpty([])  # Raises: LengthError

top3 = SizedList[AtMost[Literal[3]], int]([1, 2])
top3.append(3)  # Passes
top3.append(4)  # Raises: LengthError

SizedTuple[Between[Literal[2], Literal[4]], int]([1, 2, 3])  # Passes
SizedTuple[Literal[2, 4], int]([1, 2, 3])  # Raises: LengthError
```

They work as array dimensions too, as in `TypedNDArray[tuple[AtLeast[Literal[1]], Literal[2]]]`.
Type checkers treat them as `Any`, so only the runtime checks them.

A `SizedDeque` with a highest length drops old items when it is full, like `deque(maxlen=...)`:

```python
from typingkit.core import SizedDeque

recent = SizedDeque[AtMost[Literal[2]], int]([1, 2])
recent.append(3)  # Passes, and drops the 1
assert list(recent) == [2, 3]
```

## Dataclasses

`TypedDataclass` checks the type of every field:

```python
from dataclasses import dataclass, field
from typing import Any

from typing_extensions import TypeVar

from typingkit.core import TypedDataclass

T = TypeVar("T", default=Any)

@dataclass
class Config(TypedDataclass):
    rate: float
    layers: list[int] = field(default_factory=list)

@dataclass(frozen=True)
class Pair(TypedDataclass[T]):
    left: T
    right: T

Config(0.1, [64, 64])  # Passes
Config(0.1, ["a"])  # Raises: AnnotationError
Pair[int](1, 2)  # Passes
Pair[int](1, "a")  # Raises: AnnotationError
Pair(1, "a")  # Passes, as T can be int | str
```

Fields are checked as [`enforce_types`](checking-functions.md) checks arguments, so sizes are compared too, and the same settings apply.
To choose a checker for one class, write `class Config(TypedDataclass, checker="beartype")`, or `rules=Rules(...)`.
Classes that extend it follow that.

A default may have another type, as in `rate: float = None`.

### Fields that share a size

Sizes that use the same TypeVar have to be equal, which needs no type arguments:

```python
N = TypeVar("N", bound=int, default=int)

@dataclass(frozen=True)
class Batch(TypedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: TypedNDArray[tuple[N]]

obs = TypedNDArray(np.zeros((4, 2)))

Batch(obs, TypedNDArray(np.zeros(4)))  # Passes, N is 4
Batch(obs, TypedNDArray(np.zeros(5)))  # Raises: SizeError
Batch[Literal[3]](obs, TypedNDArray(np.zeros(4)))  # Fails: N is 4, not 3
```

### When fields are checked

Fields are checked when an instance is created, and when one is set later:

```python
config = Config(0.1)
config.rate = "fast"  # Raises: AnnotationError
```

A size is then compared only to those that the type arguments give, as in `Batch[Literal[4]](...)`, and not to those of other fields.
So you can replace two arrays that share a size one after the other.
Changes inside of a value, such as `config.layers.append("a")`, aren't seen.
Make the field a `SizedList` for that.
A `__post_init__` of your own has to call `super().__post_init__()`.

A `Final` field can only be set once, while the others can still change:

```python
from typing import Final

@dataclass
class Run(TypedDataclass):
    seed: Final[int]
    steps: int = 0

run = Run(1)
run.steps = 10  # Passes
run.seed = 2  # Raises: FrozenInstanceError
```

This is the error of a frozen dataclass, which is an `AttributeError`.

### Moving from `SizedDataclass`

`SizedDataclass` was removed in 0.6.0.
It ignored every field without a size, such as `name: str`.
`class Batch(TypedDataclass[N], checker=None)` is the closest to it.
That still compares a few sizes that `SizedDataclass` didn't, such as those of numbers, as in `n: N`, and of arrays inside a `list`.

## Turning checks off

```python
from typingkit.core import RuntimeOptions, SizedListOptions

with SizedListOptions.scoped(validate_length=False):  # For lists only
    SizedList[Literal[3], int]([1, 2])

with SizedListOptions.scoped(validate_mutation=False):  # Only check new lists
    SizedList[Literal[2], int]([1, 2]).append(3)

with RuntimeOptions.scoped(validate=False):  # For everything
    SizedList[Literal[3], int](["a"])
```

## What checks cost

A check adds about a microsecond to creating a small container, or changing one, and more with more items.
Two things help in a hot loop:

- Make an alias once, outside of the loop, as in `Vector3 = TypedNDArray[tuple[Literal[3]]]`.
  Subscripting the type each time adds up to 1 µs.
- Enter `scoped(validate=False)` once, around the loop.

[Performance](performance.md) has numbers, also for functions and dataclasses.

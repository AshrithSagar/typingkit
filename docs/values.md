# Values

A type can also say which values are allowed, such as only positive numbers.
The names for that are in `typingkit.values`:

```shell
pip install "typingkit[annotated-types]"
```

```python
from typingkit.core import enforce_types
from typingkit.values import Positive, Probability

@enforce_types
def train(rate: Positive, epochs: Positive[int] = 10, dropout: Probability = 0.0) -> None: ...

train(0.1)  # Passes
train(0.1, 0)  # Raises: AnnotationError, as it expected a value > 0
train(0.1, dropout=1.5)  # Raises: AnnotationError
```

| Type          | Allows                                                                |
| ------------- | --------------------------------------------------------------------- |
| `Positive`    | More than 0                                                           |
| `NonNegative` | 0 or more                                                             |
| `Negative`    | Less than 0                                                           |
| `NonPositive` | 0 or less                                                             |
| `Probability` | A `float` from 0 to 1, inclusive                                      |
| `NonEmpty`    | At least one item, as in `NonEmpty[list[int]]`, or `NonEmpty[str]`    |

The first four are a `float`, which includes integers.
For only integers, write `Positive[int]`.
To type checkers, these are an ordinary `float` or `int`, so they don't report a wrong value.

## Your own

These types are short for an `Annotated` with a rule from [annotated-types](https://github.com/annotated-types/annotated-types), which other libraries such as pydantic follow too.
So you can write any other, and give it a name:

```python
from typing import Annotated

from annotated_types import Ge, IsFinite, Le, Len, LowerCase, Predicate

Port = Annotated[int, Ge(1), Le(65535)]
Pair = Annotated[list[float], Len(2, 2)]
Even = Annotated[int, Predicate(lambda n: n % 2 == 0)]

@enforce_types
def connect(port: Port, name: LowerCase[str] = "a", timeout: IsFinite[float] = 1.0) -> None: ...

connect(8080)  # Passes
connect(0)  # Raises: AnnotationError
connect(8080, "A")  # Raises: AnnotationError
```

| Rule                      | The value                                                    |
| ------------------------- | ------------------------------------------------------------ |
| `Gt`, `Ge`, `Lt`, `Le`    | Is more or less than another. `Interval` has several in one  |
| `MinLen`, `MaxLen`, `Len` | Has such a length. `Len(1, 3)` is from 1 to 3, inclusive     |
| `MultipleOf`              | Gives 0 for `value % n`, which is rarely exact for a `float` |
| `Predicate`               | Is one for which the function returns something true         |

- Anything else in an `Annotated` is ignored, such as a description, `Unit` or `Timezone`.
- `NaN` isn't more or less than anything, so each of the first four refuses it.
- `None` is allowed if the type has it, as in `Positive | None` or `Annotated[int | None, Gt(0)]`.
- If a `Predicate` raises an error, so does the call.
- Rules are checked whenever `annotated-types` is installed.
  The extra is only there to install it.

## Where they work

Anywhere that a type does, such as for the fields of a `TypedDataclass`, and items at any depth:

```python
from dataclasses import dataclass

from typingkit.core import SizedList, TypedDataclass, check_type

@dataclass
class Config(TypedDataclass):
    rate: Positive
    layers: list[Positive[int]]

Config(0.1, [64, 64])  # Passes
Config(0.1, [64, 0])  # Raises: AnnotationError

weights = SizedList[int, Probability]([0.5, 0.5])
weights.append(2.0)  # Raises: ItemError

check_type(3, Even)  # Raises: AnnotationError
```

They are checked with [beartype and typeguard](checking-functions.md#choosing-a-checker) too, which don't know them.
Then every item with a rule is looked at, also where these skip some.
A checker of your own is given the whole `Annotated`, so it has to follow the rules itself, and with `checker=None` they aren't checked.

As for other types, a default isn't checked.

## Lengths that are sizes

`Len` only looks at one value.
To compare a length to others, or to have type checkers know it, use a [size](containers.md#limits-on-the-length), as in `SizedList[AtLeast[Literal[1]], int]`.

## Arrays

`Gt(0)` is about one value, so it raises a `TypeError` for an array.
Say what all of it has to be with a `Predicate`:

```python
from typing import Any

import numpy as np
from annotated_types import Gt

from typingkit.numpy import TypedNDArray

def all_finite(x: Any) -> bool:
    return bool(np.isfinite(x).all())

Finite = Annotated[TypedNDArray[tuple[int]], Predicate(all_finite)]

check_type(np.ones(2), Finite)  # Passes
check_type(np.array([1, np.nan]), Finite)  # Raises: AnnotationError
check_type(np.ones(2), Annotated[np.ndarray, Gt(0)])  # Raises: TypeError
```

This reads the whole array in each call, so unlike checks of a shape, it takes longer for a larger one.

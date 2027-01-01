# Checking functions

`enforce_types` checks the arguments and the result of a function against its annotations, each time it is called.
The examples on this page use these imports:

```python
from typing import Any, Literal

import numpy as np
from typing_extensions import TypeVar  # or from typing, on Python 3.13+

from typingkit.checkers import Rules, configure
from typingkit.core import RuntimeGeneric, RuntimeOptions, SizedList, enforce_types
from typingkit.numpy import TypedNDArray

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)

Vector = TypedNDArray[tuple[N]]
Matrix = TypedNDArray[tuple[M, N]]
```

## Basic usage

```python
@enforce_types
def scale(vector: Vector[N], by: float, name: str = "") -> Vector[N]:
    return Vector[N](vector * by)

scale(Vector([1, 2]), 0.5)  # Passes
scale(Vector([1, 2]), "a")  # Raises: AnnotationError, as "a" isn't a float
```

Every annotated parameter is checked, and so is the result.
An `AnnotationError` is a `TypeError`.

It needs only `typingkit.core`, so it works without NumPy too.
`typingkit.numpy`, `typingkit.torch` and `typingkit.jax` also have it, to import it along with the arrays.

## Sizes

A TypeVar has to be the same size everywhere in a call:

```python
@enforce_types
def multiply(matrix: Matrix[M, N], vector: Vector[N]) -> Vector[M]:
    return Vector[M](matrix @ vector)

matrix = Matrix(np.ones((2, 3)))

multiply(matrix, Vector(np.ones(3)))  # Passes: M is 2, and N is 3
multiply(matrix, Vector(np.ones(4)))  # Raises: DimensionError, as N is 3 already
```

Inside the function, `M` and `N` stand for these sizes.
A bare `Vector` has size `N` there, as that is how the alias is written, so the result needs `Vector[M]`.

This works for arrays, `Sized` containers and each `TypedDataclass`, which can share sizes.
Their dtypes and items are checked too:

```python
@enforce_types
def score(
    points: TypedNDArray[tuple[N, Literal[2]], np.dtype[np.floating]],
    names: SizedList[N, str],
    weights: Vector[N] | None = None,
) -> None: ...

points = np.zeros((2, 2))

score(points, ["a", "b"])  # Passes
score(points, ["a"])  # Raises: SizeError
score(points, ["a", "b"], np.zeros(3))  # Raises: DimensionError
score(np.zeros((2, 2), int), ["a", "b"])  # Raises: DTypeError
```

[`*Batch`](arrays.md#any-number-of-dimensions) is the same for any number of dimensions.

A plain array or list is fine at runtime, as here.
Type checkers want a `TypedNDArray` and a `SizedList`.

### Numbers that are sizes

`n: N` has to be the size `N`:

```python
@enforce_types
def zeros(n: N) -> Vector[N]:
    return TypedNDArray(np.zeros(3))  # Should be n

zeros(3)  # Passes
zeros(4)  # Raises: DimensionError, as the result has 3 items
```

So does each number in `shape: tuple[M, N]`.
This needs an array or container of that size in the signature.
Else `n: N` is an ordinary `int`.
`list[N]` and `*args: N` are any numbers, not sizes.

### Inside other containers

Arrays and containers in a `list`, `tuple`, `dict`, `set`, `frozenset` or `deque` are checked too, every one of them:

```python
@enforce_types
def stack(rows: list[Vector[N]]) -> Matrix[int, N]:
    return Matrix[int, N](np.stack(rows))

stack([np.ones(3), np.ones(3)])  # Passes
stack([np.ones(3), np.ones(4)])  # Raises: DimensionError
```

### In methods

The TypeVars of a class keep their sizes between calls on the same instance.
Other TypeVars, and those of a plain function, get new sizes in each call.

```python
class Model(RuntimeGeneric[N]):
    @enforce_types
    def fit(self, x: Vector[N]) -> None: ...

    @enforce_types
    def pick(self, features: N) -> None: ...

model = Model[int]()
model.fit(np.ones(3))  # Passes, and N is 3 from now on
model.fit(np.ones(4))  # Raises: DimensionError
model.pick(4)  # Raises: SizeError
```

If the instance is made with a size, that holds from the start:

```python
model = Model[Literal[3]]()
model.fit(np.ones(4))  # Raises: DimensionError

model = Model[Literal[3, 4]]()
model.fit(np.ones(5))  # Raises: DimensionError
model.fit(np.ones(4))  # Passes, and N is 4 from now on
```

A number alone doesn't set the size of an instance.
Before the first `fit`, `pick` takes any `int`.

This also works for a class that extends another one, whatever its TypeVars are called:

```python
class Named(Model[M]):
    @enforce_types
    def name(self, names: SizedList[M, str]) -> None: ...

class Model3(Model[Literal[3]]): ...

named = Named[int]()
named.fit(np.ones(2))  # Passes, and M is 2 from now on
named.name(["a"])  # Raises: SizeError

Model3().fit(np.ones(4))  # Raises: DimensionError
```

### `Self`

A method that says it returns `Self` has to return an object of the same class as the instance:

```python
from typing import Self

class Shape:
    @enforce_types
    def copy(self) -> Self:
        return Shape()  # Should be type(self)()

class Square(Shape): ...

Shape().copy()  # Passes
Square().copy()  # Raises: AnnotationError, as it expected a Square
```

For a `@classmethod`, that is the class it is called on.
Other parameters may be of any class that extends the one with the method, `Shape` here.
If there is such a parameter, that goes for the result too, as the method may return it.

### Overloads

If a function has overloads, the result has to be what the one that was called says:

```python
from typing import overload

@overload
def double(x: int) -> int: ...
@overload
def double(x: str) -> str: ...
@enforce_types
def double(x: int | str) -> int | str:
    return str(x) * 2  # Wrong for an int

double("a")  # Passes
double(1)  # Raises: AnnotationError, as that overload returns an int
```

Type checkers believe what the overloads say, and hardly look at whether the function follows them.

- Only decorate the implementation, below the overloads.
- As for type checkers, the first overload that the arguments fit counts, and it is an error if they fit none.
  That goes for the sizes of arrays too, so there can be one for each number of dimensions.
- If an argument doesn't say enough, such as an empty list or a `lambda`, the result may be that of any overload that fits.
- What a generator yields is compared to the implementation only.
- This takes several microseconds more in each call.
- With `checker=None`, overloads are ignored.

### Functions as arguments

A function that is given for a `Callable[...]` has to take that many arguments, by position.
If it has annotations, their types have to fit too:

```python
from collections.abc import Callable

@enforce_types
def label(name: Callable[[int], str]) -> str:
    return name(3)

def spell(x: int) -> str:
    return "abc"[:x]

def count(x: int) -> int:
    return x

label(spell)  # Passes
label(lambda x: "a")  # Passes, as it doesn't say what it returns
label(lambda: "a")  # Raises: AnnotationError, as it takes no arguments
label(count)  # Raises: AnnotationError, as it returns an int
```

- Only the builtin checker does this.
  It never calls the function to find out, so a `lambda` that returns something else passes.
- Of types such as `list[int]`, only the `list` is compared.
  The sizes of arrays aren't.
- A `Callable[..., None]` may return anything, as nobody looks at that.
  An `async` function is refused there, as nobody would await it.
- What can't be told is accepted, such as for a function that has no signature.

### Which values

A type can also say which values are allowed, as in `rate: Positive` or `Annotated[int, Gt(0)]`.
See [Values](values.md).

## Inside a function

`check_type` checks a value where you call it, and returns it:

```python
from typingkit.core import check_type, fits_type

K = TypeVar("K", bound=int)


@enforce_types
def project(x: TypedNDArray[tuple[N]], loaded: Any) -> TypedNDArray[tuple[K]]:
    weights = check_type(loaded, TypedNDArray[tuple[N, K]])
    return TypedNDArray(x @ weights)


project(TypedNDArray(np.ones(3)), np.ones((3, 2)))  # Passes
project(TypedNDArray(np.ones(3)), np.ones((4, 2)))  # Raises: DimensionError, as N is 3
```

`N` is the size of the argument.
`K` is new, so it is kept for the rest of the call: later checks, arrays made with `K` and the result have to have that size.
In a method, the sizes of the instance count too, and are set as by an argument.

It takes any type, as in `check_type(data, dict[str, int])`, and type checkers know the type of the result.
The checker is that of the function, but `checker=None` means the builtin one here.

`fits_type` only says whether a value fits, as Python doesn't allow `isinstance` for such types:

```python
@enforce_types
def total(x: TypedNDArray[tuple[N]], weights: Any) -> float:
    if fits_type(weights, TypedNDArray[tuple[N]]):
        return float(x @ weights)
    return float(x.sum())


total(TypedNDArray(np.ones(3)), np.ones(3))  # 3.0, with weights
total(TypedNDArray(np.ones(3)), np.ones(4))  # 3.0, without
```

It keeps sizes only if the value fits.

- Sizes belong to the function that `check_type` is written in, including functions inside of it.
  A function without `enforce_types` keeps none, so there they only have to agree within one value.
- If a function uses one of these, `n: N` is always a size when `N` has `bound=int`, as an array of that size may be inside.
- While [checks are turned off](#turning-checks-off), `check_type` checks nothing.
  `fits_type` still looks at the value, but knows no sizes of the arguments then.
  So don't let a result depend on whether those agree, if you turn checks off.
- Each takes about 1 µs once a type has been checked a few times.
  Functions that don't use them aren't slower.

## Generators

A generator runs after its call, whenever an item is asked for.
The sizes of the call are in effect then, and what it yields is checked:

```python
from collections.abc import Iterator


@enforce_types
def batches(x: TypedNDArray[tuple[M, N]], size: int) -> Iterator[TypedNDArray[tuple[int, N]]]:
    for start in range(0, len(x), size):
        yield TypedNDArray(x[start : start + size])


for batch in batches(TypedNDArray(np.ones((5, 3))), 2):
    batch.shape  # (2, 3), (2, 3), then (1, 3)
```

The arguments are checked in the call itself, before the first item.
With `Generator[Item, Sent, Result]`, what is sent to it and what it returns are checked too.
`async` generators work the same.

A `TypeVar` is one size in the whole call, so also in every item.
If items may differ, as the last batch above does, write `int` for that size.

## Other rules

- A value in a union may be of any of its types.
  Its sizes are compared to others only if one of the types can be meant.
  So `Vector[N] | Matrix[M, N]` checks `N`, but `Vector[N] | np.ndarray` doesn't, as any array fits the second.
- A default that is used is checked for sizes, but not for its type, so `x: int = None` works.
- An `async` function is checked when it is awaited.
- An annotation on `*args` or `**kwargs` describes each of those arguments.
- To check a class, decorate its methods.
  Decorating the class itself raises a `TypeError`.

[Limitations](limitations.md#what-enforce_types-doesnt-check) lists what isn't checked.

## Choosing a checker

typingkit checks its own types, which are arrays, `Sized` containers, dataclasses and all sizes.
A checker checks the rest, such as `float` and `dict[str, int]`.
You can choose which one:

```python
@enforce_types(checker="beartype")
def shout(text: str) -> str:
    return text.upper()

shout("a")  # Passes
shout(1)  # Raises: AnnotationError
```

| `checker`                 | What checks the rest                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------ |
| `"builtin"`               | typingkit's own checker. The default                                                 |
| `"beartype"`              | [beartype](https://beartype.readthedocs.io), from `typingkit[beartype]`              |
| `"typeguard"`             | [typeguard](https://typeguard.readthedocs.io), from `typingkit[typeguard]`           |
| `None`                    | Nothing                                                                              |
| A function                | Your own, which takes a value and a type, and raises if they don't fit               |
| `"package.module:name"`   | The same, by its name                                                                |

The builtin checker looks at every item of a container.
beartype and typeguard skip some, which takes less time for a long list, but may miss a wrong item.
Sizes are compared for every item, whichever checker you use.

With your own function:

```python
def only_classes(value: Any, expected: Any) -> None:
    if isinstance(expected, type) and not isinstance(value, expected):
        raise ValueError(f"{value!r} isn't a {expected.__name__}")

@enforce_types(checker=only_classes)
def repeat(text: str, times: int) -> str:
    return text * times

repeat("a", 2)  # Passes
repeat("a", "b")  # Raises: AnnotationError
```

Whichever checker you use, a value that it refuses raises an `AnnotationError`.
The checker's own error is its `__cause__`.

### Rules

Checkers disagree on some values, such as whether an `int` is fine for a `float`.
`Rules` changes that:

```python
@enforce_types(rules=Rules(bool_as_int=False))
def wait(seconds: int) -> None: ...

wait(3)  # Passes
wait(True)  # Raises: AnnotationError
```

| Rule           | Says                                           | builtin                  | beartype                 | typeguard                 |
| -------------- | ---------------------------------------------- | ------------------------ | ------------------------ | ------------------------- |
| `int_as_float` | Whether an `int` is fine for a `float`         | Both, `True` if not set  | Both, `False` if not set | Only `True`               |
| `bool_as_int`  | Whether a `bool` is fine for an `int`          | Both, `True` if not set  | Both, `True` if not set  | Only `True`               |
| `items`        | Whether `"all"` items are checked, or `"some"` | Both, `"all"` if not set | Only `"some"`            | Both, `"some"` if not set |

- `items="some"` allows a checker to skip items.
  The builtin one still looks at all of them.
- A rule that the checker can't follow raises a `ConfigError`, on the first call.
- Your own function and `None` take no rules.
  Giving them some raises a `ConfigError` too.
- The items of a `Sized` container are always checked by the builtin checker, without rules.
- Inside `type[...]`, only the builtin checker follows `bool_as_int`.
- There is no rule for the integers of NumPy.
  The builtin checker accepts `np.int64(3)` for `int` and `n: N`, but beartype and typeguard refuse it.

## Settings for a project

Put them in `pyproject.toml` to use them for all of your functions:

```toml
[tool.typingkit]
runtime-type-checker = "beartype" # Or "builtin", "typeguard", "none" or "package.module:name"

[tool.typingkit.rules]
int-as-float = true
bool-as-int = false
```

Or in a `typingkit.toml`, without `tool.typingkit`:

```toml
runtime-type-checker = "beartype"

[rules]
bool-as-int = false
```

`runtime-type-checker` is what checks values while your code runs, like the `checker` of `enforce_types`.
There is also `static-type-checker`, for the [annotations of one type checker](type-checkers.md#support-for-one-type-checker).

They apply to the code of your project only.
For each function, typingkit looks for these files in the folders above its file, and uses the nearest one with settings:

- A `pyproject.toml` without `[tool.typingkit]` is skipped.
  So in a workspace, a member without settings gets those of the root.
  So does a copy of another project in one of your folders.
- A member with settings gets only its own, as files aren't merged.
  An empty `[tool.typingkit]` is enough to go back to the defaults.
- If a folder has both files, only `typingkit.toml` is used, even if it is empty.

In a notebook, it starts from the working directory.
A file is read once, so restart Python after changing it.

Packages in `site-packages` don't get these settings.
Those that you install into a folder of your project do, such as with `pip install --target vendor/`, as they count as your code.

### In a library

An installed package has neither file, so these settings are gone for those who install yours.
A published library has to call `configure` in its `__init__.py` instead:

```python
# my_library/__init__.py, where you can write __name__ for the name
configure("my_library", runtime_type_checker="beartype", rules=Rules(int_as_float=True))
```

This covers the subpackages too, and only affects functions of that package.
It has to come before the functions are first called, as they keep the settings of that call.
If it comes later, you get a `RuntimeWarning`, and only functions that weren't called yet follow it.

### Which settings win

From strongest to weakest:

1. The arguments of `enforce_types`.
2. `configure`.
3. `typingkit.toml` or `pyproject.toml`.
4. The builtin checker, with no rules set.

Each rule is looked up by itself, so an argument can change one and keep the others.
If an argument sets the checker to `None` or your own function, the rules from the weaker places are left out.

## Checking a whole package

`install_import_hook` checks every function of a package, without a decorator on each:

```python
from typingkit.checkers import install_import_hook

install_import_hook("my_package")

# import my_package  # Its functions are checked from now on
```

Call it before the package is imported.
To always check your own package, put `install_import_hook(__name__)` at the top of its `__init__.py`.
To check only what you import in one place, use it as a context manager, as in `with install_import_hook("my_package"):`.

It checks functions and methods with annotations, and the `__init__` that `@dataclass` makes, as `@enforce_types` would.
So arrays with the same `N` have to be of the same size here too.
The [settings](#settings-for-a-project) are the same, or give it a `checker` and `rules`.

These are left out:

- What has `@typing.no_type_check`, for a function or a whole class.
- Functions inside of other functions, as those are made again in each call.
  Use `@enforce_types` for them.
- Functions that Numba compiles, such as with `@njit`.
- Annotations that can't be read, such as with a name that is imported only under `if TYPE_CHECKING`.
  The other parameters are still checked, and there is one warning for each module.

If a decorator needs the code of your function itself, rather than calling it, add `@typing.no_type_check` to the function.

Importing takes about 2 ms longer for each module, as Python can't use its cache for them.

A decorator of your own wins: `@enforce_types(checker=None)` on a function checks only what that says.

### Only in tests

With pytest, there is nothing to change in your code:

```shell
pytest --typingkit-packages=my_package,another
```

Or in the settings of pytest:

```toml
[tool.pytest.ini_options]
typingkit_packages = ["my_package"]
```

### In notebooks

The functions in all cells after this one are checked, but not those that you import:

```text
%load_ext typingkit
```

## Seeing the sizes

`current_sizes` gives the sizes that are known while a function runs, to print or to use them:

```python
from typingkit.core import current_sizes


@enforce_types
def mean(x: TypedNDArray[tuple[N]]) -> float:
    print(current_sizes())  # {~N: 3}
    return float(x.sum()) / current_sizes()[N]


mean(TypedNDArray(np.ones(3)))
```

## Turning checks off

To turn off everything, set `TYPINGKIT_DISABLE=1` in the environment.
Then `enforce_types` returns your function as it is, so its calls cost nothing.
It is read once, when typingkit is imported, and nothing in the code can turn the checks on again.

To turn them off for a while:

```python
with RuntimeOptions.scoped(validate=False):
    wait(True)  # Passes
```

## Moving from `enforce_shapes`

`enforce_shapes` was removed in 0.6.0.
It ignored every annotation that isn't about arrays or `Sized` containers.
`enforce_types(checker=None)` is the closest to it:

```python
@enforce_types(checker=None)
def label(points: Matrix[M, N], names: str) -> None: ...

label(matrix, 3)  # Passes, as only typingkit's own types are checked
```

It still checks a few things that `enforce_shapes` didn't:

- `n: N` is compared to the size `N`.
- Arrays and containers inside a `list`, `dict`, `set`, `frozenset` or `deque` are checked, not only those in a `tuple`.
- `Vector[N] | Matrix[M, N]` is checked for sizes.
  On the other hand, `Vector[N] | np.ndarray` no longer is.
- The bound or constraints of a TypeVar are checked, if they are types of typingkit.

The builtin checker, beartype and typeguard also refuse a value of another kind, such as a list where an array is expected.

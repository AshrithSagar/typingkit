# `enforce_types`, checkers and rules

Status: built, for 0.5.0.
`enforce_shapes` was removed in 0.6.0, and `TypedDataclass` replaced `SizedDataclass`.
The steps are in the [plan](2026-12-28-enforce-types-plan.md).
This page says what was built, where that differs from the plan.

## Why

typingkit should be more than arrays and containers, as its name says.
What sets it apart from beartype is that the type arguments hold: `N` is the same size everywhere, at runtime and in type checkers.
Checking that a value is an `int` is a solved problem, so that part should be swappable.

## Goals

- One decorator, `enforce_types`, that does what `enforce_shapes` does and more.
- typingkit checks its own types.
  A checker, which can be swapped, checks the rest.
- Settings in `pyproject.toml` say which checker to use, and what it accepts.
- `typingkit.core` still works without NumPy, and without beartype.

## Not now

- Any number of batch axes, as in `tuple[*Batch, N]`.
  Its own design, next.
- `TypedDataclass`.
  Its own design, after that.
  It uses the same checkers.
- An import hook, axes for PyTrees, and a separate package.
- Matching an ordinary `T` between arguments.
  `list[object]` with `[1]` in it looks like `list[int]` at runtime, so this would refuse valid code.

It has failed if a project's settings change how another package behaves, or if a rule is ignored without a word.

## What it looks like

```python
from typingkit.core import enforce_types

@enforce_types
def zeros(n: N, name: str) -> Vector[N]:
    return Vector[N](np.zeros(n))

zeros(3, "a")    # Passes, and the result has to have 3 items
zeros(3, 4)      # AnnotationError: `name` should be a str
```

```python
@enforce_types(checker="beartype")
@enforce_types(checker=None)                  # Only typingkit's own types
@enforce_types(checker=my_function)           # Takes a value and a type, raises if they don't fit
@enforce_types(rules=Rules(bool_as_int=False))
```

```toml
[tool.typingkit]
checker = "beartype"      # "builtin", "beartype", "typeguard", "none" or "package.module:function"

[tool.typingkit.rules]
int-as-float = true
bool-as-int = false
```

## Who checks what

| Part                                                          | Checked by                  |
| ------------------------------------------------------------- | --------------------------- |
| Arrays, `Sized` containers, `SizedDataclass`, and their sizes | typingkit, always           |
| Everything else                                               | The checker                 |
| Items of a `Sized` container                                  | The builtin checker, always |

Before the checker sees an annotation, typingkit replaces its own types in it with the plain class of their values.
`Vector[N]` becomes `np.ndarray`, and `SizedList[N, int]` becomes `list`.
So any checker can handle them, and still refuses a `str` where an array is expected.
`Sized` containers promise that every item is checked, so they neither swap the checker nor read the settings.

## Rules

A rule that isn't set leaves the choice to the checker, which therefore keeps its usual behaviour.

| Rule           | Values            | builtin                  | beartype                 | typeguard                 |
| -------------- | ----------------- | ------------------------ | ------------------------ | ------------------------- |
| `int-as-float` | `true`, `false`   | Both, `true` if not set  | Both, `false` if not set | Only `true`               |
| `bool-as-int`  | `true`, `false`   | Both, `true` if not set  | Both, `true` if not set  | Only `true`               |
| `items`        | `"all"`, `"some"` | Both, `"all"` if not set | Only `"some"`            | Both, `"some"` if not set |

- `items = "some"` allows a checker to skip items.
  The builtin one still looks at all of them.
- A rule that the checker can't follow raises a `ConfigError`, rather than being ignored.
- A function of your own gets no rules, and `None` needs none.
  Passing `rules` along with either raises a `ConfigError`, but those in `pyproject.toml` don't.
- An unknown name raises a `ConfigError` that suggests the closest one.

Tried with beartype 0.23.1: `is_pep484_tower` gives `int-as-float`, and `hint_overrides` gives `bool-as-int`, also inside of `list[int]`.
Its strategies for checking every item can be set, but still missed a wrong last item out of 1,000.
In typeguard, `CollectionCheckStrategy.ALL_ITEMS` finds it.

## Where settings come from

From strongest to weakest:

1. `RuntimeOptions.scoped(validate=False)`, which turns everything off, as now.
2. The arguments of `enforce_types`.
3. `configure("my_package", checker=..., rules=...)`, in code.
4. `typingkit.toml`, or `[tool.typingkit]` in `pyproject.toml`.
5. The builtin checker, with no rules set.

Each rule is looked up by itself, so an argument can change one and keep the others.

The file is found from the file of the decorated function, which its globals name, and not from the working directory: the nearest of these with settings in a folder above it, without going past `site-packages`.
So settings apply to a project's own code only, even with its `.venv` inside of it.
Code without a file, such as in a notebook, uses the working directory.
Settings are read once, on the first call.

An installed package has no `pyproject.toml`.
A library that wants its settings to apply for its users has to call `configure`, which the docs must say.

## What `enforce_types` checks

- Every annotated parameter and the result.
  An unannotated one isn't checked.
- `n: N` has to equal the size `N`, if an array or container in the signature has that size, or if one has set it for the instance before.
  Otherwise it is an ordinary `int`.
  A number alone never sets the size of an instance, as that would refuse valid code in classes without arrays.
  The same goes for `shape: tuple[M, N]`, but not for `list[N]`, which is a list of any numbers.
- Arrays and containers of typingkit inside `list`, `tuple`, `dict`, `set`, `frozenset` and `deque`, every one of them, at any depth.
  Tuples of varying length, such as `tuple[Vector[N], *tuple[int, ...]]`, are left to the checker.
  Iterators aren't used up.
- An ordinary TypeVar is checked against its bound or constraints.
- Defaults are checked for sizes, as now, but aren't given to the checker, as `x: int = None` is common.
- `async`, `*args`, methods and sizes kept per instance work as in `enforce_shapes`.
- A value that fits any member of a union is accepted.
  Its sizes are compared to others only if one member can be meant.
  So `Vector[N] | Matrix[M, N]` checks `N`, and `Vector[N] | np.ndarray` doesn't, which both differ from `enforce_shapes`.
- A class raises a `TypeError`, as decorating it would replace it by a function.
- `Self`, and `P.args` and `P.kwargs`, aren't checked.
  `TypeGuard` and `TypeIs` are a `bool`.

## Errors

- Sizes, shapes and dtypes raise what they do now, such as `DimensionError`.
- A value that the checker refuses raises `AnnotationError`, a new `TypeError`, which names the parameter.
  The checker's own error is its cause.
- So `except` keeps working when the checker is swapped.
- If a checker doesn't support an annotation, its error passes through as it is.

## Fixes in the builtin checker

- `typing.TypedDict` refuses every value now.
  Check its keys and their types.
- `LiteralString` refuses every value now.
  Treat it as `str`.
- A `Protocol` without `@runtime_checkable` refuses every value now.
  Accept it, as it can't be checked.
- `type[int]` accepts `str` now.
  Check it with `issubclass`.
  **Breaking**, as containers use this too.

## `enforce_shapes`

It keeps its current behaviour, on the same code, and warns that it is deprecated, at runtime and in type checkers.
It isn't an alias, as `enforce_types` is stricter and would break code without a warning.
Release this as 0.5.0, and remove `enforce_shapes` in 0.6.0.
Now that it is removed, `Checked`, `Function` and `Call` in `core/_binding.py` can be merged with the classes in `core/_enforce.py` that extend them.

## Modules

| Path                  | Contents                                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------- |
| `typingkit/core/`     | `enforce_types`, and the code for binding sizes, which moves from `numpy/_typed/context.py` |
| `typingkit/checkers/` | `Checker`, `Rules`, `configure`, `ConfigError`, and one private module for each checker     |
| `typingkit/numpy/`    | What is about arrays, plugged into the above                                                |

- Computed sizes and the sizes in effect need no NumPy, so they move to `core`.
  `typingkit.numpy.dims` stays where it is for users.
- `np.ndarray[tuple[N], ...]` is checked now, and has to stay so.
  `typingkit.numpy` tells `core` how.
- `typingkit.numpy`, `.torch` and `.jax` export `enforce_types` too, as they do `enforce_shapes`.
- beartype and typeguard are imported only when chosen, and get an extra each.
- Importing `typingkit.core` or `typingkit.checkers` first has to work either way.

## Next to `@beartype`

Using `@beartype` itself on a function with a `TypedNDArray` annotation raises an error in beartype, even for a bare `TypedNDArray`.
It follows the classes that `TypedNDArray` extends, and can't read `np.ndarray` with TypeVars for its shape and dtype.
Naming plain `np.ndarray` in `__orig_bases__` fixes that, with beartype 0.23.1, and all tests still pass.
beartype then only checks that the value is a `TypedNDArray`, not its shape.

## Approaches

1. **A checker is a function (picked).**
   Simple, and works with any library.
   Sizes are always compared.
2. **beartype runs everything, and calls typingkit for its types.** beartype looks at some items only, so sizes in the others are never compared.
3. **Two packages.**
   The same separation, with more releases to manage.
   Modules give it too, and can be split later.

For settings:

1. **`pyproject.toml`, and `configure` for libraries (picked).**
2. **A `typingkit.toml` too.**
   Left out for now: a second place to look, for the same settings.
   Easy to add later.
3. **Settings from the working directory.**
   One project's file would change how other packages behave.

## How to know it works

- The tests of `enforce_shapes` pass for `enforce_types` too, except where it is stricter on purpose.
- Each cell of the table of rules has a test, with each checker.
- A package inside `site-packages`, in a project with settings, doesn't get them.
- `typingkit.core` imports without NumPy, beartype and typeguard.
- The benchmarks of `enforce_shapes` and the constructors don't get slower.
- Every type checker agrees that decorating keeps the signature.

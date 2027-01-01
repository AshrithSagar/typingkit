# Changelog

Everything in typingkit is experimental for now, so any release may change behaviour.
Changes that may break code are marked with **Breaking**.

## Unreleased

- Rename the setting `checker` to [`runtime-type-checker`](https://ashrithsagar.github.io/typingkit/checking-functions/#settings-for-a-project), in settings files and as `configure(..., runtime_type_checker=...)`.
  The old name still works, with a warning, and will be removed in 0.7.0.
  The argument of `enforce_types` is still `checker`.
- Experimental: add the setting [`static-type-checker = "pyrefly"`](https://ashrithsagar.github.io/typingkit/type-checkers/#support-for-one-type-checker), also as `configure(..., static_type_checker="pyrefly")`.
  `enforce_types` then checks the annotations that only Pyrefly knows, as in `np.ndarray[[N, 4 * M]]`.
- Add the extras `typingkit[pyrefly]`, and `typingkit[mypy]` for the mypy plugin.
- Add `FloorDiv` to `typingkit.numpy.dims`.

## 0.6.6

- **Breaking**: a TypeVar for a dtype, as in `np.dtype[F]`, has to be [the same dtype](https://ashrithsagar.github.io/typingkit/arrays/#the-same-dtype) in all arrays of a call, and in the result.
  Before, `float32` and `float64` were both accepted for one `F`.
- **Breaking**: check [`Self`](https://ashrithsagar.github.io/typingkit/checking-functions/#self) in the annotations of methods, which accepted anything before.
- **Breaking**: a [`Final` field](https://ashrithsagar.github.io/typingkit/containers/#when-fields-are-checked) of a `TypedDataclass` can only be set once, and the type in `Final[...]` is checked, which was ignored before.
- **Breaking**: a [`Protocol`](https://ashrithsagar.github.io/typingkit/limitations/#checks-of-items-look-into-builtin-containers-only) without `@runtime_checkable` is checked by the builtin checker, which accepted anything for it.
  A value needs all of its methods and attributes.
- **Breaking**: the builtin checker compares a function that is given for a [`Callable[[int], str]`](https://ashrithsagar.github.io/typingkit/checking-functions/#functions-as-arguments) to that: how many arguments it takes, and the types in its annotations.
  Before, any function was accepted.
- **Breaking**: `enforce_types` compares the result of a function to that of [the `@overload`](https://ashrithsagar.github.io/typingkit/checking-functions/#overloads) that the arguments are for.
  Arguments that fit none are refused.
- Add `typingkit.strategies`, which makes the arguments for a [test of a function](https://ashrithsagar.github.io/typingkit/testing/) from its types with Hypothesis, for which there is the extra `typingkit[hypothesis]`.
- Functions with a `Literal` in their signature are checked about 3 times faster, and those with a `Protocol` about 1.6 times.
- Fix a `TypeError` on the first call of a function that has an annotation in quotes, if `torch.compile` had made the code around it.

## 0.6.5

- **Breaking**: check the rules of [annotated-types](https://github.com/annotated-types/annotated-types) about [values](https://ashrithsagar.github.io/typingkit/values/), as in `Annotated[float, Gt(0)]`, which were ignored before.
  In functions, a `TypedDataclass`, containers and `check_type`, also with beartype and typeguard.
- Add `typingkit.values`, with `Positive`, `NonNegative`, `Negative`, `NonPositive`, `Probability` and `NonEmpty`, for which there is the extra `typingkit[annotated-types]`.
- Add `AllFinite`, `AllPositive`, `AllNonNegative` and `Probabilities` for [the numbers in an array](https://ashrithsagar.github.io/typingkit/values/#arrays), and `All`, which makes others, as in `All(Ge(0), Le(255))`.
- Add the extras `typingkit[tensorflow]` and `typingkit[mlx]`.

## 0.6.4

- Fix `PyTree[Leaf, tuple[Any, S]]` for trees with `None` or an empty container in them, which it refused.
- Making a `TypedDataclass` is about 5 times faster, and 30 times if it has `Sized` containers in it that were made without type arguments.
  Setting a field later takes about half the time for an `int`, and a quarter for an array.
  After 16 instances, the `__init__` that `@dataclass` has made is replaced by one that does [the same, but faster](https://ashrithsagar.github.io/typingkit/performance/#dataclasses).
- With `TYPINGKIT_DISABLE=1`, a `TypedDataclass` takes about as long as a plain dataclass.
- Add a page about [coming from jaxtyping](https://ashrithsagar.github.io/typingkit/coming-from-jaxtyping/), and [compare the speed](https://ashrithsagar.github.io/typingkit/performance/#next-to-jaxtyping) of more kinds of functions.

## 0.6.3

- Add `check_type` and `fits_type` to `typingkit.core`, to [check a value inside of a function](https://ashrithsagar.github.io/typingkit/checking-functions/#inside-a-function).
  Its sizes are compared to those of the arguments, and new ones are kept for the rest of the call.
- Add [`PyTree`](https://ashrithsagar.github.io/typingkit/pytrees/), for nested containers such as the parameters of a model.
  `PyTree[Leaf]` checks each leaf, `PyTree[Leaf, S]` also compares the structure, and `*PerLeaf[...]` compares the shape of each leaf to that of the same one in other trees.
  Works without JAX, and knows what is registered with JAX, with PyTorch, or with `register_pytree_node`.
- Add `Batched` to `typingkit.numpy`, to [add dimensions to a type](https://ashrithsagar.github.io/typingkit/arrays/#adding-dimensions-to-a-type), as in `Batched[Image, N]`.
- Add `Key`, `AnyKey`, `Scalar` and `ScalarLike` to `typingkit.jax`, for [random keys](https://ashrithsagar.github.io/typingkit/pytorch-and-jax/#random-keys) and numbers.
- Fix `typingkit.jax` for the keys of `jax.random.key`, which raised an `AttributeError`.
- Add `typingkit.tensorflow` and `typingkit.mlx`, and `typingkit.arrays` for [arrays of any other library](https://ashrithsagar.github.io/typingkit/other-arrays/).
- Check generators while they run: the sizes of the call are in effect in the body, and what is yielded, sent and returned is checked against `Iterator[...]` or `Generator[...]`.
  Also for `async` generators, and with the import hook.
  **Breaking**: a generator that yields something else than it says raises an error now, and a `TypeVar` is one size in all of its items.
  Use `int` for a size that differs, such as that of the last batch.
- Functions with tensors of PyTorch or arrays of JAX are checked about 10 times faster.
  They didn't get faster after the first calls before, as those with NumPy arrays do.
- Functions with computed sizes such as `Add[N, Literal[1]]`, or a union of arrays with different numbers of dimensions, are checked about 20 times faster.
- Fix a `TypedDataclass` that has a computed size, and `N` in a `list` or another container as well as `N | Literal[1]`.
  It refused some values that are right.

## 0.6.2

- Add `install_import_hook` to `typingkit.checkers`, to [check a whole package](https://ashrithsagar.github.io/typingkit/checking-functions/#checking-a-whole-package) without decorators.
  With pytest, that is `--typingkit-packages=my_package`, and in notebooks `%load_ext typingkit`.
- Add the environment variable `TYPINGKIT_DISABLE`.
  With `TYPINGKIT_DISABLE=1`, nothing is checked, and `enforce_types` returns the function as it is.
- Add `current_sizes`, which gives the sizes that are known in a function while it runs.
- Fix methods with `enforce_types` in a class that extends `NamedTuple`, which raised a `TypeError`.
- Fix functions whose result has a size that no argument has, and that may be broadcast, as in `tuple[N | Literal[1], N]`.
  After 16 calls, they refused some results that are right.
- Functions with sizes that have to be [broadcast](https://ashrithsagar.github.io/typingkit/arrays/#broadcasting) are checked about 17 times faster.
  They took up to 20 µs, and not a few microseconds as the documentation said.
- Functions with arrays or `Sized` containers inside of a `list`, `tuple`, `dict`, `set` or `deque` are checked 6 to 15 times faster.

## 0.6.1

- Add shapes with [any number of dimensions](https://ashrithsagar.github.io/typingkit/arrays/#any-number-of-dimensions): `tuple[*Batch, N]`, where all sizes of `Batch` have to be the same in a call, and `tuple[*tuple[int, ...], N]`.
  They work for arrays of NumPy, PyTorch and JAX, in functions, classes and dataclasses.
- Add [broadcasting](https://ashrithsagar.github.io/typingkit/arrays/#broadcasting): `*Broadcast[*Batch]` from `typingkit.numpy.dims` for any number of dimensions, and `N | Literal[1]` for one.
- **Breaking:** `N | Literal[1]` in a shape is the size `N` or 1, as above.
  It accepted any size before.
- Functions with `enforce_types` are checked about 6 times faster for arrays, 4 times for methods of generic classes, and twice for ordinary types, once they have been called 16 times.
  A `TypedDataclass` with arrays is made 10 times faster, and a checked array such as `Vector(x)` 3 times.
  See [performance](https://ashrithsagar.github.io/typingkit/performance/#the-first-calls) for what isn't faster.
- `Sized` containers are made and changed 3 to 5 times faster, and 8 times for a list of lists.
  `len` of one is as fast as for the builtin.
  Functions with them are checked 14 times faster, and a `TypedDataclass` 10 times.
- Subscripting a type again, as in `Vector[N]`, gives the same object, and takes 0.1 µs instead of 3 µs.

## 0.6.0

- **Breaking:** remove `enforce_shapes`, which was deprecated in 0.5.0.
  Use `enforce_types`, or [`enforce_types(checker=None)`](https://ashrithsagar.github.io/typingkit/checking-functions/#moving-from-enforce_shapes), which is the closest to it.
- **Breaking:** remove `SizedDataclass`, as `TypedDataclass` does the same and more.
  Extend that instead, or [with `checker=None`](https://ashrithsagar.github.io/typingkit/containers/#moving-from-sizeddataclass), which is the closest to it.
- Add `TypedDataclass`, a base for dataclasses that [checks every field](https://ashrithsagar.github.io/typingkit/containers/#dataclasses), such as `rate: float`, or `left: T` in `Pair[int](1, 2)`.
  Fields that are set later are checked too, though sizes aren't compared to other fields then.
- Functions with `enforce_types` are checked about 5 times faster for ordinary types and short lists, and nearly 2 times for arrays.
- Add a page about [performance](https://ashrithsagar.github.io/typingkit/performance/), with a comparison to other libraries.

## 0.5.3

- **Breaking:** methods with `enforce_types` that a class inherits keep the sizes of the instance.
  With `class Child(Parent[K])`, sizes that `Parent` calls `N` were forgotten after each call.
  A size given to the parent, as in `Parent[Literal[3]]`, is checked too.
- **Breaking:** methods with `enforce_types` check the sizes that an instance is made with, as in `Model[Literal[3]]()`, `Model[Literal[3, 4]]()` or `Model[AtLeast[Literal[3]]]()`.
- Fix `Sized` containers in the annotations of functions, whose TypeVars had to be their default.
  With a default of `Literal[2]`, a function refused lists of other sizes, and so did the methods of `Model[Literal[3]]()`.
- Fix a class that swaps the TypeVars of the one it extends, as in `class Swapped(Pair[K, N], Generic[N, K])`, whose methods refused correct sizes.
- Fix the type parameters of a function in its own annotations in quotes, on early versions of Python 3.12 such as 3.12.3.
- Fix a class in quotes in its own methods, for code run by `exec` without a module name.

## 0.5.2

- Fix `enforce_types` for annotations in quotes, or with `from __future__ import annotations`, that use the type parameters of a class or names inside of a function.
  They raised a `NameError`, or meant something else of the same name in the module.
- The error for a name in an annotation that doesn't exist says what to do about it, such as for imports under `if TYPE_CHECKING`.

## 0.5.1

- **Breaking:** a container whose item type isn't a type raises a `TypeError`, such as `SizedList[int, "int"]` or `SizedList[int, 3]`.
  0.5.0 accepted every item for these, and versions before it none.
  Types in quotes still work in the annotations of a function with `enforce_types`.
- **Breaking:** a `pyproject.toml` without `[tool.typingkit]` is skipped when looking for settings.
  So a member of a workspace gets those of the root, unless it has its own.
- Add `typingkit.toml` for settings, which is used instead of the `pyproject.toml` in the same folder.

## 0.5.0

- Add `enforce_types`, which [checks every annotation of a function](https://ashrithsagar.github.io/typingkit/checking-functions/), such as `str` and `list[int]`, along with sizes.
  `n: N` has to be the size `N`, and arrays inside a `list` or `dict` are checked too.
- Add `typingkit.checkers`, to choose what checks the types that aren't typingkit's: its own checker, beartype, typeguard or your function.
  `Rules` say what it accepts, such as an `int` for a `float`.
- Add settings for these, in `[tool.typingkit]` in `pyproject.toml`, or with `configure` for a library.
- Deprecate `enforce_shapes`, which will be removed in 0.6.0.
  Use `enforce_types` instead, or `enforce_types(checker=None)`, which is the closest to it.
- Fix `TypedNDArray` annotations in functions under `@beartype`, which raised an error, even for a bare `TypedNDArray`.
  beartype only checks that the value is a `TypedNDArray`, not its shape or dtype.
- Add the extras `typingkit[beartype]` and `typingkit[typeguard]`.
- Fix items of type `TypedDict`, `LiteralString` or a `Protocol` without `@runtime_checkable`, which refused every value.
  The keys and values of a `TypedDict` are checked, and what can't be told at runtime is accepted.
- Fix items of type `IO`, `TextIO` or `BinaryIO`, which refused every file.
  A file of text isn't a `BinaryIO`, nor the other way around, and other objects with a `read` or `write` are accepted.
- Item types that aren't types, such as the string in `SizedList[int, "int"]`, accept every item now when a container is made, where they refused every one before.
  In the annotations of a function, such strings are evaluated, so items are checked.
- **Breaking:** items of type `type[int]` have to be `int` or a class that extends it, where any class was accepted before.

## 0.4.0

- **Breaking:** NumPy is no longer installed by default, as `typingkit.core` works without it.
  Install `typingkit[numpy]` for `typingkit.numpy`, and `typingkit[torch]` or `typingkit[jax]` for those.
- Add a [documentation site](https://ashrithsagar.github.io/typingkit/), with the guides and a reference.
- Fix type checkers other than Mypy and Pyright, which reported products with a size of `int`, such as `vector @ sizes`.
  Mypy, Pyright, basedpyright, ty, Pyrefly and zuban now agree on every rule for operations.
- Fix the static types of `TypedTensor` methods in ty and Pyrefly, where its methods `int` and `bool` hid the types of the same name.

## 0.3.0

- **Breaking:** remove the old names `TypedList`, `TypedDict`, `TypedSequence` and `TypedMapping`, and `TypedListOptions` and `TypedDictOptions`.
  Write `Sized` for `Typed`.
  Pickles that contain the old names no longer load, so load and save them again with 0.2 first.
  `TypedNDArray` keeps its name.
- Fix annotations that Python first reads while an object with type arguments is made, which then kept those arguments.
  A constructor of `Curve[Literal[3]]` that calls a method with `enforce_shapes` made that one refuse the arrays of a `Curve[Literal[4]]`.
- Fix the error for a limit with several sizes, such as `AtMost[Literal[2, 4]]`.

## 0.2.25

- Fix `TypedTensor` in functions under `torch.compile`, which raised an error with recent versions of PyTorch.

## 0.2.24

- Type checkers follow the shapes of a `TypedTensor` or `TypedArray` through [operations of PyTorch and JAX](https://ashrithsagar.github.io/typingkit/pytorch-and-jax/#type-checkers).
- Type checkers follow shapes through `@` with 3 dimensions, which are stacks of matrices.
- Fix the static type of `x[0]`, `x.T` and others for a `TypedArray`, which had the shape of the whole array.

## 0.2.23

- Fix `SizedDeque` with several lengths, such as `SizedDeque[Literal[2, 5], int]`, which dropped items beyond the lowest of them.
- Fix a crash for items with an `Annotated` that is not hashable inside their type, such as `list[Annotated[int, []]]`.
- Changes that a list or deque does not allow either raise its error, so `pop(9)` raises an `IndexError` and not a `LengthError`.
- Fix wrong objects that were accepted when several threads made the first ones of a class, or shared an instance with `enforce_shapes` methods.
- Add stress tests, which also run on Python without the GIL.

## 0.2.22

- Add `typingkit.torch` and `typingkit.jax`, which check [PyTorch tensors and JAX arrays](https://ashrithsagar.github.io/typingkit/pytorch-and-jax/).

## 0.2.21

- **Breaking:** a class that gives type arguments to the one it extends is checked against them when called without any.
  With `class Point(TypedNDArray[tuple[Literal[3]]])`, `Point(np.ones(4))` raises an error.
- **Breaking:** type arguments have to be within the bound or constraints of their TypeVar, so `SizedList[str, int]([1])` raises a `TypeError`.
  A TypeVar that isn't given a type stands for its bound, as in `np.dtype[F]` with an `F` bound to `np.floating`.
- Fix arrays with a shape of `Any`, which only accepted those without dimensions.
- Fix `get_runtime_args` for a class that extends such a class.

## 0.2.20

- **Breaking:** results without dimensions are scalars, as for any NumPy array.
  `a.sum()` is a `np.float64`, and no longer a `TypedNDArray` with the shape `()`.
- Type checkers know the type of those scalars.

## 0.2.19

- Add guides to [runtime generics](https://ashrithsagar.github.io/typingkit/runtime-generics/) and [limitations](https://ashrithsagar.github.io/typingkit/limitations/), and this changelog.
- Export `get_runtime_args`, `get_runtime_mapping`, `is_runtime_specialised` and `resolve_runtime_annotation` from `typingkit.core`.

## 0.2.18

- Type checkers follow shapes through operators, `@` and reductions such as `sum(axis=0)`.
- **Breaking:** type checkers report products of sizes that can't match, such as (2, 3) `@` (2, 3).

## 0.2.17

- Fix the static type of `T`, `mT` and `transpose()`, which had the shape of the array before transposing.
- `enforce_shapes` checks what `async` functions return.
  Their arguments are now checked when awaited, not when called.

## 0.2.16

- Checks are faster: about 3 times for arrays and `enforce_shapes`, and 25 times for a list of 1000 integers.

## 0.2.15

- `enforce_shapes` checks arrays and containers in tuples, `*args` and `**kwargs`.
- A value in a union is checked against the type that it is of.

## 0.2.14

- Sizes, items, shapes and dtypes can use `type` aliases, `Annotated` and `NewType`.
- **Breaking:** items are checked inside of nested builtin containers, as in `SizedList[int, list[int]]`.
- Fix containers nested in one with items of type `Any` or `X | None`, which raised an error.

## 0.2.13

- **Breaking:** `enforce_shapes` also checks dtypes, optional arrays, `Sized` containers and dataclasses.
- Sizes computed from TypeVars, such as `Add[N, Literal[1]]`, are checked once those are bound.
- Support abstract dtypes, such as `np.dtype[np.floating]`.
- `enforce_shapes` respects `RuntimeOptions`.
- Fix `enforce_shapes` for functions that call each other, or after a call that failed.

## 0.2.12

- **Breaking:** changes to `SizedList` and `SizedDict` are checked, such as `append`.
- Add `SizedDeque`, `SizedSet`, `SizedFrozenSet`, `SizedFrozenDict` and `SizedDataclass`.
- Add the size limits `AtLeast`, `AtMost` and `Between`.
- `SizedDict` checks the types of its keys and values.
- Include a skill for coding agents.

## 0.2.11

- Rename `TypedList`, `TypedDict`, `TypedSequence` and `TypedMapping` to `Sized...`.
  The old names work until 0.3.0, with a warning.
- Add `SizedTuple`.
- `enforce_shapes` works on plain functions.
- Export errors, options, `Shaped` and `dims` from `typingkit.numpy`.

## 0.2.10

- Support Python 3.12 to 3.15.
- `rich` is only needed for the `debug` extra.
- Fix lengths and dtypes with several allowed values, such as `Literal[3, 4]`.

Older versions are listed under [tags](https://github.com/AshrithSagar/typingkit/tags).

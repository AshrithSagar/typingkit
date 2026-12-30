# Performance

**Checking an array takes the same time for ten numbers as for a billion, and nothing is skipped.**
Only its shape and dtype are read, and not its data, unless you ask for [a rule about that](#values-of-arrays).

A call with two arrays of one size takes 1.2 µs, which is a little less than a check written by hand.
jaxtyping takes 8 to 18 times as long for [most functions](#next-to-jaxtyping).
Whether that is little depends on what your function does, so this page has the numbers, also those that don't look good.

They are from version 0.6.4 on Python 3.14 and an Intel Xeon at 2.6 GHz, all measured one after another.
Other computers differ, and so does this one from day to day, by almost twice.
So compare the numbers with each other, rather than with those from elsewhere.
To get your own, clone the repository and run:

```shell
uv run --with pydantic --with jaxtyping --with torch --with jax python benchmarks/compare.py
```

## One call

| Checks                 | `int` and `str` | `list[int]`, 10 items | Dataclass, 2 fields | Two arrays of one size |
| ---------------------- | --------------- | --------------------- | ------------------- | ---------------------- |
| None                   | 0.06 µs         | 0.05 µs               | 0.1 µs              | 0.06 µs                |
| Written by hand        | 0.09 µs         | 0.6 µs                | 0.2 µs              | 1.4 µs                 |
| **typingkit**          | 0.5 µs          | 0.9 µs                | 0.4 µs              | 1.2 µs                 |
| beartype               | 0.3 µs          | 0.4 µs                | 0.4 µs              |                        |
| pydantic               | 0.6 µs          | 0.8 µs                | 0.7 µs              |                        |
| typeguard              | 5 µs            | 4 µs                  |                     |                        |
| jaxtyping and beartype |                 |                       |                     | 16 µs                  |

beartype is the fastest for ordinary types, and pydantic is partly written in Rust.
For dataclasses, typingkit is as fast as beartype.

Making a checked array, as in `Vector(x)`, takes 2 µs, of which 0.9 µs are for `TypedNDArray(x)` without any checks.

### Next to jaxtyping

jaxtyping needs a checker, and beartype is the fastest one for it.
Each function here was first tested to accept and refuse the same arrays with both:

| NumPy arrays                          | typingkit | jaxtyping and beartype | Times faster |
| ------------------------------------- | --------- | ---------------------- | ------------ |
| Two of one size                       | 1.2 µs    | 16 µs                  | 13           |
| The same, without `-> None`           | 1.2 µs    | 9 µs                   | 8            |
| Three matrices, and one as the result | 1.7 µs    | 33 µs                  | 19           |
| Any batch dimensions, `*Batch`        | 1.4 µs    | 19 µs                  | 13           |
| Broadcasting                          | 1.8 µs    | 23 µs                  | 13           |
| A computed size, `n + 1`              | 1.3 µs    | 45 µs                  | 36           |
| A vector or a matrix                  | 1.3 µs    | 22 µs                  | 17           |
| A check inside of the function        | 2.6 µs    | 13 µs                  | 5            |
| Two PyTrees of 20 arrays, with JAX    | 450 µs    | 4 ms                   | 9            |

With tensors of PyTorch, both take a little longer, so typingkit is 11 to 15 times faster for the same functions, or 30 for the computed size.
With arrays of JAX, it is 13 to 18 times, or 34.

The second row is there as jaxtyping looks at a call again if the result has an annotation, even if that is `None`.

In a function that JAX compiles, neither takes any time, as they only run while JAX traces it.

### Dataclasses

| A `TypedDataclass`                             | Time    |
| ---------------------------------------------- | ------- |
| 2 fields                                       | 0.4 µs  |
| 6 fields                                       | 0.5 µs  |
| 2 arrays that share a size                     | 0.5 µs  |
| 2 `SizedList`s that share a size               | 0.8 µs  |
| With a `__post_init__` of its own              | 0.6 µs  |
| With type arguments, as in `Pair[int](1, 2)`   | 1.6 µs  |
| Setting a field later                          | 0.8 µs  |

For this, typingkit replaces the `__init__` that `@dataclass` has made, after 16 instances.
The new one does the same, and calls the other one if anything is wrong.
An `__init__` that you wrote yourself stays, and so does one of a class with its own `__setattr__`.
Then each field takes about 0.4 µs more.

### The first calls

Those numbers are for a function that is called often.
The first call reads the annotations, which takes about 0.5 ms, and the next ones take 7 to 15 µs each.
After 16 calls, typingkit writes Python code for the function, as `dataclasses` does, which takes 0.1 to 0.4 ms once.
That is the same for a dataclass.
That code only accepts what is right for sure, and everything else goes through the same checks as before.

With jaxtyping, a new function takes 1.5 ms until its first call is done.
After 1,000 calls that is 2 ms in total for typingkit, and 16 ms for jaxtyping.

About 1 to 2 µs is also what these take:

- A size that has to be broadcast, or one that is computed, such as `Add[N, Literal[1]]`.
- A `list` with 3 arrays, or a union of arrays with different numbers of dimensions.
- [`check_type` and `fits_type`](checking-functions.md#inside-a-function), once a type has been checked 16 times.
- The same with tensors of PyTorch and arrays of JAX.

A [rule about a value](values.md), such as `Positive`, takes less than 0.1 µs for a number, and about 0.3 µs for a length.
In a `list[Positive]`, it is about 0.3 µs for each item.
A `Predicate` takes as long as its function.

These aren't faster after the first calls, and take 6 to 30 µs each:

- Functions with a union of arrays that have the same number of dimensions, or any number of them.
- `async` functions, and those with an annotation on `*args` or `**kwargs`.
- Any other checker than the builtin one.

### Containers

| Containers with 3 items                         | Time   |
| ----------------------------------------------- | ------ |
| Making one, as in `SizedList[int, int](x)`      | 1.4 µs |
| `append` and `pop`                              | 1.3 µs |
| Setting a key of a `SizedDict`                  | 1.1 µs |
| A function with two that share a size           | 1.4 µs |

Making one with 1,000 numbers takes 19 µs, and a `SizedDict` with 1,000 keys 37 µs.
Reading from a container takes as long as for the builtin one, as nothing is checked then.

Items whose type doesn't say enough are checked one by one, such as `Literal["a", "b"]`, which takes longer.

## Larger data

Arrays take the same time for any size:

| Two arrays of          | 10 numbers | 10,000 | 10,000,000 | 1,000,000,000 |
| ---------------------- | ---------- | ------ | ---------- | ------------- |
| **typingkit**          | 1.3 µs     | 1.3 µs | 1.3 µs     | 1.2 µs        |
| jaxtyping and beartype | 16 µs      | 17 µs  | 16 µs      | 16 µs         |

Lists take longer with more items, about 15 ns for each, as every one is looked at:

| `list[int]` with | 10 items | 1,000 items | 100,000 items |
| ---------------- | -------- | ----------- | ------------- |
| Written by hand  | 0.6 µs   | 35 µs       | 3.7 ms        |
| **typingkit**    | 0.9 µs   | 16 µs       | 1.5 ms        |
| pydantic         | 0.8 µs   | 13 µs       | 1.4 ms        |
| beartype         | 0.4 µs   | 0.4 µs      | 0.6 µs        |
| typeguard        | 4 µs     | 4 µs        | 4 µs          |

beartype and typeguard don't take longer as they only look at one item.
So this is how often each notices a single wrong item in a list of 1,000:

| typingkit | pydantic | beartype | typeguard |
| --------- | -------- | -------- | --------- |
| 100%      | 100%     | 0.1%     | 0%        |

typeguard looks at the first item, and beartype at a random one, so it finds a mistake that most items have, or after many calls.
If that is enough for you, `enforce_types(checker="beartype")` does the same, and still compares every size.

### Values of arrays

[Rules about the numbers](values.md#arrays) in an array are the exception, as they have to read all of them.
These are with NumPy, for `float64`:

| Checks                 | 10 numbers | 10,000 | 1,000,000 |
| ---------------------- | ---------- | ------ | --------- |
| The shape              | 0.5 µs     | 0.5 µs | 0.5 µs    |
| `AllFinite`            | 3 µs       | 6 µs   | 0.4 ms    |
| `AllPositive`          | 4 µs       | 6 µs   | 0.4 ms    |
| `Probabilities`        | 11 µs      | 16 µs  | 0.8 ms    |
| `np.isfinite(x).all()` | 0.9 µs     | 3.5 µs | 0.4 ms    |

## In a program

A network with two layers, trained with NumPy on one thread.
Each step calls 4 small functions, which have 2 or 3 arrays and return one:

| One step                    | No checks | typingkit       | jaxtyping and beartype |
| --------------------------- | --------- | --------------- | ---------------------- |
| Training, batches of 32     | 46 µs     | 55 µs (+19%)    | 156 µs (+240%)         |
| Training, batches of 256    | 185 µs    | 202 µs (+9%)    | 325 µs (+75%)          |
| Training, batches of 2,048  | 2 ms      | 2.1 ms (+3%)    | 2.3 ms (+13%)          |
| Training, batches of 16,384 | 21 ms     | 21 ms (0%)      | 22 ms (+4%)            |
| Adding 3 numbers            | 1.6 µs    | 3 µs (+90%)     | 18 µs (+1000%)         |

The checks of a step add more than the tables above say, as the processor has to load their code again after working on much data.

## When it is worth it

As a rule of thumb, count 1 to 5 µs for a call with arrays:

| Your function takes | Checks add       | So                                         |
| ------------------- | ---------------- | ------------------------------------------ |
| 1 ms or more        | Less than 1%     | Leave them on                              |
| About 100 µs        | A few percent    | Leave them on, unless every percent counts |
| About 10 µs         | 10% to 50%       | Check the function that calls it instead   |
| About 1 µs          | Twice the time   | Don't check it, or only in tests           |

What you get for that is an error in the call that has the wrong array, rather than a wrong result.
NumPy often gives one without any error, as for `np.ones(3) - np.ones((3, 1))`, which has 9 numbers.

To make it faster:

- Check the functions that others call, and not the small ones inside of a loop.
- Turn checks off where speed matters most, which leaves about 0.4 µs for each call:

```python
from typingkit.core import RuntimeOptions

with RuntimeOptions.scoped(validate=False):
    ...  # Runs without checks
```

## Why it is written in Python

A version of the check for two arrays in C, with NumPy's C API, took 0.24 µs when the one in Python took 0.55 µs, and one compiled by mypyc 0.51 µs.
So most of what could be saved doesn't need another language.
The rest is a third of a microsecond, for which each version of Python and each system would need a build of its own.

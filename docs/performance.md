# Performance

**Checking an array takes the same time for ten numbers as for a billion, and nothing is skipped.**
Only its shape and dtype are read, never its data.

A call with two arrays of one size takes 0.7 µs, which is a little less than a check written by hand, and a sixteenth of what jaxtyping takes.
Whether that is little depends on what your function does, so this page has the numbers, also those that don't look good.

They are from Python 3.14 on an Intel Xeon at 2.3 GHz, and other computers differ.
To get your own, clone the repository and run:

```shell
uv run --with pydantic --with jaxtyping python benchmarks/compare.py
```

## One call

| Checks                 | `int` and `str` | `list[int]`, 10 items | Dataclass, 2 fields | Two arrays of one size |
| ---------------------- | --------------- | --------------------- | ------------------- | ---------------------- |
| None                   | 0.03 µs         | 0.03 µs               | 0.08 µs             | 0.04 µs                |
| Written by hand        | 0.06 µs         | 0.4 µs                | 0.1 µs              | 0.8 µs                 |
| **typingkit**          | 0.3 µs          | 0.5 µs                | 1.4 µs              | 0.7 µs                 |
| beartype               | 0.2 µs          | 0.2 µs                | 0.2 µs              |                        |
| pydantic               | 0.4 µs          | 0.5 µs                | 0.4 µs              |                        |
| typeguard              | 3.5 µs          | 3 µs                  |                     |                        |
| jaxtyping and beartype |                 |                       |                     | 11 µs                  |

beartype is the fastest for ordinary types, and pydantic is partly written in Rust.
typingkit is slower than both for dataclasses.

Making a checked array, as in `Vector(x)`, takes 1.2 µs, of which 0.5 µs are for `TypedNDArray(x)` without any checks.

### The first calls

Those numbers are for a function that is called often.
The first call reads the annotations, which takes about 0.3 ms, and the next 15 take about 5 µs each.
Then typingkit writes Python code for the function, as `dataclasses` does, which takes up to 0.4 ms once.
That code only accepts what is right for sure, and everything else goes through the same checks as before.

About 1 µs is also what these take:

- A size that has to be broadcast, or one that is computed, such as `Add[N, Literal[1]]`.
- A `list` with 3 arrays, or a union of arrays with different numbers of dimensions.
- [`check_type` and `fits_type`](checking-functions.md#inside-a-function), once a type has been checked 16 times.
- The same with tensors of PyTorch and arrays of JAX.

These aren't faster after the first calls, and take 5 to 20 µs each:

- Functions with a union of arrays that have the same number of dimensions, or any number of them.
- `async` functions, and those with an annotation on `*args` or `**kwargs`.
- Any other checker than the builtin one.

### Containers

| Containers with 3 items                         | Time   |
| ----------------------------------------------- | ------ |
| Making one, as in `SizedList[int, int](x)`      | 0.9 µs |
| `append` and `pop`                              | 0.8 µs |
| Setting a key of a `SizedDict`                  | 0.7 µs |
| A function with two that share a size           | 0.8 µs |
| A `TypedDataclass` with two that share a size   | 1.7 µs |

Making one with 1,000 numbers takes 12 µs, and a `SizedDict` with 1,000 keys 24 µs.
Reading from a container takes as long as for the builtin one, as nothing is checked then.

Items whose type doesn't say enough are checked one by one, such as `Literal["a", "b"]`, which takes longer.

## Larger data

Arrays take the same time for any size:

| Two arrays of          | 10 numbers | 10,000 | 10,000,000 | 1,000,000,000 |
| ---------------------- | ---------- | ------ | ---------- | ------------- |
| **typingkit**          | 0.7 µs     | 0.7 µs | 0.7 µs     | 0.7 µs        |
| jaxtyping and beartype | 11 µs      | 11 µs  | 11 µs      | 11 µs         |

Lists take longer with more items, about 10 ns for each, as every one is looked at:

| `list[int]` with | 10 items | 1,000 items | 100,000 items |
| ---------------- | -------- | ----------- | ------------- |
| Written by hand  | 0.4 µs   | 21 µs       | 2.2 ms        |
| **typingkit**    | 0.5 µs   | 10 µs       | 1 ms          |
| pydantic         | 0.5 µs   | 9 µs        | 1 ms          |
| beartype         | 0.2 µs   | 0.2 µs      | 0.3 µs        |
| typeguard        | 3 µs     | 3 µs        | 3 µs          |

beartype and typeguard don't take longer as they only look at one item.
So this is how often each notices a single wrong item in a list of 1,000:

| typingkit | pydantic | beartype | typeguard |
| --------- | -------- | -------- | --------- |
| 100%      | 100%     | 0.1%     | 0%        |

typeguard looks at the first item, and beartype at a random one, so it finds a mistake that most items have, or after many calls.
If that is enough for you, `enforce_types(checker="beartype")` does the same, and still compares every size.

## In a program

A network with two layers, trained with NumPy on one thread.
Each step calls 4 small functions, which have 2 or 3 arrays and return one:

| One step                    | No checks | typingkit       | jaxtyping and beartype |
| --------------------------- | --------- | --------------- | ---------------------- |
| Training, batches of 32     | 32 µs     | 38 µs (+20%)    | 111 µs (+250%)         |
| Training, batches of 256    | 145 µs    | 153 µs (+5%)    | 236 µs (+60%)          |
| Training, batches of 2,048  | 1.6 ms    | 1.6 ms (+1%)    | 1.8 ms (+11%)          |
| Training, batches of 16,384 | 17 ms     | 17 ms (0%)      | 17 ms (+1%)            |
| Adding 3 numbers            | 0.9 µs    | 1.8 µs (+100%)  | 14 µs (+1500%)         |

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
- Turn checks off where speed matters most, which leaves about 0.3 µs for each call:

```python
from typingkit.core import RuntimeOptions

with RuntimeOptions.scoped(validate=False):
    ...  # Runs without checks
```

## Why it is written in Python

A version of the check for two arrays in C, with NumPy's C API, took 0.24 µs instead of 0.55 µs, and one compiled by mypyc 0.51 µs.
So most of what could be saved doesn't need another language.
The rest is a third of a microsecond, for which each version of Python and each system would need a build of its own.

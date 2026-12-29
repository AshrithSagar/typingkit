# Performance

**Checking an array takes the same time for ten numbers as for a billion, and nothing is skipped.**
Only its shape and dtype are read, never its data.

That is about 3 µs for each array, and 1 to 2 µs for a call with ordinary types.
Whether that is little depends on what your function does, so this page has the numbers, also those that don't look good.

They are from Python 3.14 on an Intel Xeon at 2.6 GHz, and other computers differ.
To get your own, clone the repository and run:

```shell
uv run --with pydantic --with jaxtyping python benchmarks/compare.py
```

## One call

| Checks                 | `int` and `str` | `list[int]`, 10 items | Dataclass, 2 fields | Two arrays of one size |
| ---------------------- | --------------- | --------------------- | ------------------- | ---------------------- |
| None                   | 0.06 µs         | 0.05 µs               | 0.13 µs             | 0.05 µs                |
| Written by hand        | 0.09 µs         | 0.6 µs                | 0.2 µs              | 0.6 µs                 |
| **typingkit**          | 1.1 µs          | 1.3 µs                | 2.5 µs              | 6 µs                   |
| beartype               | 0.3 µs          | 0.4 µs                | 0.4 µs              |                        |
| pydantic               | 0.7 µs          | 0.9 µs                | 0.7 µs              |                        |
| typeguard              | 5 µs            | 4.5 µs                |                     |                        |
| jaxtyping and beartype |                 |                       |                     | 15 µs                  |

beartype is the fastest for ordinary types, and pydantic is partly written in Rust.
For arrays that share sizes, typingkit takes less than half the time of jaxtyping.

## Larger data

Arrays take the same time for any size:

| Two arrays of          | 10 numbers | 10,000 | 10,000,000 | 1,000,000,000 |
| ---------------------- | ---------- | ------ | ---------- | ------------- |
| **typingkit**          | 6 µs       | 6 µs   | 6 µs       | 6 µs          |
| jaxtyping and beartype | 15 µs      | 15 µs  | 15 µs      | 15 µs         |

Lists take longer with more items, about 15 ns for each, as every one is looked at:

| `list[int]` with | 10 items | 1,000 items | 100,000 items |
| ---------------- | -------- | ----------- | ------------- |
| Written by hand  | 0.6 µs   | 33 µs       | 3.3 ms        |
| **typingkit**    | 1.3 µs   | 15 µs       | 1.4 ms        |
| pydantic         | 0.9 µs   | 12 µs       | 1.3 ms        |
| beartype         | 0.4 µs   | 0.4 µs      | 0.6 µs        |
| typeguard        | 4.3 µs   | 4.3 µs      | 4.2 µs        |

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
| Training, batches of 32     | 45 µs     | 89 µs (+100%)   | 165 µs (+270%)         |
| Training, batches of 256    | 180 µs    | 235 µs (+32%)   | 315 µs (+75%)          |
| Training, batches of 2,048  | 2.1 ms    | 2.2 ms (+8%)    | 2.3 ms (+12%)          |
| Training, batches of 16,384 | 19 ms     | 19.6 ms (+3%)   | 19.5 ms (+3%)          |
| Adding 3 numbers            | 1.4 µs    | 9 µs (+550%)    | 21 µs (+1400%)         |

The checks of a step add more than the tables above say, up to 60 µs for a call.
After working on much data, the processor has to load the code of the checks again.

## When it is worth it

As a rule of thumb, count 10 to 60 µs for a call with arrays:

| Your function takes | Checks add     | So                                                              |
| ------------------- | -------------- | --------------------------------------------------------------- |
| 10 ms or more       | Less than 1%   | Leave them on                                                   |
| About 1 ms          | A few percent  | Leave them on, unless every percent counts                      |
| About 100 µs        | 10% to 60%     | Check the function that calls it instead                        |
| A few µs            | Several times  | Don't check it, or only in tests                                |

What you get for that is an error in the call that has the wrong array, rather than a wrong result.
NumPy often gives one without any error, as for `np.ones(3) - np.ones((3, 1))`, which has 9 numbers.

To make it faster:

- Check the functions that others call, and not the small ones inside of a loop.
- Use `enforce_types(checker=None)` if only the sizes matter.
- Turn checks off where speed matters most, which leaves about 0.7 µs for each call:

```python
from typingkit.core import RuntimeOptions

with RuntimeOptions.scoped(validate=False):
    ...  # Runs without checks
```

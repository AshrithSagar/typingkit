"""
Comparison
=======
What checks cost next to other libraries, and how many mistakes they find::

    uv run --with pydantic --with jaxtyping python benchmarks/compare.py
    uv run --with pydantic --with jaxtyping python benchmarks/compare.py calls  # One part

The parts are ``calls``, ``growth``, ``found``, ``shapes``, ``first`` and ``programs``. Each
prints a Markdown table. ``docs/performance.md`` has the results, so update it when they
change. ``shapes`` and ``first`` also time PyTorch and JAX, if ``--with torch --with jax``
installs them.
"""
# benchmarks/compare.py

# Type checkers can't follow functions that are decorated in a loop
# mypy: ignore-errors
# pyright: basic

import os
import platform
import sys
import timeit
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from typing import Any, Literal, TypeVarTuple

# Else the time of a product depends on what else the computer does
for library in ("OPENBLAS", "MKL", "OMP"):
    os.environ.setdefault(f"{library}_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pydantic
import typeguard
from beartype import beartype
from jaxtyping import Float, jaxtyped
from typing_extensions import TypeVar

from typingkit.core import (
    PerLeaf,
    PyTree,
    RuntimeOptions,
    TypedDataclass,
    check_type,
    enforce_types,
)
from typingkit.numpy import TypedNDArray
from typingkit.numpy.dims import Add, Broadcast

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
K = TypeVar("K", bound=int, default=int)

type Function = Callable[..., Any]

Vector = TypedNDArray[tuple[N], np.dtype[np.floating]]
Matrix = TypedNDArray[tuple[M, N], np.dtype[np.floating]]

NOTHING = "no checks"
BY_HAND = "by hand"
OFF = "typingkit, turned off"
LIBRARIES: dict[str, Callable[[Function], Function]] = {
    "typingkit": enforce_types,
    "beartype": beartype,
    "typeguard": typeguard.typechecked,
    "pydantic": pydantic.validate_call,
}


def seconds(function: Callable[[], object]) -> float:
    """The time of one call, as the best of several tries, which has the least noise."""
    number, _ = timeit.Timer(function).autorange()
    number = max(number // 10, 1)
    return min(timeit.repeat(function, number=number, repeat=15)) / number


def in_turns(*functions: Callable[[], object]) -> list[float]:
    """The same for several, so that a slow moment of the computer is in all of them."""
    numbers = [max(timeit.Timer(f).autorange()[0] // 20, 1) for f in functions]
    best = [float("inf")] * len(functions)
    for _ in range(40):
        for i, (function, number) in enumerate(zip(functions, numbers)):
            best[i] = min(best[i], timeit.timeit(function, number=number) / number)
    return best


def show(seconds: float) -> str:
    for unit, size in (("s", 1), ("ms", 1e-3)):
        if seconds >= size:
            return f"{seconds / size:.3g} {unit}"
    return f"{seconds * 1e6:.2g} µs" if seconds < 1e-5 else f"{seconds * 1e6:.0f} µs"


def table(title: str, columns: list[str], rows: dict[str, list[str]]) -> None:
    print(f"\n### {title}\n")
    lines = [["", *columns], *([name, *cells] for name, cells in rows.items())]
    widths = [max(len(line[i]) for line in lines) for i in range(len(lines[0]))]
    lines.insert(1, ["-" * width for width in widths])
    for line in lines:
        print(f"| {' | '.join(cell.ljust(w) for cell, w in zip(line, widths))} |")


# ── Functions to check ────────────────────────────────────────────────────────


def simple(times: int, name: str) -> str:
    return name


def simple_by_hand(times: int, name: str) -> str:
    if not isinstance(times, int):
        raise TypeError
    if not isinstance(name, str):
        raise TypeError
    return name


def items(numbers: list[int]) -> None: ...


def items_by_hand(numbers: list[int]) -> None:
    if not isinstance(numbers, list):
        raise TypeError
    if not all(isinstance(number, int) for number in numbers):
        raise TypeError


def arrays(a: Any, b: Any) -> None: ...


def arrays_by_hand(a: Any, b: Any) -> None:
    for array in (a, b):
        if not isinstance(array, np.ndarray):
            raise TypeError
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.floating):
            raise TypeError
    if a.shape[0] != b.shape[0]:
        raise ValueError


@enforce_types
def arrays_typingkit(a: Vector[N], b: Vector[N]) -> None: ...


@jaxtyped(typechecker=beartype)
def arrays_jaxtyping(
    a: Float[np.ndarray, "n"],  # noqa: F821
    b: Float[np.ndarray, "n"],  # noqa: F821
) -> None: ...


ARRAYS: dict[str, Function] = {
    NOTHING: arrays,
    BY_HAND: arrays_by_hand,
    "typingkit": arrays_typingkit,
    "jaxtyping and beartype": arrays_jaxtyping,
}


@dataclass
class Plain:
    x: int
    y: str


@dataclass
class PlainByHand:
    x: int
    y: str

    def __post_init__(self) -> None:
        if not isinstance(self.x, int) or not isinstance(self.y, str):
            raise TypeError


@dataclass
class Typed(TypedDataclass):
    x: int
    y: str


@beartype
@dataclass
class Beartype:
    x: int
    y: str


@pydantic.dataclasses.dataclass
class Pydantic:
    x: int
    y: str


# ── Parts ─────────────────────────────────────────────────────────────────────


def calls() -> None:
    """What one call costs, for small values."""
    vector, numbers = np.ones(3), list(range(10))
    versions = {
        "`int` and `str`": {
            NOTHING: simple,
            BY_HAND: simple_by_hand,
            **{name: check(simple) for name, check in LIBRARIES.items()},
        },
        "`list[int]`, 10 items": {
            NOTHING: items,
            BY_HAND: items_by_hand,
            **{name: check(items) for name, check in LIBRARIES.items()},
        },
        "Dataclass, `int` and `str`": {
            NOTHING: Plain,
            BY_HAND: PlainByHand,
            "typingkit": Typed,
            "beartype": Beartype,
            "pydantic": Pydantic,
        },
        "Two arrays of one size": ARRAYS,
    }
    arguments = [(1, "a"), (numbers,), (1, "a"), (vector, vector)]
    names = dict.fromkeys(name for each in versions.values() for name in each)
    rows: dict[str, list[str]] = {name: [] for name in [*names, OFF]}
    for functions, args in zip(versions.values(), arguments):
        for name in names:
            function = functions.get(name)
            rows[name].append(
                "" if function is None else show(seconds(lambda: function(*args)))
            )
        with RuntimeOptions.scoped(validate=False):
            function = functions["typingkit"]
            rows[OFF].append(show(seconds(lambda: function(*args))))
    table("One call", list(versions), rows)


def growth() -> None:
    """How the cost grows with the size of the data."""
    lengths = [10, 1_000, 100_000]
    functions = {
        BY_HAND: items_by_hand,
        **{name: check(items) for name, check in LIBRARIES.items()},
    }
    lists = [list(range(length)) for length in lengths]
    table(
        "`list[int]`",
        [f"{length:,} items" for length in lengths],
        {
            name: [show(seconds(lambda: function(numbers))) for numbers in lists]
            for name, function in functions.items()
        },
    )

    lengths = [10, 10_000, 10_000_000, 1_000_000_000]
    # Memory that isn't written to isn't used either
    vectors = [np.empty(length, np.float32) for length in lengths]
    table(
        "Two arrays",
        [f"{length:,} numbers" for length in lengths],
        {
            name: [show(seconds(lambda: function(v, v))) for v in vectors]
            for name, function in ARRAYS.items()
            if name != NOTHING
        },
    )


def found() -> None:
    """How often a mistake is noticed."""
    tries = 10_000
    one_wrong: list[Any] = list(range(1000))
    one_wrong[500] = "a"
    right, short, whole = np.ones(4), np.ones(3), np.ones(4, int)
    cases: dict[str, tuple[Any, ...]] = {
        "One wrong item in a list of 1,000": (one_wrong,),
        "Arrays of sizes 4 and 3": (right, short),
        "An array of integers": (right, whole),
        "An array of 2 dimensions": (right, np.ones((4, 4))),
    }
    names = [*LIBRARIES, "jaxtyping and beartype"]
    rows: dict[str, list[str]] = {}
    for case, args in cases.items():
        rows[case] = []
        for name in names:
            if len(args) == 1:
                check = LIBRARIES.get(name, jaxtyped(typechecker=beartype))
                function = check(items)
            else:
                function = ARRAYS.get(name)
            if function is None:
                rows[case].append("")
                continue
            count = 0
            for _ in range(tries):
                try:
                    function(*args)
                except Exception:
                    count += 1
            rows[case].append(f"{count / tries * 100:.3g}%")
    table("Mistakes that are noticed", names, rows)


# Small functions, called often, as in a real program. Each has a version with checks


def layer(x: Matrix[M, N], w: Matrix[N, K], b: Vector[K]) -> Matrix[M, K]:
    return np.tanh(x @ w + b)


def gradient(x: Matrix[M, N], d: Matrix[M, K]) -> Matrix[N, K]:
    return x.T @ d / len(x)


def train(layer: Function, gradient: Function, size: int, steps: int) -> None:
    """A network with two layers, trained with gradient descent."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(size, 32)), rng.normal(size=(size, 1))
    w1, w2 = rng.normal(size=(32, 64)) / 8, rng.normal(size=(64, 1)) / 8
    b1, b2 = np.zeros(64), np.zeros(1)
    for _ in range(steps):
        hidden = layer(x, w1, b1)
        out = layer(hidden, w2, b2)
        d2 = (out - y) * (1 - out**2)
        d1 = (d2 @ w2.T) * (1 - hidden**2)
        w2 -= 0.1 * gradient(hidden, d2)
        w1 -= 0.1 * gradient(x, d1)


def step(state: Vector[N], target: Vector[N]) -> Vector[N]:
    return state + 0.1 * (target - state)


def simulate(step: Function, steps: int) -> None:
    """Three numbers, moved a little in each step. The worst case, as it does nothing."""
    state, target = np.zeros(3), np.ones(3)
    for _ in range(steps):
        state = step(state, target)


@jaxtyped(typechecker=beartype)
def layer_jaxtyping(
    x: Float[np.ndarray, "m n"],  # noqa: F722
    w: Float[np.ndarray, "n k"],  # noqa: F722
    b: Float[np.ndarray, "k"],  # noqa: F821
) -> Float[np.ndarray, "m k"]:  # noqa: F722
    return np.tanh(x @ w + b)


@jaxtyped(typechecker=beartype)
def gradient_jaxtyping(
    x: Float[np.ndarray, "m n"],  # noqa: F722
    d: Float[np.ndarray, "m k"],  # noqa: F722
) -> Float[np.ndarray, "n k"]:  # noqa: F722
    return x.T @ d / len(x)


@jaxtyped(typechecker=beartype)
def step_jaxtyping(
    state: Float[np.ndarray, "n"],  # noqa: F821
    target: Float[np.ndarray, "n"],  # noqa: F821
) -> Float[np.ndarray, "n"]:  # noqa: F821
    return state + 0.1 * (target - state)


def programs() -> None:
    """
    What checks add to programs that also do something. More than ``calls`` says, as the
    processor has to load the code of the checks again after it has worked on much data.
    """
    steps = {
        NOTHING: step,
        "typingkit": enforce_types(step),
        "jaxtyping and beartype": step_jaxtyping,
    }
    networks = {
        NOTHING: (layer, gradient),
        "typingkit": (enforce_types(layer), enforce_types(gradient)),
        "jaxtyping and beartype": (layer_jaxtyping, gradient_jaxtyping),
    }
    # The number of steps, that of checked calls in each, and what to run
    cases: dict[str, tuple[int, int, dict[str, Callable[[], None]]]] = {
        "Tiny steps on 3 numbers": (
            1000,
            1,
            {name: partial(simulate, each, 1000) for name, each in steps.items()},
        )
    }
    for size in (32, 256, 2048, 16384):
        cases[f"Training, batches of {size:,}"] = (
            50,
            4,
            {name: partial(train, *each, size, 50) for name, each in networks.items()},
        )
    rows: dict[str, list[str]] = {}
    for title, (count, checked, programs) in cases.items():
        best = dict.fromkeys(programs, float("inf"))
        for _ in range(25):
            # In turns, so that a slow moment of the computer is in all of them
            for name, program in programs.items():
                best[name] = min(best[name], timeit.timeit(program, number=1) / count)
        plain = best.pop(NOTHING)
        rows[title] = [str(checked), show(plain)]
        for time in best.values():
            rows[title].append(f"{show(time)} ({(time / plain - 1) * 100:+.0f}%)")
    columns = ["Checked calls in a step", *networks]
    table("One step of a program", columns, rows)


# ── More of what annotations can say ──────────────────────────────────────────

Batch = TypeVarTuple("Batch")
Shape = TypeVarTuple("Shape")
S = TypeVar("S")

type Case = tuple[Function, Function, tuple[Any, ...], tuple[Any, ...]]
"""For typingkit and for jaxtyping, with arguments that are right, and that are wrong."""


def nothing(*args: Any) -> None: ...


def last(*args: Any) -> Any:
    return args[-1]


def annotated(
    names: str, *types: Any, returns: Any = None, body: Function = nothing
) -> Function:
    """
    A function with these annotations, as if it was written out. It has one for the result
    unless that is ``NOTHING``, as jaxtyping looks at each call again for that.
    """
    listed = names.split()
    source = f"def f({', '.join(names.split())}): return body({', '.join(listed)})"
    scope: dict[str, Any] = {"body": body}
    exec(source, scope)
    function = scope["f"]
    function.__annotations__ = dict(zip(listed, types))
    if returns is not NOTHING:
        function.__annotations__["return"] = returns
    return function


def both(
    names: str,
    ours: list[Any],
    theirs: list[Any],
    right: tuple[Any, ...],
    wrong: tuple[Any, ...],
    returns: bool = False,
) -> Case:
    """The same function for both. With ``returns``, the last type is of the result."""

    def make(types: list[Any]) -> Function:
        if returns:
            return annotated(names, *types[:-1], returns=types[-1], body=last)
        return annotated(names, *types)

    checked = jaxtyped(typechecker=beartype)(make(theirs))
    return enforce_types(make(ours)), checked, right, wrong


def cases_with(array: Any, typed: Any, ones: Function) -> dict[str, Case]:
    """For the arrays of one library."""
    F = np.dtype[np.floating]
    one = typed[tuple[N], F]
    return {
        "Two arrays of one size": both(
            "x y",
            [one, one],
            [Float[array, "n"], Float[array, "n"]],  # noqa: F821
            (ones(3), ones(3)),
            (ones(3), ones(4)),
        ),
        "Three matrices, and a result": both(
            "x w b out",
            [
                typed[tuple[M, N], F],
                typed[tuple[N, K], F],
                typed[tuple[K], F],
                typed[tuple[M, K], F],
                typed[tuple[M, K], F],
            ],
            [
                Float[array, "m n"],  # noqa: F722
                Float[array, "n k"],  # noqa: F722
                Float[array, "k"],  # noqa: F821
                Float[array, "m k"],  # noqa: F722
                Float[array, "m k"],  # noqa: F722
            ],
            (ones(2, 3), ones(3, 4), ones(4), ones(2, 4)),
            (ones(2, 3), ones(3, 4), ones(5), ones(2, 4)),
            returns=True,
        ),
        "Any batch dimensions": both(
            "x y",
            [typed[tuple[*Batch, N], F], typed[tuple[*Batch, N], F]],
            [Float[array, "*batch n"], Float[array, "*batch n"]],  # noqa: F722
            (ones(8, 5, 3), ones(8, 5, 3)),
            (ones(8, 5, 3), ones(8, 4, 3)),
        ),
        "Broadcasting": both(
            "x y",
            [typed[tuple[*Broadcast[*Batch]], F]] * 2,
            [Float[array, "*#batch"], Float[array, "*#batch"]],  # noqa: F722
            (ones(8, 1, 3), ones(8, 5, 3)),
            (ones(8, 2, 3), ones(8, 5, 3)),
        ),
        "A computed size, `n + 1`": both(
            "x y",
            [one, typed[tuple[Add[N, Literal[1]]], F]],
            [Float[array, "n"], Float[array, "n+1"]],  # noqa: F821
            (ones(3), ones(4)),
            (ones(3), ones(3)),
        ),
        "A vector or a matrix": both(
            "x y",
            [one | typed[tuple[M, N], F], one],
            [Float[array, "n"] | Float[array, "m n"], Float[array, "n"]],  # noqa
            (ones(2, 3), ones(3)),
            (ones(2, 3), ones(4)),
        ),
    }


def tree_case(array: Any, typed: Any, ones: Function) -> Case:
    """Parameters and gradients, with 20 arrays each. jaxtyping needs JAX for it."""
    F = np.dtype[np.floating]
    tree = {f"layer{i}": {"w": ones(i + 1, 3), "b": ones(3)} for i in range(10)}
    wrong = {**tree, "layer9": {"w": ones(9, 3), "b": ones(3)}}
    ours = PyTree[typed[tuple[*PerLeaf[*Shape]], F], S]
    from jaxtyping import PyTree as JaxPyTree

    theirs = JaxPyTree[Float[array, "?*shape"], "S"]  # noqa: F722, F821
    return both("x y", [ours] * 2, [theirs] * 2, (tree, tree), (tree, wrong))


def inside_case() -> Case:
    """A check inside of a function."""
    inside, theirs = TypedNDArray[tuple[N]], Float[np.ndarray, "n"]  # noqa: F821
    vector = TypedNDArray[tuple[N], np.dtype[np.floating]]

    @enforce_types
    def ours_inside(x: vector, y: Any) -> None:  # type: ignore
        check_type(y, inside)

    @jaxtyped(typechecker=beartype)
    def theirs_inside(x: theirs, y: Any) -> None:  # type: ignore
        assert isinstance(y, theirs)

    wrong = np.ones(3), np.ones(4)
    return ours_inside, theirs_inside, (np.ones(3), np.ones(3)), wrong


def is_refused(function: Function, args: tuple[Any, ...]) -> bool:
    try:
        function(*args)
    except Exception:
        return True
    return False


def libraries() -> dict[str, tuple[Any, Any, Function]]:
    """The arrays of each library, the type for them, and how to make one."""
    found: dict[str, tuple[Any, Any, Function]] = {
        "NumPy": (np.ndarray, TypedNDArray, lambda *shape: np.ones(shape))
    }
    try:
        import torch

        from typingkit.torch import TypedTensor

        found["PyTorch"] = torch.Tensor, TypedTensor, lambda *shape: torch.ones(shape)
    except ModuleNotFoundError:
        pass
    try:
        import jax

        from typingkit.jax import TypedArray

        found["JAX"] = jax.Array, TypedArray, lambda *shape: jax.numpy.ones(shape)
    except ModuleNotFoundError:
        pass
    return found


def shapes() -> None:
    """One call for more kinds of annotations, each checked to refuse the same."""
    rows: dict[str, list[str]] = {}
    for library, given in libraries().items():
        cases = cases_with(*given)
        if library == "NumPy":
            one = Vector[N], Float[np.ndarray, "n"]  # noqa: F821
            functions = [annotated("x y", tp, tp, returns=NOTHING) for tp in one]
            cases["Two arrays, and no annotation of the result"] = (
                enforce_types(functions[0]),
                jaxtyped(typechecker=beartype)(functions[1]),
                (np.ones(3), np.ones(3)),
                (np.ones(3), np.ones(4)),
            )
            cases["A check inside of the function"] = inside_case()
        if library == "JAX":
            cases["Two PyTrees of 20 arrays"] = tree_case(*given)
        for title, (ours, theirs, right, wrong) in cases.items():
            for function in (ours, theirs):
                for _ in range(40):  # typingkit has written its code by then
                    assert not is_refused(function, right), (library, title)
                    assert is_refused(function, wrong), (library, title)
            first, second = in_turns(lambda: ours(*right), lambda: theirs(*right))
            rows[f"{library}: {title}"] = [
                show(first),
                show(second),
                f"{second / first:.0f}×",
            ]
    table("One call", ["typingkit", "jaxtyping and beartype", "Times faster"], rows)


def first() -> None:
    """What a new function costs until it is fast: to decorate it, and its first calls."""
    counts = [1, 2, 10, 100, 1000]
    rows: dict[str, list[str]] = {}
    x = np.ones(3)
    for name in ("typingkit", "jaxtyping and beartype"):
        is_ours = name == "typingkit"
        tp = Vector[N] if is_ours else Float[np.ndarray, "n"]  # noqa: F821
        check = enforce_types if is_ours else jaxtyped(typechecker=beartype)
        times: list[list[float]] = []
        for _ in range(60):
            function = annotated("x y", tp, tp)
            start = timeit.default_timer()
            checked = check(function)
            taken = []
            for call in range(1, counts[-1] + 1):
                checked(x, x)
                if call in counts:
                    taken.append(timeit.default_timer() - start)
            times.append(taken)
        rows[name] = [show(sorted(each)[len(each) // 2]) for each in zip(*times)]
    table("From `def` on", [f"{count:,} calls" for count in counts], rows)


PARTS = {
    part.__name__: part for part in (calls, growth, found, shapes, first, programs)
}


def main() -> None:
    names = ["typingkit", "beartype", "typeguard", "pydantic", "jaxtyping", "numpy"]
    print(f"Python {platform.python_version()} on {platform.machine()}, with")
    print(", ".join(f"{name} {version(name)}" for name in names))
    for name in sys.argv[1:] or PARTS:
        PARTS[name]()


if __name__ == "__main__":
    main()

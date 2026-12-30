"""
Rules about the values in arrays
=======
What the functions in the predicates of ``typingkit.values`` do. They only use operators
and methods that the arrays of all libraries have, so none of these is imported.
"""
# src/typingkit/core/_array_values.py

import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple, override

__all__ = [
    "ArrayRule",
    "Comparison",
    "Every",
    "Finite",
    "SumsToOne",
    "is_traced",
    "shape_of",
]


def shape_of(value: Any) -> tuple[Any, ...]:
    shape: Any = getattr(value, "shape", ())
    return tuple(shape) if hasattr(shape, "__len__") else ()


def is_traced(value: Any) -> bool:
    """
    Whether ``value`` only stands for an array, while JAX or TensorFlow compiles a
    function. Then nobody knows what is in it.
    """
    # Either may be missing something while it is still being imported
    core = getattr(sys.modules.get("jax"), "core", None)
    if isinstance(value, getattr(core, "Tracer", ())):
        return True
    tensorflow = sys.modules.get("tensorflow")
    is_symbolic: Any = getattr(tensorflow, "is_symbolic_tensor", None)
    return is_symbolic is not None and bool(is_symbolic(value))


def _is_numpy(value: Any) -> bool:
    return isinstance(value, getattr(sys.modules.get("numpy"), "ndarray", ()))


def _with_methods(value: Any) -> Any:
    """``value``, or a NumPy array of it if it lacks the methods of one."""
    if _is_numpy(value):
        numpy: Any = sys.modules["numpy"]
        # Operations on a class that extends it are slower. One with a mask has to stay
        is_masked = isinstance(value, numpy.ma.MaskedArray)
        return value if is_masked else numpy.asarray(value)
    if hasattr(value, "all") and hasattr(value, "sum"):
        return value
    import numpy as np  # Such as for a tensor of TensorFlow, or a list

    return np.asarray(value)


def _to_numpy(value: Any) -> Any:
    import numpy as np

    if hasattr(value, "detach"):  # PyTorch, maybe on a GPU
        value = value.detach().cpu()
    return np.asarray(value)


def _are_all(results: Any) -> bool:
    every = results.all()
    if shape_of(every):  # Such as for each column of a table
        every = _to_numpy(results).all()
    return bool(every)


class Comparison(NamedTuple):
    """A rule that can be compared to many numbers at once."""

    compare: Callable[[Any], Any]
    text: str


class ArrayRule(ABC):
    """
    Whether an array follows a rule about the values in it. Subclasses are equal if they
    say the same, as types with them are compared.
    """

    text: str
    """What it says, for an error message."""

    @abstractmethod
    def results(self, array: Any) -> tuple[Any, Any]:
        """
        Numbers of the array or made from it, and whether each of them is right. Raises
        ``TypeError`` for what has no numbers.
        """

    def __call__(self, value: Any) -> bool:
        if is_traced(value):
            return True
        try:
            _, results = self.results(_with_methods(value))
        except TypeError:
            return False
        return _are_all(results)

    def explain(self, value: Any) -> str | None:
        """The first number that is wrong, and where. None if that can't be told."""
        try:
            numbers, results = self.results(_with_methods(value))
            wrong = ~_to_numpy(results).astype(bool)
            if not wrong.ndim:
                return repr(_to_numpy(numbers).item())
            index = tuple(int(i[0]) for i in wrong.nonzero())
            number = _to_numpy(numbers[index]).item()
        except Exception:  # The error that this is for matters more
            return None
        return f"{number!r} at index {index[0] if len(index) == 1 else index}"


class Every(ArrayRule):
    """Compares every number, as in ``All(Gt(0))``."""

    def __init__(
        self, metadata: tuple[Any, ...], rules: tuple[Comparison, ...]
    ) -> None:
        self.metadata: tuple[Any, ...] = metadata
        self.rules: tuple[Comparison, ...] = rules
        self.text: str = "all values " + " and ".join(rule.text for rule in rules)

    @override
    def results(self, array: Any) -> tuple[Any, Any]:
        results = self.rules[0].compare(array)
        for rule in self.rules[1:]:
            results = results & rule.compare(array)
        return array, results

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Every) and self.metadata == other.metadata

    @override
    def __hash__(self) -> int:
        return hash(self.metadata)

    @override
    def __repr__(self) -> str:
        return ", ".join(map(repr, self.metadata))


def _dtype_name(array: Any) -> str:
    return str(getattr(array, "dtype", ""))


class Finite(ArrayRule):
    text: str = "all values to be finite"

    @override
    def results(self, array: Any) -> tuple[Any, Any]:
        if _is_numpy(array):  # The same as below, but faster
            return array, sys.modules["numpy"].isfinite(array)
        name = _dtype_name(array)
        if "int" in name or "bool" in name:  # Always are, and some have no abs
            return array, array == array
        return array, abs(array) < math.inf  # Not for NaN either

    @override
    def __repr__(self) -> str:
        return "finite"


class SumsToOne(ArrayRule):
    text: str = "a sum of 1 over the last axis"

    @override
    def results(self, array: Any) -> tuple[Any, Any]:
        if not shape_of(array):
            raise TypeError("A single number has no axis")
        sums = array.sum(-1)
        # Each number is rounded, and those of 16 bits a lot
        return sums, abs(sums - 1) <= (0.01 if "16" in _dtype_name(array) else 1e-5)

    @override
    def __repr__(self) -> str:
        return "sums to one"

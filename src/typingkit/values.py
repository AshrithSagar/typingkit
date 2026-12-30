"""
Typed values
=======
Needs the ``annotated-types`` extra: ``pip install "typingkit[annotated-types]"``.

Types with a rule about the value, to use wherever others are:

    @enforce_types
    def train(rate: Positive, epochs: Positive[int], dropout: Probability = 0.0) -> None: ...

    train(0.1, 10)  # Passes
    train(0.1, 0)  # AnnotationError: expected a value > 0, got 0

To make others, put the rules of ``annotated-types`` in an ``Annotated``. It has some types
too, such as ``IsFinite``.
"""
# src/typingkit/values.py

from collections.abc import Sized
from typing import Annotated, Any, override

from typing_extensions import TypeVar

try:
    from annotated_types import Ge, Gt, Interval, Le, Lt, MinLen, Predicate
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[annotated-types]"')
    raise

from typingkit.core._array_values import Every, Finite, SumsToOne
from typingkit.core._values import read_comparisons

__all__ = [
    "Positive",
    "NonNegative",
    "Negative",
    "NonPositive",
    "Probability",
    "NonEmpty",
    "All",
    "AllFinite",
    "AllPositive",
    "AllNonNegative",
    "Probabilities",
]

Number = TypeVar("Number", bound=float, default=float)
Container = TypeVar("Container", bound=Sized, default=Sized)
Array = TypeVar("Array", default=Any)

Positive = Annotated[Number, Gt(0)]
"""More than 0. ``Positive`` is a ``float``, and ``Positive[int]`` an ``int``."""

NonNegative = Annotated[Number, Ge(0)]
"""0 or more. ``NonNegative`` is a ``float``, and ``NonNegative[int]`` an ``int``."""

Negative = Annotated[Number, Lt(0)]
"""Less than 0. ``Negative`` is a ``float``, and ``Negative[int]`` an ``int``."""

NonPositive = Annotated[Number, Le(0)]
"""0 or less. ``NonPositive`` is a ``float``, and ``NonPositive[int]`` an ``int``."""

Probability = Annotated[float, Interval(ge=0, le=1)]
"""A ``float`` from 0 to 1, inclusive."""

NonEmpty = Annotated[Container, MinLen(1)]
"""Has at least one item, as in ``NonEmpty[list[int]]`` or ``NonEmpty[str]``."""


class All(Predicate):
    """
    A rule for every number in an array, as in
    ``Annotated[TypedNDArray[tuple[N]], All(Ge(0), Lt(256))]``.

    Takes ``Gt``, ``Ge``, ``Lt``, ``Le``, ``Interval`` and ``MultipleOf``. As it is a
    ``Predicate``, other libraries can follow it too.
    """

    def __init__(self, *rules: Any) -> None:
        super().__init__(Every(rules, read_comparisons(rules)))

    @override
    def __repr__(self) -> str:
        return f"All({self.func!r})"


AllFinite = Annotated[Array, Predicate(Finite())]
"""An array without NaN or infinity, as in ``AllFinite[TypedNDArray[tuple[N]]]``."""

AllPositive = Annotated[Array, All(Gt(0))]
"""An array with only numbers above 0."""

AllNonNegative = Annotated[Array, All(Ge(0))]
"""An array with only numbers that are 0 or more."""

Probabilities = Annotated[Array, All(Ge(0)), Predicate(SumsToOne())]
"""
An array whose last axis has probabilities that add up to 1, such as the result of a
softmax. Allows for rounding, by 0.00001, or 0.01 for numbers with 16 bits.
"""

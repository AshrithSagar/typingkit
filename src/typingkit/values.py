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
from typing import Annotated

from typing_extensions import TypeVar

try:
    from annotated_types import Ge, Gt, Interval, Le, Lt, MinLen
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[annotated-types]"')
    raise

__all__ = [
    "Positive",
    "NonNegative",
    "Negative",
    "NonPositive",
    "Probability",
    "NonEmpty",
]

Number = TypeVar("Number", bound=float, default=float)
Container = TypeVar("Container", bound=Sized, default=Sized)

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

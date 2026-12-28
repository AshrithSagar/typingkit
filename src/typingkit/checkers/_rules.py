"""
Rules
=======
"""
# src/typingkit/checkers/_rules.py

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any, Literal

__all__ = [
    "Checker",
    "Rules",
    "ConfigError",
]

# Takes a value and a type, and raises if the value doesn't fit
type Checker = Callable[[Any, Any], object]


class ConfigError(ValueError):
    """Raised for a checker or a rule that doesn't exist, or can't be used."""


@dataclass(frozen=True)
class Rules:
    """
    What a checker accepts. A rule that is None is left to the checker.

    ``int_as_float`` accepts an ``int`` for ``float``, ``bool_as_int`` a ``bool`` for
    ``int``, and ``items`` says whether ``"all"`` items are checked, or ``"some"`` may
    be skipped.
    """

    int_as_float: bool | None = None
    bool_as_int: bool | None = None
    items: Literal["all", "some"] | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name == "items":
                allowed, valid = '"all" or "some"', value in ("all", "some")
            else:
                allowed, valid = "true or false", isinstance(value, bool)
            if not valid:
                name = field.name.replace("_", "-")
                raise ConfigError(f"{name} has to be {allowed}, got {value!r}")

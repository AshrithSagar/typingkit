"""
Sizes in effect
=======
The sizes that TypeVars are bound to while a function under ``enforce_shapes`` runs.
"""
# src/typingkit/numpy/_typed/_sizes.py

from collections.abc import Mapping
from contextvars import ContextVar
from types import MappingProxyType

from typing_extensions import TypeVar

_NONE: Mapping[TypeVar, int] = MappingProxyType({})

method_sizes = ContextVar[Mapping[TypeVar, int]]("method_sizes", default=_NONE)
"""Those of the function's own TypeVars."""

class_sizes = ContextVar[Mapping[TypeVar, int]]("class_sizes", default=_NONE)
"""Those of the TypeVars of the class it is a method of."""

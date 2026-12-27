"""
Deprecated names
=======
"""
# src/typingkit/_deprecated.py

import warnings
from collections.abc import Callable
from typing import Any


def deprecated_names(
    module: str, namespace: dict[str, Any], renamed: dict[str, str]
) -> Callable[[str], Any]:
    """
    Build a module ``__getattr__`` that serves old names with a warning.

    ``renamed`` maps each old name to its replacement in ``namespace``.
    """

    def __getattr__(name: str) -> Any:
        new = renamed.get(name)
        if new is None:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(
            f"{module}.{name} is deprecated and will be removed in 0.3.0,"
            + f" use {new} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return namespace[new]

    return __getattr__

"""
Python version compatibility
=======
Evens out runtime typing behaviour that differs between Python versions.

Names that are merely missing on older versions (``NoDefault``, ``TypeForm``, and
``TypeVar`` with ``default=``) are imported from ``typing_extensions`` where needed,
since type checkers special-case that module. Only behaviour belongs here.
"""
# src/typingkit/_compat.py

import inspect
import sys
from types import UnionType
from typing import Any, Union  # pyright: ignore[reportDeprecated]

__all__ = [
    "is_union_origin",
    "subscript_origin",
    "signature_of",
]

_TYPING_UNION: Any = Union  # pyright: ignore[reportDeprecated]


def is_union_origin(origin: Any) -> bool:
    """
    Whether ``origin``, from ``typing.get_origin``, denotes a union.

    Before 3.14, ``X | Y`` has origin ``types.UnionType`` but ``Union[X, Y]`` and
    ``Literal[1] | Literal[2]`` have origin ``typing.Union``. 3.14 merged the two.
    """
    return origin is UnionType or origin is _TYPING_UNION


def subscript_origin(origin: Any, args: tuple[Any, ...]) -> Any:
    """
    Rebuild ``origin[*args]`` from the results of ``get_origin`` and ``get_args``.

    Before 3.14, ``types.UnionType`` can't be subscripted, so go through ``Union``.
    """
    if origin is UnionType:
        origin = _TYPING_UNION
    return origin[args[0] if len(args) == 1 else args]


def signature_of(func: Any, *, follow_wrapped: bool = True) -> inspect.Signature:
    """``inspect.signature``, also if a name in an annotation doesn't exist."""
    if sys.version_info >= (3, 14):
        from annotationlib import Format

        return inspect.signature(
            func, follow_wrapped=follow_wrapped, annotation_format=Format.FORWARDREF
        )
    return inspect.signature(func, follow_wrapped=follow_wrapped)  # pyright: ignore[reportUnreachable]

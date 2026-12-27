"""
Size limits
=======
Ranges of sizes, usable wherever a ``Literal`` size is: ``AtLeast``, ``AtMost`` and
``Between``.
"""
# src/typingkit/core/sizes.py

from typing import Any, Generic, NoReturn, get_args, get_origin, override

from typing_extensions import TypeVar

__all__ = [
    "SizeRange",
    "AtLeast",
    "AtMost",
    "Between",
]

Min = TypeVar("Min", bound=int, default=int)
Max = TypeVar("Max", bound=int, default=int)


class SizeRange(int):
    """Base of the size limits. They are only ever used as types."""

    def __new__(cls, *args: Any) -> NoReturn:
        raise TypeError("Size limits cannot be instantiated")

    @classmethod
    def bounds(cls, args: tuple[Any, ...], /) -> tuple[Any, Any]:
        """The lowest and highest size allowed, inclusive, from the type arguments."""
        raise NotImplementedError


class AtLeast(Generic[Min], SizeRange):
    """
    ``AtLeast[Literal[n]]``: a size of ``n`` or more::

        SizedList[AtLeast[Literal[1]], int]  # Not empty
    """

    @override
    @classmethod
    def bounds(cls, args: tuple[Any, ...], /) -> tuple[Any, Any]:
        return args[0], None


class AtMost(Generic[Max], SizeRange):
    """``AtMost[Literal[n]]``: a size of ``n`` or less."""

    @override
    @classmethod
    def bounds(cls, args: tuple[Any, ...], /) -> tuple[Any, Any]:
        return 0, args[0]


class Between(Generic[Min, Max], SizeRange):
    """``Between[Literal[m], Literal[n]]``: a size from ``m`` to ``n``, inclusive."""

    @override
    @classmethod
    def bounds(cls, args: tuple[Any, ...], /) -> tuple[Any, Any]:
        return args[0], args[1]


def is_size_range(tp: Any) -> bool:
    """Whether ``tp`` is a size limit, such as ``AtMost[Literal[3]]``."""
    origin = get_origin(tp) or tp
    return isinstance(origin, type) and issubclass(origin, SizeRange)


def get_size_bounds(tp: Any) -> tuple[Any, Any]:
    """The bounds of a size limit, for which ``is_size_range`` holds."""
    args = get_args(tp)
    return get_origin(tp).bounds(args) if args else (0, None)

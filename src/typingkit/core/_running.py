"""
Running functions
=======
What ``check_type`` and ``fits_type`` need to know about the function they are used in, while
it runs. Only functions that use them have this, as it takes time in each call.
"""
# src/typingkit/core/_running.py

from collections.abc import Iterator
from contextvars import ContextVar
from types import CodeType
from typing import Any, Protocol

from typingkit.checkers._settings import USED_INSIDE, defined_function
from typingkit.core._dims import Size


class Function(Protocol):
    """What is needed of the ``Function`` in ``_enforce``, which needs this module."""

    name: str
    defined_in: tuple[str, str]
    func: Any
    names: dict[str, Any]
    check: Any
    refusals: tuple[type[Exception], ...]
    codes: frozenset[int]
    body_types: Any


class Running:
    """One call of a function with ``enforce_types``, while its body runs."""

    __slots__: tuple[str, ...] = (
        "function",
        "owner",
        "sizes",
        "numbers",
        "has_new",
        "around",
    )

    def __init__(
        self,
        function: Function,
        owner: Any,
        sizes: dict[Any, Size],
        numbers: dict[Any, int] | None = None,
    ) -> None:
        self.function: Function = function
        self.owner: Any = owner
        # Those in effect, which are added to. None for a TypeVar without one
        self.sizes: dict[Any, Any] = sizes
        # Those of a ``Call``, if there is one
        self.numbers: dict[Any, int] = {} if numbers is None else numbers
        self.has_new: bool = False
        # The call that this one is in, whose function may have made one that runs here
        self.around: Running | None = running.get()


running = ContextVar[Running | None]("running", default=None)


def running_with(code: CodeType) -> Running | None:
    """The innermost call of the function that ``code`` is in. None if it isn't checked."""
    found = running.get()
    while found is not None and id(code) not in found.function.codes:
        found = found.around
    return found


def codes_with_checks(func: Any) -> frozenset[int]:
    """
    The ids of the code of ``func`` and what is defined inside of it, if any of that uses
    ``check_type`` or ``fits_type``. Else empty.
    """
    defined = defined_function(func)
    code = getattr(defined, "__code__", None)
    if not isinstance(code, CodeType):
        return frozenset()
    codes = list(_with_nested(code))
    names = {name for c in codes for name in (*c.co_names, *c.co_freevars)}
    if names.isdisjoint(USED_INSIDE):
        variables: dict[str, Any] = getattr(defined, "__globals__", {})
        # It may have another name here, or around the function
        values = [variables.get(name) for name in names]
        for cell in getattr(defined, "__closure__", None) or ():
            try:
                values.append(cell.cell_contents)
            except ValueError:  # Not set yet
                continue
        if not any(map(is_used_inside, values)):
            return frozenset()
    return frozenset(map(id, codes))


def is_used_inside(value: Any) -> bool:
    """Whether ``value`` is ``check_type`` or ``fits_type``."""
    try:
        return value.__module__ == _MODULE and value.__name__ in USED_INSIDE
    except Exception:  # Any object may be here, such as one with its own __getattr__
        return False


_MODULE = "typingkit.core._check_type"


def _with_nested(code: CodeType) -> Iterator[CodeType]:
    yield code
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from _with_nested(constant)

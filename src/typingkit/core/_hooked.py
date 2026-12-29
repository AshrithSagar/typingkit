"""
Hooked functions
=======
The decorators that the import hook adds. Unlike ``enforce_types``, they are for code that
wasn't written with typingkit in mind.
"""
# src/typingkit/core/_hooked.py

# pyright: reportPrivateUsage = false

import inspect
from collections.abc import Callable, Generator
from dataclasses import is_dataclass
from functools import wraps
from typing import Any, cast

from typingkit.checkers._rules import Checker, Rules
from typingkit.core._enforce import _HOOKED, checked_if_readable
from typingkit.core.dataclass import CheckedDataclass


def make_decorators(
    checker: Checker | str | None, rules: Rules | None
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """The decorators for functions and for dataclasses."""

    def decorate(func: Any) -> Any:
        if inspect.isasyncgenfunction(func):
            return func  # A wrapper can't pass on all that is done with one
        checked: Any = checked_if_readable(func, checker, rules)
        if inspect.isgeneratorfunction(func):
            checked = _as_generator(func, checked)
        setattr(checked, _HOOKED, func)
        return checked

    def decorate_dataclass(cls: Any) -> Any:
        members: dict[str, Any] = dict(cast(Any, vars(cls)))
        init = members.get("__init__")
        checks_itself: bool = issubclass(cls, CheckedDataclass)
        if (
            is_dataclass(cls)
            and not checks_itself
            and inspect.isfunction(init)
            and not hasattr(init, _HOOKED)  # Else it is written in the class
        ):
            setattr(cls, "__init__", decorate(init))
        return cls

    return decorate, decorate_dataclass


def _as_generator(func: Any, checked: Any) -> Any:
    """
    ``checked`` as a generator function, which others may ask for, such as pytest for a
    fixture. As always with those, nothing happens until the first item is asked for.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        items: Generator[Any, Any, Any] = checked(*args, **kwargs)
        return (yield from items)

    return wrapper

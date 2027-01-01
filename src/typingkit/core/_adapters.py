"""
Adapters
=======
Some type checkers have annotations of their own, which others don't know. An adapter reads
those of one, and gives typingkit's types for them. The rest of typingkit knows only this
file, and uses an adapter only for code whose settings have its ``static-type-checker``.
"""
# src/typingkit/core/_adapters.py

import sys
import warnings
from collections.abc import Callable
from importlib import import_module
from typing import Any, NamedTuple, Protocol

from typingkit.checkers._rules import ConfigError
from typingkit.checkers._settings import static_type_checker_for

__all__ = ["Adapter", "adapter_for"]


class Adapter(Protocol):
    """What the module of an adapter has."""

    def is_used_in(self, func: Any, names: dict[str, Any], /) -> bool:
        """Whether ``func`` has annotations that only this type checker knows."""
        ...

    def prepare(
        self, func: Any, names: dict[str, Any], /
    ) -> tuple[Any, dict[str, Any]]:
        """What to read the annotations of ``func`` from, and with which names."""
        ...

    def replace(self, tp: Any, /) -> Any:
        """``tp`` with the types of typingkit. The same object if there is no need."""
        ...


class _Place(NamedTuple):
    module: str
    needs: str  # A module that code has to import for these annotations


_PLACES = {"pyrefly": _Place("typingkit._pyrefly", needs="shape_extensions")}


def _load(place: _Place) -> Adapter:
    module: Any = import_module(place.module)
    adapter: Adapter = module
    return adapter


def adapter_for(
    func: Callable[..., Any], defined: Any, names: dict[str, Any]
) -> Adapter | None:
    """The adapter for the annotations of ``func``, which ``defined`` has."""
    for type_checker, place in _PLACES.items():
        if place.needs not in sys.modules:
            continue  # So this takes no time for those who don't use it
        if static_type_checker_for(func) == type_checker:
            try:
                return _load(place)
            except (ImportError, AttributeError) as error:
                raise ConfigError(
                    f'static-type-checker = "{type_checker}" doesn\'t work with this version of'
                    + f" {place.needs}: {error}"
                ) from error
        try:
            is_used = _load(place).is_used_in(defined, names)
        except Exception:  # Any, as this must not get in the way of other functions
            continue
        if is_used:
            name = getattr(defined, "__qualname__", defined)
            warnings.warn(
                f"{name}(...) has annotations that are for {type_checker} only, so they"
                + f' may not be checked. Set static-type-checker = "{type_checker}" in the'
                + " settings of typingkit to do so",
                RuntimeWarning,
                stacklevel=2,
            )
    return None

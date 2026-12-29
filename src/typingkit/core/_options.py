"""
RuntimeOptions
==============

Per-class, inheritable, optionally context-scoped configuration for
``RuntimeGeneric`` subclasses.

Public API
----------
RuntimeOptions          – base frozen-dataclass config attached to a class
RuntimeOptionsProxy     – ContextVar-backed scoped override (context manager)

Attaching options to a class
-----------------------------
Pass an ``options=`` keyword to the class statement — handled by
``RuntimeGeneric.__init_subclass__``:

    class MyClass(RuntimeGeneric[A, B],
                    options=ListOptions(validate_a=False)):
        ...

Options are inherited through the MRO; a subclass that does not pass
``options=`` inherits its nearest parent's options unchanged.

Subclassing RuntimeOptions
--------------------------
Add domain-specific flags by subclassing:

    @dataclass(frozen=True)
    class MyClassRuntimeOptions(RuntimeOptions):
        validate_a: bool = True
        validate_b: bool = True

Temporary overrides
--------------------
Use ``RuntimeOptions.scoped(...)`` as a context manager:

    with RuntimeOptions.scoped(validate=False):
        MyClass[Literal[3], Literal[4]](...)

Scoped options take precedence over class-level options for any
``__runtime_generic_post_init__`` call made within the ``with`` block,
across all ``RuntimeGeneric`` subclasses.  The override is thread- and
async-safe (backed by a ``ContextVar``).
"""
# src/typingkit/core/_options.py

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from typingkit._environment import IS_DISABLED

__all__ = [
    "RuntimeOptions",
]

# ── Scoped override ───────────────────────────────────────────────────────────

# The active ``scoped()`` calls, outermost first: the options class each was called
# on, and only the options passed to it, so the others keep their values.
_scoped_overrides: ContextVar[
    tuple[tuple[type[RuntimeOptions], dict[str, Any]], ...]
] = ContextVar("_scoped_overrides", default=())


# ── Options dataclass ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RuntimeOptions:
    """
    Immutable per-class configuration for ``RuntimeGeneric``.

    Attributes
    ----------
    validate : bool
        Whether to check anything. If ``False``, a class is a plain ``Generic``.
    propagate : bool
        Whether to check the children too, which are attributes that are a
        ``RuntimeGeneric`` themselves.
    """

    validate: bool = True
    propagate: bool = True

    # ── Merging ───────────────────────────────────────────────────────────────

    def merged(self, **overrides: Any) -> RuntimeOptions:
        """Return a new options object with `overrides` applied."""
        return replace(self, **overrides)

    # ── Scoped context manager ────────────────────────────────────────────────

    @classmethod
    def scoped(cls, **overrides: Any) -> _RuntimeOptionsScopedCtx:
        """
        Context manager for temporary option overrides.

        Only the options given are changed.  They add to those of any enclosing
        scope, so nested scopes compose correctly:

            with RuntimeOptions.scoped(validate=False):
                with RuntimeOptions.scoped(propagate=False):
                    ...  # both validate=False and propagate=False

        Called on a subclass, it affects only the classes using those options:

            with SizedListOptions.scoped(validate_length=False):
                ...  # lists of any length, dicts are still checked
        """
        return _RuntimeOptionsScopedCtx(cls, overrides)

    # ── Internal resolution ───────────────────────────────────────────────────

    @staticmethod
    def is_overridden() -> bool:
        """Whether anything but the options of a class counts now."""
        return global_default_runtime_options is not INITIAL_DEFAULT or bool(
            _scoped_overrides.get()
        )

    @staticmethod
    def is_turned_off() -> bool:
        """Whether ``validate`` is off for what has no options, such as a function."""
        is_on = global_default_runtime_options.validate
        for options_cls, overrides in _scoped_overrides.get():
            if options_cls is RuntimeOptions:  # Others are for some classes only
                is_on = overrides.get("validate", is_on)
        return not is_on

    @staticmethod
    def resolve(class_options: RuntimeOptions) -> RuntimeOptions:
        """
        Return the effective options for a call, merging scoped overrides.

        Scoped options (from ``RuntimeOptions.scoped(...)``) always win over
        class-level options, but only for the options that were passed to it.
        """
        if (
            global_default_runtime_options is INITIAL_DEFAULT
            and not _scoped_overrides.get()
        ):
            return class_options  # Nothing overrides them

        # Global default acts as a master override — if it disables validation,
        # nothing can re-enable it except explicitly passing scoped().
        effective = class_options
        if not global_default_runtime_options.validate and effective.validate:
            effective = _replaced(effective, (("validate", False),))
        if not global_default_runtime_options.propagate and effective.propagate:
            effective = _replaced(effective, (("propagate", False),))

        return _apply_scoped(effective)


def _apply_scoped(options: RuntimeOptions) -> RuntimeOptions:
    for options_cls, overrides in _scoped_overrides.get():
        if isinstance(options, options_cls):
            try:
                options = _replaced(options, tuple(overrides.items()))
            except TypeError:  # An option of a subclass that isn't hashable
                options = replace(options, **overrides)
    return options


@lru_cache(maxsize=256)
def _replaced(
    options: RuntimeOptions, overrides: tuple[tuple[str, Any], ...]
) -> RuntimeOptions:
    return replace(options, **dict(overrides))


# ── Context manager implementation ────────────────────────────────────────────


class _RuntimeOptionsScopedCtx:
    """Returned by ``RuntimeOptions.scoped()``; not part of the public API."""

    __slots__: tuple[str, ...] = ("_options_cls", "_overrides", "_token")

    def __init__(
        self, options_cls: type[RuntimeOptions], overrides: dict[str, Any]
    ) -> None:
        self._options_cls: type[RuntimeOptions] = options_cls
        if IS_DISABLED and "validate" in overrides:
            overrides = {**overrides, "validate": False}
        self._overrides: dict[str, Any] = overrides
        self._token: (
            Token[tuple[tuple[type[RuntimeOptions], dict[str, Any]], ...]] | None
        ) = None

    def __enter__(self) -> RuntimeOptions:
        options = replace(  # Rejects unknown options
            _apply_scoped(self._options_cls()), **self._overrides
        )
        self._token = _scoped_overrides.set(
            (*_scoped_overrides.get(), (self._options_cls, self._overrides))
        )
        return options

    def __exit__(self, *_: Any) -> None:
        if self._token is not None:
            _scoped_overrides.reset(self._token)
            self._token = None

    # Support async with as well
    async def __aenter__(self) -> RuntimeOptions:
        return self.__enter__()

    async def __aexit__(self, *args: Any) -> None:
        self.__exit__(*args)


@contextmanager
def turned_on() -> Generator[None]:
    """Check everything, whatever else says not to. For what has to give an answer."""
    token = _scoped_overrides.set(((RuntimeOptions, {"validate": True}),))
    try:
        yield
    finally:
        _scoped_overrides.reset(token)


# ── Global default ────────────────────────────────────────────────────────────

INITIAL_DEFAULT = RuntimeOptions()
_DEFAULT = RuntimeOptions(validate=False) if IS_DISABLED else INITIAL_DEFAULT
global_default_runtime_options: RuntimeOptions = _DEFAULT


def set_global_default_runtime_options(options: RuntimeOptions) -> None:
    """Turn off the options that are ``False`` in ``options``, for every class."""
    global global_default_runtime_options
    global_default_runtime_options = _DEFAULT if IS_DISABLED else options


def reset_global_default_runtime_options() -> None:
    """Undo ``set_global_default_runtime_options``."""
    global global_default_runtime_options
    global_default_runtime_options = _DEFAULT

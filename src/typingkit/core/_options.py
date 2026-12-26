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
``RuntimeGeneric.__init_subclass__``::

    class MyClass(RuntimeGeneric[A, B],
                    options=ListOptions(validate_a=False)):
        ...

Options are inherited through the MRO; a subclass that does not pass
``options=`` inherits its nearest parent's options unchanged.

Subclassing RuntimeOptions
--------------------------
Add domain-specific flags by subclassing::

    @dataclass(frozen=True)
    class MyClassRuntimeOptions(RuntimeOptions):
        validate_a: bool = True
        validate_b: bool = True

Temporary overrides
--------------------
Use ``RuntimeOptions.scoped(...)`` as a context manager::

    with RuntimeOptions.scoped(validate=False):
        MyClass[Literal[3], Literal[4]](...)

Scoped options take precedence over class-level options for any
``__runtime_generic_post_init__`` call made within the ``with`` block,
across all ``RuntimeGeneric`` subclasses.  The override is thread- and
async-safe (backed by a ``ContextVar``).
"""
# src/typingkit/core/_options.py

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "RuntimeOptions",
]

# ── Scoped override ───────────────────────────────────────────────────────────

# Only the options passed to ``scoped()``, so the others keep their values.
_scoped_overrides: ContextVar[dict[str, Any] | None] = ContextVar(
    "_scoped_overrides", default=None
)


# ── Options dataclass ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RuntimeOptions:
    """
    Immutable per-class configuration for ``RuntimeGeneric``.

    Fields
    ------
    validate : bool
        Master switch.  When ``False``, ``__runtime_generic_post_init__`` is
        skipped entirely — equivalent to plain ``Generic`` behaviour.  Takes
        effect both at the alias-call level (``_RuntimeGenericAlias.__call__``)
        and inside the post-init guard, so subclasses never see the call.

    propagate : bool
        Whether to walk ``__runtime_generic_iter_children__`` and propagate
        resolved types into child ``RuntimeGeneric`` instances.  Setting this
        to ``False`` validates `self` but stops at the boundary — useful when
        children manage their own lifecycle (e.g. lazy containers).
    """

    validate: bool = True
    propagate: bool = True

    # ── Merging ───────────────────────────────────────────────────────────────

    def merged(self, **overrides: Any) -> RuntimeOptions:
        """Return a new options object with `overrides` applied."""
        return replace(self, **overrides)

    # ── Scoped context manager ────────────────────────────────────────────────

    @staticmethod
    def scoped(**overrides: Any) -> _RuntimeOptionsScopedCtx:
        """
        Context manager for temporary option overrides.

        Only the options given are changed.  They add to those of any enclosing
        scope, so nested scopes compose correctly::

            with RuntimeOptions.scoped(validate=False):
                with RuntimeOptions.scoped(propagate=False):
                    ...  # both validate=False and propagate=False
        """
        return _RuntimeOptionsScopedCtx(overrides)

    # ── Internal resolution ───────────────────────────────────────────────────

    @staticmethod
    def resolve(class_options: RuntimeOptions) -> RuntimeOptions:
        """
        Return the effective options for a call, merging scoped overrides.

        Scoped options (from ``RuntimeOptions.scoped(...)``) always win over
        class-level options, but only for the options that were passed to it.
        """
        # Global default acts as a master override — if it disables validation,
        # nothing can re-enable it except explicitly passing scoped().
        effective = class_options
        if not global_default_runtime_options.validate and effective.validate:
            effective = replace(effective, validate=False)
        if not global_default_runtime_options.propagate and effective.propagate:
            effective = replace(effective, propagate=False)

        overrides = _scoped_overrides.get()
        return replace(effective, **overrides) if overrides else effective


# ── Context manager implementation ────────────────────────────────────────────


class _RuntimeOptionsScopedCtx:
    """Returned by ``RuntimeOptions.scoped()``; not part of the public API."""

    __slots__: tuple[str, ...] = ("_overrides", "_token")

    def __init__(self, overrides: dict[str, Any]) -> None:
        self._overrides: dict[str, Any] = overrides
        self._token: Token[dict[str, Any] | None] | None = None

    def __enter__(self) -> RuntimeOptions:
        overrides = (_scoped_overrides.get() or {}) | self._overrides
        options = replace(RuntimeOptions(), **overrides)  # Rejects unknown options
        self._token = _scoped_overrides.set(overrides)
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


# ── Global default ────────────────────────────────────────────────────────────

global_default_runtime_options: RuntimeOptions = RuntimeOptions()


def set_global_default_runtime_options(options: RuntimeOptions) -> None:
    global global_default_runtime_options
    global_default_runtime_options = options


def reset_global_default_runtime_options() -> None:
    global global_default_runtime_options
    global_default_runtime_options = RuntimeOptions()

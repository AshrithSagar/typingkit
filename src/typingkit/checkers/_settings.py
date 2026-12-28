"""
Settings
=======
Which checker and rules apply to a function: from arguments, ``configure`` and files.
"""
# src/typingkit/checkers/_settings.py

import inspect
import os
import sys
import tomllib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import fields
from functools import cache, partial
from pathlib import Path
from typing import Any, NamedTuple, cast, override

from typingkit.checkers._backends import Backend, make_backend, takes_rules, unknown
from typingkit.checkers._rules import Checker, ConfigError, Rules

__all__ = [
    "UNSET",
    "configure",
    "backend_for",
]


class _Unset:
    @override
    def __repr__(self) -> str:
        return "UNSET"


# A checker that isn't given, as None means no checker. Any, so that it fits a `checker`
UNSET: Any = _Unset()

_RULES = {field.name.replace("_", "-"): field.name for field in fields(Rules)}


class _Settings(NamedTuple):
    """What one place says, such as a file."""

    checker: Checker | str | None = UNSET
    rules: Rules = Rules()
    path: Path | None = None  # Of the file


_configured: dict[str, _Settings] = {}  # By the name of the package


def configure(
    package: str,
    *,
    checker: Checker | str | None = UNSET,
    rules: Rules | None = None,
) -> None:
    """
    Choose the checker and the rules for all functions of a package.

    - Call it when the package is imported, before its functions are first called
    - A published library needs it, as its ``pyproject.toml`` isn't installed
    - Covers subpackages too, whose own ``configure`` wins, setting by setting
    - Wins over ``pyproject.toml``, but not over the arguments of a decorator
    - Replaces what an earlier call set for the same ``package``

    ``checker`` is ``"builtin"``, ``"beartype"``, ``"typeguard"``, a function that takes
    a value and a type, its name as ``"package.module:function"``, or None to check
    only typingkit's own types.
    """
    _configured[package] = _Settings(checker, rules or Rules())


def _configured_for(module: str) -> Iterator[_Settings]:
    """What ``configure`` set for a module, from the longest name to the shortest."""
    while module:
        if module in _configured:
            yield _configured[module]
        module = module.rpartition(".")[0]


def _check_names(kind: str, table: dict[str, Any], names: Iterable[str]) -> None:
    for name in table:
        if name not in names:
            raise unknown(kind, name, names)


def _subtable(table: dict[str, Any], name: str) -> dict[str, Any]:
    found: Any = table.get(name, {})
    if not isinstance(found, dict):
        raise ConfigError(f"{name} has to be a table, got {found!r}")
    return cast(dict[str, Any], found)


# Each file is read once. Errors aren't cached, so a file can be fixed in a notebook
@cache
def _read(file: Path) -> _Settings:
    try:
        with file.open("rb") as opened:
            document = tomllib.load(opened)
        table = _subtable(_subtable(document, "tool"), "typingkit")
        _check_names("setting", table, ("checker", "rules"))
        checker = table.get("checker", UNSET)
        if checker is not UNSET and not isinstance(checker, str):
            raise ConfigError(f"checker has to be a string, got {checker!r}")
        rules = _subtable(table, "rules")
        _check_names("rule", rules, _RULES)
        values = {_RULES[name]: value for name, value in rules.items()}
        return _Settings(checker, Rules(**values), file)
    except ValueError as error:  # A ConfigError, or invalid TOML or UTF-8
        raise ConfigError(f"{file}: {error}") from error


def _defined(func: Callable[..., Any]) -> Callable[..., Any]:
    """The function inside of any wrappers and partials."""
    found: Callable[..., Any] = inspect.unwrap(func)
    while isinstance(found, partial):
        found = inspect.unwrap(found.func)
    return found


def _folder_of(func: Callable[..., Any], module: str) -> Path | None:
    """Where to look for the file of settings. None for code that gets none."""
    path = getattr(sys.modules.get(module), "__file__", None)
    if not path:
        code = getattr(func, "__code__", None) or getattr(
            getattr(func, "__call__", None), "__code__", None
        )
        if code is None:  # Written in C
            return None
        if not os.path.isfile(code.co_filename):  # Such as in a notebook, or exec
            return Path.cwd()
        path = code.co_filename
    # Links aren't followed, as a file in site-packages may be one
    return Path(os.path.abspath(path)).parent


def _from_file(func: Callable[..., Any], module: str) -> _Settings:
    """What the nearest ``pyproject.toml`` says for a function."""
    folder = _folder_of(func, module)
    if (
        folder is None
        or not {"site-packages", "dist-packages"}.isdisjoint(folder.parts)
        or not folder.is_dir()  # Inside a zip
    ):
        return _Settings()
    for parent in (folder, *folder.parents):
        file = parent / "pyproject.toml"
        if file.is_file():
            return _read(file)
    return _Settings()


def _package_name(module: str) -> str:
    """The name that ``configure`` knows a module by."""
    # With `python -m a.b`, and in the workers that multiprocessing starts from it
    if module in ("__main__", "__mp_main__"):
        spec = getattr(sys.modules.get(module), "__spec__", None)
        return getattr(spec, "name", module)
    return module


def backend_for(
    func: Callable[..., Any],
    checker: Checker | str | None,
    rules: Rules | None,
) -> Backend | None:
    """
    The checker for ``func``, given the arguments of its decorator. None for no checker.
    """
    func = _defined(func)
    module = getattr(func, "__module__", None) or ""
    file = _from_file(func, module)
    levels = [  # From strongest to weakest
        _Settings(checker, rules or Rules()),
        *_configured_for(_package_name(module)),
        file,
        _Settings("builtin"),
    ]
    chosen = next(i for i, level in enumerate(levels) if level.checker is not UNSET)
    checker = levels[chosen].checker
    if not takes_rules(checker):
        # Weaker rules were meant for another checker
        del levels[chosen + 1 :]

    # What the file has a part in, to say so in an error
    used = ["checker"] if levels[chosen] is file else []
    merged: dict[str, Any] = {}
    for name, field in _RULES.items():
        for level in levels:
            value = getattr(level.rules, field)
            if value is not None:
                merged[field] = value
                if level is file:
                    used.append(name)
                break
    try:
        return make_backend(checker, Rules(**merged))
    except Exception as error:
        if used:
            error.add_note(f"From {file.path}: {', '.join(used)}")
        raise

"""
Settings
=======
Which checker and rules apply to a function: from arguments, ``configure`` and files.
"""
# src/typingkit/checkers/_settings.py

import inspect
import os
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import fields
from functools import cache, partial
from pathlib import Path
from typing import Any, NamedTuple, cast, override

from typingkit.checkers._backends import (
    Backend,
    check_checker,
    make_backend,
    takes_rules,
    unknown,
)
from typingkit.checkers._rules import Checker, ConfigError, Rules

__all__ = [
    "UNSET",
    "USED_INSIDE",
    "configure",
    "check_arguments",
    "defined_function",
    "backend_for",
    "type_checker_for",
]


class _Unset:
    @override
    def __repr__(self) -> str:
        return "UNSET"


# A checker that isn't given, as None means no checker. Any, so that it fits a `checker`
UNSET: Any = _Unset()

USED_INSIDE = ("check_type", "fits_type")
"""The names of the functions of ``typingkit.core`` that check values inside of others."""

_RULES = {field.name.replace("_", "-"): field.name for field in fields(Rules)}


class _Settings(NamedTuple):
    """What one place says, such as a file."""

    checker: Checker | str | None = UNSET
    rules: Rules = Rules()
    path: Path | None = None  # Of the file
    type_checker: str | None = UNSET


TYPE_CHECKERS = ("pyrefly",)
"""Those with annotations of their own, which typingkit can read if it is told to."""

_OWN_FILE = "typingkit.toml"
_FILES = (_OWN_FILE, "pyproject.toml")  # The first of them in a folder is used

_configured: dict[str, _Settings] = {}  # By the name of the package
_used = set[str]()  # The names of the modules with functions that have their settings


def check_arguments(checker: Any, rules: Any) -> None:
    """Refuse what can't be a checker or rules. Imports nothing to find out."""
    if checker is not UNSET:
        check_checker(checker)
    if rules is not None and not isinstance(rules, Rules):
        raise ConfigError(f"rules has to be a Rules, got {rules!r}")


def _check_type_checker(name: Any) -> None:
    if name is UNSET or name is None or name in TYPE_CHECKERS:
        return
    if name == "mypy":
        raise ConfigError(
            "type-checker isn't needed for mypy. Add typingkit.mypy_plugin to the"
            + " plugins in the settings of mypy instead"
        )
    if not isinstance(name, str):
        raise ConfigError(f"type-checker has to be a string, got {name!r}")
    raise unknown("type-checker", name, TYPE_CHECKERS)


def configure(
    package: str,
    *,
    checker: Checker | str | None = UNSET,
    rules: Rules | None = None,
    type_checker: str | None = UNSET,
) -> None:
    """
    Choose the checker and the rules for all functions of a package.

    - Call it when the package is imported, before its functions are first called, as
      they keep the settings of that call. It warns if that has happened
    - A published library needs it, as its settings files aren't installed
    - Covers subpackages too, whose own ``configure`` wins, setting by setting
    - Wins over settings files, but not over the arguments of a decorator
    - Replaces what an earlier call set for the same ``package``

    ``checker`` is ``"builtin"``, ``"beartype"``, ``"typeguard"``, a function that takes
    a value and a type, its name as ``"package.module:function"``, or None to check
    only typingkit's own types.

    ``type_checker`` is ``"pyrefly"`` to also read the annotations that only Pyrefly
    knows, or None not to. It doesn't change which ``checker`` is used.
    """
    check_arguments(checker, rules)
    _check_type_checker(type_checker)
    before = _configured.get(package, _Settings())
    settings = _configured[package] = _Settings(
        checker, rules or Rules(), type_checker=type_checker
    )
    # Copied, as another thread may add to it
    if settings != before and any(
        name == package or name.startswith(f"{package}.") for name in _used.copy()
    ):
        warnings.warn(
            f"Functions of {package!r} that were called before keep their settings."
            + " Call configure before that, such as in the __init__.py of the package",
            RuntimeWarning,
            stacklevel=2,
        )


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
def _read(file: Path) -> _Settings | None:
    """What a file says. None if it has no settings of typingkit."""
    import tomllib  # Only here, as it takes time

    try:
        with file.open("rb") as opened:
            document = tomllib.load(opened)
        if file.name == _OWN_FILE:
            table = document
            if "tool" in table:
                raise ConfigError("write the settings without [tool.typingkit] here")
        else:
            tool = _subtable(document, "tool")
            if "typingkit" not in tool:
                return None
            table = _subtable(tool, "typingkit")
        _check_names("setting", table, ("checker", "rules", "type-checker"))
        checker = table.get("checker", UNSET)
        if checker is not UNSET and not isinstance(checker, str):
            raise ConfigError(f"checker has to be a string, got {checker!r}")
        type_checker = table.get("type-checker", UNSET)
        _check_type_checker(type_checker)
        rules = _subtable(table, "rules")
        _check_names("rule", rules, _RULES)
        values = {_RULES[name]: value for name, value in rules.items()}
        return _Settings(checker, Rules(**values), file, type_checker)
    except ValueError as error:  # A ConfigError, or invalid TOML or UTF-8
        raise ConfigError(f"{file}: {error}") from error


def defined_function(func: Callable[..., Any]) -> Any:
    """The function inside of any wrappers, partials and objects with ``__call__``."""
    found: Any = inspect.unwrap(func)
    while True:
        if isinstance(found, partial):
            found = found.func
        elif not hasattr(found, "__globals__") and hasattr(
            getattr(found, "__call__", None), "__globals__"
        ):
            found = found.__call__
        else:
            return found
        found = inspect.unwrap(found)


def _path_of(func: Any) -> Path | None:
    """The file of ``func``, or the working directory. None for code that uses neither."""
    written_in_python = hasattr(func, "__globals__")
    if written_in_python:
        file, name = map(func.__globals__.get, ("__file__", "__name__"))
    else:
        file, name = None, getattr(func, "__module__", None)
    if not file:
        # Second, as another module may have taken the name
        file = getattr(sys.modules.get(name or ""), "__file__", None)
    if not file and written_in_python:
        file = func.__code__.co_filename
        if not os.path.isfile(file):  # Such as in a notebook, or exec
            return Path.cwd()
    return Path(os.path.abspath(file)) if file else None


def _is_installed(path: Path) -> bool:
    return not {"site-packages", "dist-packages"}.isdisjoint(path.parts)


def _from_file(func: Any) -> _Settings:
    """What the nearest file with settings says for a function."""
    path = _path_of(func)
    # Links may lead into site-packages, or out of it to a cache
    if path is None or _is_installed(path) or _is_installed(path.resolve()):
        return _Settings()
    folder = path if path.is_dir() else path.parent
    if not folder.is_dir():  # Inside a zip
        return _Settings()
    for parent in (folder, *folder.parents):
        for name in _FILES:
            file = parent / name
            if file.is_file() and (settings := _read(file)) is not None:
                return settings
    return _Settings()


def _names_of(func: Any) -> Iterator[str]:
    """The names that ``configure`` may know the module of ``func`` by."""
    module = getattr(func, "__module__", None) or ""
    yield module
    # With `python -m a.b`, and in the workers that multiprocessing starts from it
    if module in ("__main__", "__mp_main__"):
        spec = getattr(func, "__globals__", {}).get("__spec__")
        if spec is not None:
            yield spec.name


def backend_for(
    func: Callable[..., Any],
    checker: Checker | str | None,
    rules: Rules | None,
) -> Backend | None:
    """
    The checker for ``func``, given the arguments of its decorator. None for no checker.
    """
    defined = defined_function(func)
    file = _from_file(defined)
    levels = [  # From strongest to weakest
        _Settings(checker, rules or Rules()),
        *(level for name in _names_of(defined) for level in _configured_for(name)),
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
        backend = make_backend(checker, Rules(**merged))
    except Exception as error:
        if used:
            error.add_note(f"Also used from {file.path}: {', '.join(used)}")
        raise
    _used.update(_names_of(defined))
    return backend


def type_checker_for(func: Callable[..., Any]) -> str | None:
    """The type checker whose own annotations ``func`` may have. None if not set."""
    defined = defined_function(func)
    for name in _names_of(defined):
        for level in _configured_for(name):
            if level.type_checker is not UNSET:
                return level.type_checker
    found = _from_file(defined).type_checker
    return None if found is UNSET else found

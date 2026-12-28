"""
Checkers
=======
What each checker refuses, and which rules it can follow.
"""
# tests/checkers/test_backends.py

import json
import sys
from typing import Any

import pytest

from typingkit.checkers import ConfigError, Rules, _backends
from typingkit.checkers._backends import make_backend

ERROR = "error"  # A ConfigError
LAST_IS_WRONG: list[object] = [*range(999), "a"]


@pytest.mark.parametrize(
    ("checker", "rule", "setting", "value", "hint", "fits"),
    [
        ("builtin", "int_as_float", None, 1, float, True),
        ("builtin", "int_as_float", True, 1, float, True),
        ("builtin", "int_as_float", False, 1, float, False),
        ("builtin", "bool_as_int", None, True, int, True),
        ("builtin", "bool_as_int", True, True, int, True),
        ("builtin", "bool_as_int", False, True, int, False),
        ("builtin", "items", None, LAST_IS_WRONG, list[int], False),
        ("builtin", "items", "all", LAST_IS_WRONG, list[int], False),
        ("builtin", "items", "some", LAST_IS_WRONG, list[int], False),
        ("beartype", "int_as_float", None, 1, float, False),
        ("beartype", "int_as_float", True, 1, float, True),
        ("beartype", "int_as_float", False, 1, float, False),
        ("beartype", "bool_as_int", None, True, int, True),
        ("beartype", "bool_as_int", True, True, int, True),
        ("beartype", "bool_as_int", False, [True], list[int], False),
        ("beartype", "bool_as_int", False, [1], list[int], True),
        ("beartype", "items", None, [1], list[int], True),
        ("beartype", "items", "some", [1], list[int], True),
        ("beartype", "items", "all", [1], list[int], ERROR),
        ("typeguard", "int_as_float", None, 1, float, True),
        ("typeguard", "int_as_float", True, 1, float, True),
        ("typeguard", "int_as_float", False, 1, float, ERROR),
        ("typeguard", "bool_as_int", None, True, int, True),
        ("typeguard", "bool_as_int", True, True, int, True),
        ("typeguard", "bool_as_int", False, True, int, ERROR),
        ("typeguard", "items", None, LAST_IS_WRONG, list[int], True),
        ("typeguard", "items", "some", LAST_IS_WRONG, list[int], True),
        ("typeguard", "items", "all", LAST_IS_WRONG, list[int], False),
    ],
)
def test_rules(
    checker: str,
    rule: str,
    setting: object,
    value: object,
    hint: Any,
    fits: bool | str,
) -> None:
    settings: Any = {rule: setting}
    rules = Rules(**settings)
    if fits == ERROR:
        with pytest.raises(ConfigError, match=rule.replace("_", "-")):
            make_backend(checker, rules)
        return
    backend = make_backend(checker, rules)
    assert backend is not None
    if fits:
        backend.check(value, hint)
    else:
        with pytest.raises(backend.refusals):
            backend.check(value, hint)


@pytest.mark.parametrize("value", [True, 1.5])
def test_beartype_rules_together(value: object) -> None:
    backend = make_backend("beartype", Rules(int_as_float=True, bool_as_int=False))
    assert backend is not None
    hint: Any = dict[str, int | float]
    if value is True:
        with pytest.raises(backend.refusals):
            backend.check({"a": value}, hint)
    else:
        backend.check({"a": value}, hint)


@pytest.mark.parametrize(
    ("value", "hint", "message"),
    [
        ("a", int, "expected 'int', got 'str'"),
        (["a"], list[int], r"expected 'list\[int\]', got \['a'\]"),
        (["a"] * 1000, list[int], r"got \['a', 'a', 'a', 'a', 'a', 'a', \.\.\.\]$"),
    ],
)
def test_builtin_error(value: object, hint: Any, message: str) -> None:
    backend = make_backend("builtin", Rules())
    assert backend is not None
    with pytest.raises(TypeError, match=message) as info:
        backend.check(value, hint)
    assert backend.refusals == (type(info.value),)
    assert type(info.value) is not TypeError


def test_beartype_unsupported_hint_is_not_a_refusal() -> None:
    backend = make_backend("beartype", Rules())
    assert backend is not None
    hint: Any = 1  # Not a type
    with pytest.raises(Exception) as info:
        backend.check(1, hint)
    assert not isinstance(info.value, backend.refusals)


@pytest.mark.parametrize(
    ("name", "function"),
    [("json:dumps", json.dumps), ("json:JSONEncoder.encode", json.JSONEncoder.encode)],
)
def test_named_function(name: str, function: object) -> None:
    backend = make_backend(name, Rules())
    assert backend == (function, (Exception,))


def test_function() -> None:
    def check(value: object, expected: object) -> None: ...

    assert make_backend(check, Rules()) == (check, (Exception,))


@pytest.mark.parametrize(
    ("checker", "message"),
    [
        ("beartyp", "Did you mean 'beartype'"),
        ("pydantic", "'builtin', 'beartype', 'typeguard', 'none'"),
        ("json:nothing", "json:nothing"),
        ("json:__name__", "isn't callable"),
        ("nothing_here:check", "nothing_here"),
        (":check", "package.module:function"),
        ("json:", "package.module:function"),
        (3, "isn't callable"),
    ],
)
def test_unknown_checker(checker: Any, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        make_backend(checker, Rules())


@pytest.mark.parametrize("checker", [None, "none"])
def test_no_checker(checker: str | None) -> None:
    assert make_backend(checker, Rules()) is None


@pytest.mark.parametrize("checker", [None, "none", "json:dumps", print])
@pytest.mark.parametrize(
    "rules", [Rules(int_as_float=True), Rules(bool_as_int=False), Rules(items="some")]
)
def test_checker_without_rules(checker: Any, rules: Rules) -> None:
    with pytest.raises(ConfigError, match="rules"):
        make_backend(checker, rules)


@pytest.mark.parametrize(
    ("rule", "setting"),
    [("int_as_float", 1), ("bool_as_int", "false"), ("items", "most"), ("items", True)],
)
def test_wrong_rule(rule: str, setting: object) -> None:
    settings: Any = {rule: setting}
    with pytest.raises(ConfigError, match=rule.replace("_", "-")):
        Rules(**settings)


@pytest.mark.parametrize("library", ["beartype", "typeguard"])
def test_missing_library(monkeypatch: pytest.MonkeyPatch, library: str) -> None:
    _backends._named_backend.cache_clear()  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setitem(sys.modules, library, None)
    with pytest.raises(ModuleNotFoundError) as info:
        make_backend(library, Rules())
    note = f'pip install "typingkit[{library}]"'
    assert any(note in line for line in info.value.__notes__)

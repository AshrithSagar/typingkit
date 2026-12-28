"""
Settings
=======
Which settings apply to a function, and where they come from.
"""
# tests/checkers/test_settings.py

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from typingkit.checkers import ConfigError, Rules, _settings, configure
from typingkit.checkers._backends import Backend, make_backend
from typingkit.checkers._settings import UNSET, backend_for

type Function = Callable[..., Any]
type Load = Callable[..., Function]


def backend(name: str) -> Backend | None:
    """A checker without rules. The same one each time, so that it can be compared."""
    return make_backend(name, Rules())


@pytest.fixture(autouse=True)
def nothing_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_settings, "_configured", {})


@pytest.fixture
def load(monkeypatch: pytest.MonkeyPatch) -> Load:
    """Import a new module at a path, and return the function in it."""

    def load(file: Path, name: str = "a.b") -> Function:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("def func(): ...\n")
        spec = importlib.util.spec_from_file_location(name, file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        function: Function = module.func
        return function

    return load


def write(folder: Path, text: str) -> Path:
    """Write the ``pyproject.toml`` of a project."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "pyproject.toml"
    file.write_text(text)
    return file


def made_with_exec(module: str | None = None) -> Function:
    namespace: dict[str, Any] = {} if module is None else {"__name__": module}
    exec("def func(): ...", namespace)
    function: Function = namespace["func"]
    return function


def settings_of(func: Function) -> Backend | None:
    return backend_for(func, UNSET, None)


CHECKER = '[tool.typingkit]\nchecker = "{}"\n'
RULES = "[tool.typingkit.rules]\n"


def test_nearest_file_wins(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    func = load(tmp_path / "src" / "a" / "b.py")
    assert settings_of(func) == backend("beartype")

    write(tmp_path / "inner", CHECKER.format("typeguard"))
    assert settings_of(load(tmp_path / "inner" / "b.py")) == backend("typeguard")

    write(tmp_path / "bare", '[project]\nname = "bare"\n')
    assert settings_of(load(tmp_path / "bare" / "b.py")) == backend("builtin")


def test_working_directory_is_ignored(
    tmp_path: Path, load: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "one", CHECKER.format("beartype"))
    write(tmp_path / "other", CHECKER.format("typeguard"))
    monkeypatch.chdir(tmp_path / "other")
    assert settings_of(load(tmp_path / "one" / "b.py")) == backend("beartype")
    assert settings_of(load(tmp_path / "none" / "b.py")) == backend("builtin")


def test_no_file_uses_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "one", CHECKER.format("beartype"))
    write(tmp_path / "other", CHECKER.format("typeguard"))
    notebook = made_with_exec()
    notebook.__module__ = "notebook"
    monkeypatch.setitem(sys.modules, "notebook", ModuleType("notebook"))

    monkeypatch.chdir(tmp_path / "one")
    for func in (made_with_exec(), notebook, partial(notebook)):
        assert settings_of(func) == backend("beartype")
    # Looked up at each call
    monkeypatch.chdir(tmp_path / "other")
    assert settings_of(notebook) == backend("typeguard")


def test_partial_uses_the_file_of_its_function(
    tmp_path: Path, load: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "one", CHECKER.format("beartype"))
    write(tmp_path / "other", CHECKER.format("typeguard"))
    monkeypatch.chdir(tmp_path / "other")
    installed = load(tmp_path / "one" / "site-packages" / "b.py", "installed")
    assert settings_of(partial(installed)) == backend("builtin")

    func = load(tmp_path / "one" / "b.py")

    @wraps(partial(func))
    def wrapper() -> None: ...

    nested = partial(wrapper)
    for each in (partial(func), partial(partial(func)), wrapper, nested):
        assert settings_of(each) == backend("beartype")
    configure("a", checker="builtin")
    assert settings_of(nested) == backend("builtin")


def test_working_directory_is_only_for_code_without_a_file(
    tmp_path: Path, load: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "other", CHECKER.format("typeguard"))
    monkeypatch.chdir(tmp_path / "other")
    # Written in C, so not of a notebook
    builtins: list[Function] = [print, [].append, partial(print)]
    for func in builtins:
        assert settings_of(func) == backend("builtin")

    # A module that isn't in sys.modules still has a file
    func = load(tmp_path / "site-packages" / "b.py")
    monkeypatch.delitem(sys.modules, "a.b")
    assert settings_of(func) == backend("builtin")

    class Call:
        def __call__(self) -> None: ...

    Call.__module__ = "nowhere"
    assert settings_of(Call()) == backend("builtin")


def test_generated_code_uses_the_file_of_its_module(
    tmp_path: Path, load: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "one", CHECKER.format("beartype"))
    write(tmp_path / "other", CHECKER.format("typeguard"))
    monkeypatch.chdir(tmp_path / "other")
    load(tmp_path / "one" / "b.py", "project")
    load(tmp_path / "one" / "site-packages" / "b.py", "installed")
    assert settings_of(made_with_exec("project")) == backend("beartype")
    assert settings_of(made_with_exec("installed")) == backend("builtin")
    assert settings_of(made_with_exec("nowhere")) == backend("typeguard")


def test_wrapped_function(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    func = load(tmp_path / "b.py")

    @wraps(func)
    def wrapper() -> None: ...

    wrapper.__module__ = __name__
    assert settings_of(wrapper) == backend("beartype")


@pytest.mark.parametrize("folder", ["site-packages", "dist-packages"])
def test_site_packages_get_no_settings(folder: str, tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    packages = tmp_path / ".venv" / "lib" / "python3.14" / folder
    assert settings_of(load(packages / "a" / "b.py")) == backend("builtin")
    assert settings_of(load(packages / "b.py")) == backend("builtin")


def test_linked_site_packages(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    load(tmp_path / "cache" / "b.py")
    packages = tmp_path / "site-packages"
    packages.mkdir()
    try:
        (packages / "b.py").symlink_to(tmp_path / "cache" / "b.py")
    except OSError:
        pytest.skip("Can't make links here")
    assert settings_of(load(packages / "b.py")) == backend("builtin")


def test_link_to_site_packages(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    packages = tmp_path / ".venv" / "lib" / "site-packages"
    load(packages / "b.py")
    try:
        (tmp_path / "deps").symlink_to(packages, target_is_directory=True)
        (tmp_path / "linked.py").symlink_to(packages / "b.py")
    except OSError:
        pytest.skip("Can't make links here")
    assert settings_of(load(tmp_path / "deps" / "b.py")) == backend("builtin")
    assert settings_of(load(tmp_path / "linked.py")) == backend("builtin")


def test_linked_file_uses_the_folder_of_the_link(tmp_path: Path, load: Load) -> None:
    write(tmp_path / "one", CHECKER.format("beartype"))
    write(tmp_path / "other", CHECKER.format("typeguard"))
    load(tmp_path / "other" / "b.py")
    try:
        (tmp_path / "one" / "b.py").symlink_to(tmp_path / "other" / "b.py")
    except OSError:
        pytest.skip("Can't make links here")
    assert settings_of(load(tmp_path / "one" / "b.py")) == backend("beartype")


@pytest.mark.parametrize("installed_first", [True, False])
def test_modules_of_the_same_name(
    installed_first: bool, tmp_path: Path, load: Load
) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    paths = [tmp_path / "utils.py", tmp_path / "site-packages" / "utils.py"]
    # The second replaces the first in sys.modules
    funcs = {
        path: load(path, "utils") for path in sorted(paths, reverse=installed_first)
    }
    assert len(funcs) == 2
    assert settings_of(funcs[paths[0]]) == backend("beartype")
    assert settings_of(funcs[paths[1]]) == backend("builtin")


def test_callables_use_the_file_of_their_code(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    func = load(tmp_path / "b.py")

    class Call:
        method = func
        __call__ = func

    class Wrapped:
        @wraps(func)
        def __call__(self) -> None: ...

    callables: list[Function] = [Call().method, Call(), partial(Call()), Wrapped()]
    for each in callables:
        assert settings_of(each) == backend("beartype")


def test_path_with_dots(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    write(tmp_path / "tests", CHECKER.format("typeguard"))
    path = Path(os.path.join(tmp_path, "tests", "..", "src", "b.py"))
    (tmp_path / "src").mkdir()
    assert settings_of(load(path)) == backend("beartype")


def test_zip_gets_no_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    archive = tmp_path / "library.zip"
    with zipfile.ZipFile(archive, "w") as file:
        file.writestr("typingkit_zipped.py", "def func(): ...\n")
    monkeypatch.syspath_prepend(archive)
    module: Any = importlib.import_module("typingkit_zipped")
    monkeypatch.setitem(sys.modules, module.__name__, sys.modules.pop(module.__name__))
    assert settings_of(module.func) == backend("builtin")
    # Nor those of the working directory, if its module can't be found
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, module.__name__)
    assert settings_of(module.func) == backend("builtin")


def test_order(tmp_path: Path, load: Load) -> None:
    func = load(tmp_path / "b.py")
    assert settings_of(func) == backend("builtin")
    write(tmp_path, CHECKER.format("beartype"))
    assert settings_of(func) == backend("beartype")
    configure("a", checker="typeguard")
    assert settings_of(func) == backend("typeguard")
    assert backend_for(func, "builtin", None) == backend("builtin")


def test_none_is_no_checker(tmp_path: Path, load: Load) -> None:
    func = load(tmp_path / "b.py")
    write(tmp_path, CHECKER.format("beartype"))
    assert backend_for(func, None, None) is None
    configure("a", checker=None)
    assert settings_of(func) is None
    configure("a")  # Replaces the one before
    assert settings_of(func) == backend("beartype")


def test_none_in_file(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("none"))
    assert settings_of(load(tmp_path / "b.py")) is None


def test_each_rule_by_itself(tmp_path: Path, load: Load) -> None:
    write(tmp_path, RULES + 'bool-as-int = false\nint-as-float = true\nitems = "some"')
    func = load(tmp_path / "b.py")
    assert backend_for(func, UNSET, Rules(int_as_float=False)) == make_backend(
        "builtin", Rules(int_as_float=False, bool_as_int=False, items="some")
    )
    configure("a", rules=Rules(items="all", int_as_float=True))
    assert backend_for(func, UNSET, Rules(int_as_float=False)) == make_backend(
        "builtin", Rules(int_as_float=False, bool_as_int=False, items="all")
    )


def test_configure_covers_subpackages(tmp_path: Path, load: Load) -> None:
    configure("a", checker="beartype", rules=Rules(bool_as_int=False))
    file = tmp_path / "b.py"
    expected = make_backend("beartype", Rules(bool_as_int=False))
    assert settings_of(load(file, "a")) == expected
    assert settings_of(load(file, "a.b")) == expected
    assert settings_of(load(file, "ab")) == backend("builtin")

    # The longer one wins, and the shorter one gives what it leaves open
    configure("a.b", rules=Rules(int_as_float=True))
    assert settings_of(load(file, "a.b.c")) == make_backend(
        "beartype", Rules(int_as_float=True, bool_as_int=False)
    )
    assert settings_of(load(file, "a.c")) == expected
    configure("a.b", checker="builtin", rules=Rules(bool_as_int=True))
    assert settings_of(load(file, "a.b")) == make_backend(
        "builtin", Rules(bool_as_int=True)
    )


@pytest.mark.parametrize("name", ["'a'", "__name__"])
def test_configure_covers_a_module_that_is_run(name: str, tmp_path: Path) -> None:
    package = tmp_path / "a"
    package.mkdir()
    (package / "__init__.py").touch()
    code = f"""
from typingkit.checkers import configure
from typingkit.checkers._settings import UNSET, backend_for
configure({name}, checker=None)
def func(): ...
print(__name__, func.__module__, backend_for(func, UNSET, None))
"""
    for file in ("b.py", "__main__.py"):
        (package / file).write_text(code)
    for module in ("a.b", "a"):
        result = subprocess.run(
            [sys.executable, "-m", module],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.stdout == "__main__ __main__ None\n", result.stderr


def test_configure_covers_the_main_module_of_a_worker(
    tmp_path: Path, load: Load, monkeypatch: pytest.MonkeyPatch
) -> None:
    # How multiprocessing names it, when it starts a new Python
    func = load(tmp_path / "b.py")
    monkeypatch.setitem(sys.modules, "__mp_main__", sys.modules["a.b"])
    func.__module__ = "__mp_main__"
    configure("a", checker=None)
    assert settings_of(func) is None


@pytest.mark.parametrize("checker", [json.dumps, "json:dumps", None, "none"])
def test_rules_with_own_function(checker: Any, tmp_path: Path, load: Load) -> None:
    write(tmp_path, RULES + "bool-as-int = false")
    func = load(tmp_path / "b.py")
    configure("a", rules=Rules(int_as_float=True))
    rules = Rules(bool_as_int=True)
    alone = make_backend(checker, Rules())

    # Weaker rules are left out
    assert backend_for(func, checker, None) == alone
    configure("a", checker=checker)
    assert settings_of(func) == alone

    # Those of the same level or a stronger one aren't
    with pytest.raises(ConfigError, match="rules"):
        backend_for(func, checker, rules)
    with pytest.raises(ConfigError, match="rules"):
        backend_for(func, UNSET, rules)
    configure("a", checker=checker, rules=rules)
    with pytest.raises(ConfigError, match="rules"):
        settings_of(func)


def test_own_function_and_rules_in_file(tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, CHECKER.format("json:dumps") + RULES + "bool-as-int = true")
    with pytest.raises(ConfigError, match="rules") as info:
        settings_of(load(tmp_path / "b.py"))
    assert str(file) in "".join(info.value.__notes__)


def test_rule_that_checker_cannot_follow(tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, RULES + 'items = "all"')
    func = load(tmp_path / "b.py")
    with pytest.raises(ConfigError, match="items") as info:
        backend_for(func, "beartype", None)
    assert info.value.__notes__ == [f"Also used from {file}: items"]


def test_unknown_checker_in_file(tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, CHECKER.format("beartyp"))
    func = load(tmp_path / "b.py")
    with pytest.raises(ConfigError, match="Did you mean 'beartype'") as info:
        settings_of(func)
    assert info.value.__notes__ == [f"Also used from {file}: checker"]
    # The file has no part in this one
    with pytest.raises(ConfigError) as info:
        backend_for(func, "typegard", None)
    assert not hasattr(info.value, "__notes__")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (RULES + "bool-as-imt = true", "Did you mean 'bool-as-int'"),
        (RULES + "bool_as_int = true", "Did you mean 'bool-as-int'"),
        (RULES + "x = true", "'int-as-float', 'bool-as-int', 'items'"),
        ('[tool.typingkit]\ncheker = "none"', "Did you mean 'checker'"),
        ("[tool.typingkit]\nx = 1", "'checker', 'rules'"),
    ],
)
def test_unknown_name(text: str, message: str, tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, text)
    with pytest.raises(ConfigError, match=message) as info:
        settings_of(load(tmp_path / "b.py"))
    assert str(file) in str(info.value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (RULES + 'bool-as-int = "no"', "bool-as-int has to be true or false"),
        (RULES + "items = 1", "items has to be"),
        ("[tool.typingkit]\nchecker = false", "checker has to be a string"),
        ("[tool.typingkit]\nrules = true", "rules has to be a table"),
        ("[tool]\ntypingkit = 1", "typingkit has to be a table"),
        ("tool = 1", "tool has to be a table"),
    ],
)
def test_wrong_type(text: str, message: str, tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, text)
    with pytest.raises(ConfigError, match=message) as info:
        settings_of(load(tmp_path / "b.py"))
    assert str(file) in str(info.value)


@pytest.mark.parametrize("content", [b"[tool", b'name = "\xff"'])
def test_invalid_toml(content: bytes, tmp_path: Path, load: Load) -> None:
    file = tmp_path / "pyproject.toml"
    file.write_bytes(content)
    func = load(tmp_path / "b.py")
    with pytest.raises(ConfigError) as info:
        settings_of(func)
    assert str(file) in str(info.value)

    # Can be fixed without a restart, such as in a notebook
    write(tmp_path, CHECKER.format("beartype"))
    assert settings_of(func) == backend("beartype")


def test_file_is_read_once(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    func = load(tmp_path / "b.py")
    assert settings_of(func) == backend("beartype")
    write(tmp_path, CHECKER.format("typeguard"))
    assert settings_of(func) == backend("beartype")


def test_unset_is_readable() -> None:
    assert repr(UNSET) == "UNSET"

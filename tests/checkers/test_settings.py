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
from typingkit.checkers._settings import UNSET, backend_for, static_type_checker_for
from typingkit.core import enforce_types

type Function = Callable[..., Any]
type Load = Callable[..., Function]


def backend(name: str) -> Backend | None:
    """A checker without rules. The same one each time, so that it can be compared."""
    return make_backend(name, Rules())


@pytest.fixture(autouse=True)
def nothing_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_settings, "_configured", {})
    monkeypatch.setattr(_settings, "_used", set())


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


def write(folder: Path, text: str, name: str = "pyproject.toml") -> Path:
    """Write the ``pyproject.toml`` of a project, or its ``typingkit.toml``."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / name
    file.write_text(text)
    return file


def made_with_exec(module: str | None = None) -> Function:
    namespace: dict[str, Any] = {} if module is None else {"__name__": module}
    exec("def func(): ...", namespace)
    function: Function = namespace["func"]
    return function


def settings_of(func: Function) -> Backend | None:
    return backend_for(func, UNSET, None)


# For tests that change the settings of a module again and again
CONFIGURES_LATE = pytest.mark.filterwarnings("ignore:Functions of")

CHECKER = '[tool.typingkit]\nruntime-type-checker = "{}"\n'
RULES = "[tool.typingkit.rules]\n"


def test_nearest_file_wins(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    func = load(tmp_path / "src" / "a" / "b.py")
    assert settings_of(func) == backend("beartype")

    write(tmp_path / "inner", CHECKER.format("typeguard"))
    assert settings_of(load(tmp_path / "inner" / "b.py")) == backend("typeguard")


@pytest.mark.parametrize(
    "text", ["", '[project]\nname = "bare"\n', "[tool.other]\nx = 1\n"]
)
def test_file_without_settings_is_skipped(
    text: str, tmp_path: Path, load: Load
) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    write(tmp_path / "member", text)
    func = load(tmp_path / "member" / "src" / "b.py")
    assert settings_of(func) == backend("beartype")


@pytest.mark.parametrize("name", ["pyproject.toml", "typingkit.toml"])
def test_files_are_not_merged(name: str, tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("beartype"))
    # Even if it is empty, so a project can go back to the defaults
    text = "[tool.typingkit]\n" if name == "pyproject.toml" else ""
    write(tmp_path / "member", text, name)
    func = load(tmp_path / "member" / "b.py")
    assert settings_of(func) == backend("builtin")


def test_own_file(tmp_path: Path, load: Load) -> None:
    write(tmp_path, 'runtime-type-checker = "beartype"\n', "typingkit.toml")
    assert settings_of(load(tmp_path / "a" / "b.py")) == backend("beartype")

    # Wins in the same folder, without looking at the other
    write(tmp_path, CHECKER.format("nonsense"))
    assert settings_of(load(tmp_path / "a" / "b.py")) == backend("beartype")

    # But the nearest folder comes first
    write(tmp_path / "near", CHECKER.format("typeguard"))
    assert settings_of(load(tmp_path / "near" / "b.py")) == backend("typeguard")


def test_rules_in_own_file(tmp_path: Path, load: Load) -> None:
    write(tmp_path, "[rules]\nbool-as-int = false\n", "typingkit.toml")
    expected = make_backend("builtin", Rules(bool_as_int=False))
    assert settings_of(load(tmp_path / "b.py")) == expected


def test_own_file_has_no_prefix(tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, CHECKER.format("beartype"), "typingkit.toml")
    with pytest.raises(ConfigError, match="without") as info:
        settings_of(load(tmp_path / "b.py"))
    assert str(file) in str(info.value)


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


@CONFIGURES_LATE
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
    configure("a", runtime_type_checker="builtin")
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


@CONFIGURES_LATE
def test_order(tmp_path: Path, load: Load) -> None:
    func = load(tmp_path / "b.py")
    assert settings_of(func) == backend("builtin")
    write(tmp_path, CHECKER.format("beartype"))
    assert settings_of(func) == backend("beartype")
    configure("a", runtime_type_checker="typeguard")
    assert settings_of(func) == backend("typeguard")
    assert backend_for(func, "builtin", None) == backend("builtin")


@CONFIGURES_LATE
def test_none_is_no_checker(tmp_path: Path, load: Load) -> None:
    func = load(tmp_path / "b.py")
    write(tmp_path, CHECKER.format("beartype"))
    assert backend_for(func, None, None) is None
    configure("a", runtime_type_checker=None)
    assert settings_of(func) is None
    configure("a")  # Replaces the one before
    assert settings_of(func) == backend("beartype")


def test_none_in_file(tmp_path: Path, load: Load) -> None:
    write(tmp_path, CHECKER.format("none"))
    assert settings_of(load(tmp_path / "b.py")) is None


@CONFIGURES_LATE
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


@CONFIGURES_LATE
def test_configure_covers_subpackages(tmp_path: Path, load: Load) -> None:
    configure("a", runtime_type_checker="beartype", rules=Rules(bool_as_int=False))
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
    configure("a.b", runtime_type_checker="builtin", rules=Rules(bool_as_int=True))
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
configure({name}, runtime_type_checker=None)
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
    configure("a", runtime_type_checker=None)
    assert settings_of(func) is None


@CONFIGURES_LATE
@pytest.mark.parametrize("checker", [json.dumps, "json:dumps", None, "none"])
def test_rules_with_own_function(checker: Any, tmp_path: Path, load: Load) -> None:
    write(tmp_path, RULES + "bool-as-int = false")
    func = load(tmp_path / "b.py")
    configure("a", rules=Rules(int_as_float=True))
    rules = Rules(bool_as_int=True)
    alone = make_backend(checker, Rules())

    # Weaker rules are left out
    assert backend_for(func, checker, None) == alone
    configure("a", runtime_type_checker=checker)
    assert settings_of(func) == alone

    # Those of the same level or a stronger one aren't
    with pytest.raises(ConfigError, match="rules"):
        backend_for(func, checker, rules)
    with pytest.raises(ConfigError, match="rules"):
        backend_for(func, UNSET, rules)
    configure("a", runtime_type_checker=checker, rules=rules)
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
    assert info.value.__notes__ == [f"Also used from {file}: runtime-type-checker"]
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
        (
            '[tool.typingkit]\nruntime-type-cheker = "none"',
            "mean 'runtime-type-checker'",
        ),
        ("[tool.typingkit]\nx = 1", "'runtime-type-checker', 'static-type-checker'"),
        # Neither of the two
        (
            '[tool.typingkit]\ntype-checker = "pyrefly"',
            "Unknown setting 'type-checker'",
        ),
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
        (
            "[tool.typingkit]\nruntime-type-checker = false",
            "runtime-type-checker has to be a string",
        ),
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


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"checker": "beartyp"}, "Did you mean 'beartype'"),
        ({"checker": "missing:"}, "Expected 'package.module:function'"),
        ({"checker": 3}, "isn't callable"),
        ({"rules": {"bool_as_int": False}}, "has to be a Rules, got {'bool_as_int'"),
        ({"rules": {}}, "has to be a Rules"),
    ],
)
def test_wrong_settings_in_code(settings: Any, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        enforce_types(**settings)(json.dumps)
    if "checker" in settings:
        settings = {"runtime_type_checker": settings["checker"]}
    with pytest.raises(ConfigError, match=message):
        configure("a", **settings)
    assert not _settings._configured


def test_configure_imports_no_checker() -> None:
    code = """
import sys
from typingkit.checkers import configure
for name in ("beartype", "typeguard", "missing:function"):
    configure("a", runtime_type_checker=name)
print({"beartype", "typeguard"} & sys.modules.keys())
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.stdout == "set()\n", result.stderr


class TestConfiguredLate:
    """Functions keep the settings of their first call."""

    @pytest.mark.parametrize("package", ["a", "a.b"])
    def test_warns(self, package: str, tmp_path: Path, load: Load) -> None:
        settings_of(load(tmp_path / "b.py"))
        with pytest.warns(RuntimeWarning, match=f"Functions of '{package}'") as caught:
            configure(package, runtime_type_checker=None)
        assert [warning.filename for warning in caught] == [__file__]
        # It still helps those that come later
        assert settings_of(load(tmp_path / "b.py")) is None

    def test_same_settings(
        self, tmp_path: Path, load: Load, recwarn: pytest.WarningsRecorder
    ) -> None:
        configure("a", runtime_type_checker="beartype", rules=Rules(int_as_float=True))
        settings_of(load(tmp_path / "b.py"))
        configure("a", runtime_type_checker="beartype", rules=Rules(int_as_float=True))
        configure("a.b")  # Says nothing
        assert not recwarn.list

    def test_other_modules(
        self, tmp_path: Path, load: Load, recwarn: pytest.WarningsRecorder
    ) -> None:
        settings_of(load(tmp_path / "b.py"))
        for package in ("a.b.c", "a.bc", "b"):
            configure(package, runtime_type_checker=None)
        assert not recwarn.list

    def test_after_settings_that_failed(
        self, tmp_path: Path, load: Load, recwarn: pytest.WarningsRecorder
    ) -> None:
        """They are read again on the next call, so nothing is kept."""
        func = load(tmp_path / "b.py")
        configure("a", runtime_type_checker="missing:function")
        with pytest.raises(ConfigError):
            settings_of(func)
        configure("a", runtime_type_checker=None)
        assert settings_of(func) is None
        assert not recwarn.list


@CONFIGURES_LATE
def test_type_checker(tmp_path: Path, load: Load) -> None:
    func = load(tmp_path / "a" / "b.py")
    assert static_type_checker_for(func) is None
    write(tmp_path, '[tool.typingkit]\nstatic-type-checker = "pyrefly"\n')
    assert static_type_checker_for(func) == "pyrefly"
    assert settings_of(func) == backend("builtin")  # Says nothing about this
    configure("a", runtime_type_checker="beartype")
    assert static_type_checker_for(func) == "pyrefly"
    configure("a.b", static_type_checker=None)
    assert static_type_checker_for(func) is None


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ('"pyrefli"', "Did you mean 'pyrefly'"),
        ('"mypy"', "typingkit.mypy_plugin"),
        ("3", "has to be a string"),
    ],
)
def test_wrong_type_checker(
    tmp_path: Path, load: Load, value: str, message: str
) -> None:
    write(tmp_path, f"[tool.typingkit]\nstatic-type-checker = {value}\n")
    with pytest.raises(ConfigError, match=message):
        static_type_checker_for(load(tmp_path / "a" / "b.py"))


def test_old_name_of_the_runtime_type_checker(tmp_path: Path, load: Load) -> None:
    file = write(tmp_path, '[tool.typingkit]\nchecker = "beartype"\n')
    func = load(tmp_path / "a" / "b.py")
    with pytest.warns(FutureWarning, match="is now runtime-type-checker"):
        assert settings_of(func) == backend("beartype")
    with pytest.warns(DeprecationWarning, match="is now runtime_type_checker") as seen:
        configure("c", checker="typeguard")
    assert seen[0].filename == __file__
    assert settings_of(made_with_exec("c")) == backend("typeguard")

    with pytest.raises(ConfigError, match="old name"):
        configure("c", checker=None, runtime_type_checker=None)
    _settings._read.cache_clear()
    file.write_text(file.read_text() + 'runtime-type-checker = "beartype"\n')
    with pytest.raises(ConfigError, match="old name"):
        settings_of(func)

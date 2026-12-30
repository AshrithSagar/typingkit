"""
Import hook tests
=======
Packages whose functions are checked without a decorator, also by pytest and in notebooks.
"""
# tests/checkers/test_import_hook.py

import ast
import asyncio
import importlib
import inspect
import os
import subprocess
import sys
import textwrap
import traceback
import typing
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import typingkit
from typingkit.checkers import ConfigError, Rules, install_import_hook
from typingkit.core import AnnotationError, SizeError
from typingkit.numpy import DimensionError

type Load = Callable[..., Any]

_names = iter(range(10**6))


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Load]:
    """Import a new module that has the given code, with the hook."""
    monkeypatch.syspath_prepend(tmp_path)

    def load(code: str, **settings: Any) -> Any:
        name = f"hooked_{next(_names)}"
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(code), encoding="utf-8")
        with install_import_hook(name, **settings):
            return importlib.import_module(name)

    before = sys.meta_path.copy()
    yield load
    assert sys.meta_path == before


def refuses(function: Any, *args: Any, **kwargs: Any) -> None:
    with pytest.raises(AnnotationError):
        function(*args, **kwargs)


# ── What is checked ───────────────────────────────────────────────────────────


def test_functions_and_methods(load: Load) -> None:
    module = load('''
        """The docstring."""
        from __future__ import annotations
        import functools, contextlib
        from collections.abc import Iterator
        from typing import NamedTuple

        def f(x: int, *rest: int, key: str = "", **more: float) -> str:
            return str(x) if x else x
        def plain(x): return x
        if True:
            def inside_if(x: int) -> None: ...
        async def later(x: int) -> int: return x
        @functools.cache
        def cached(x: int) -> int: return x
        @contextlib.contextmanager
        def manager(x: int) -> Iterator[int]: yield x

        class A:
            def __init__(self, x: int) -> None: self.x = x
            @property
            def p(self) -> int: return self.x
            @p.setter
            def p(self, value: int) -> None: self.x = value
            @staticmethod
            def s(x: int) -> A: return A(x)
            @classmethod
            def c(cls, x: int) -> A: return cls(x)
            def __new__(cls, x: int): return super().__new__(cls)
            class Inner:
                def m(self, a: A) -> None: ...
        class Row(NamedTuple):
            x: int
            def plus(self, other: int) -> int: return self.x + other
    ''')
    assert module.__doc__ == "The docstring."
    assert module.f(1, 2, key="a", b=1.0) == "1"
    for args, kwargs in [(("a",), {}), ((1, "a"), {}), ((1,), {"key": 1}), ((0,), {})]:
        refuses(module.f, *args, **kwargs)
    refuses(module.f, 1, b="a")
    refuses(module.inside_if, "a")
    refuses(module.cached, "a")
    refuses(module.A, "a")
    refuses(module.A.s, "a")
    refuses(module.A.c, "a")
    refuses(module.A.Inner().m, 1)
    with pytest.raises(AnnotationError):
        module.later("a").send(None)
    with pytest.raises(AnnotationError):
        module.manager("a").__enter__()
    with module.manager(3) as x:
        assert x == 3
    a = module.A(1)
    a.p = 2
    assert a.p == 2
    with pytest.raises(AnnotationError):
        a.p = "a"
    assert module.Row(1).plus(2) == 3
    refuses(module.Row(1).plus, "a")
    assert not hasattr(module.plain, "__wrapped__")


def test_sizes(load: Load) -> None:
    module = load("""
        from dataclasses import dataclass, field
        import numpy as np

        def dot[N: int](a: np.ndarray[tuple[N]], b: np.ndarray[tuple[N]]) -> float:
            return float(a @ b)

        @dataclass(frozen=True)
        class Batch[N: int]:
            x: np.ndarray[tuple[N]]
            y: np.ndarray[tuple[N]]
            names: list[str] = field(default_factory=list)
    """)
    import numpy as np

    two, three = np.ones(2), np.ones(3)
    assert module.dot(two, two) == 2
    module.Batch(two, two)
    module.Batch(three, three, ["a"])
    for function in module.dot, module.Batch:
        with pytest.raises(DimensionError, match="expected 2"):
            function(two, three)
    refuses(module.Batch, two, two, [1])


def test_checks_inside(load: Load) -> None:
    module = load("""
        from typingkit.core import check_type
        from typingkit.numpy import TypedNDArray

        def annotated[N: int](x: TypedNDArray[tuple[N]], y):
            check_type(y, TypedNDArray[tuple[N]])

        def bare[N: int](x, y):
            check_type(x, TypedNDArray[tuple[N]])
            check_type(y, TypedNDArray[tuple[N]])
    """)
    for function in module.annotated, module.bare:
        function(np.ones(3), np.ones(3))
        with pytest.raises(DimensionError):
            function(np.ones(3), np.ones(4))


def test_dataclasses(load: Load) -> None:
    module = load("""
        import dataclasses
        from dataclasses import dataclass
        from typingkit.core import TypedDataclass

        @dataclasses.dataclass(slots=True)
        class Slots:
            x: int
        @dataclass
        class Own:
            x: int
            def __init__(self, x: str) -> None: self.x = len(x)
        @dataclass(init=False)
        class NoInit:
            x: int
        @dataclass
        class Typed(TypedDataclass):
            x: int
        @dataclass
        class Child(Slots):
            y: str
    """)
    module.Slots(1)
    refuses(module.Slots, "a")
    assert module.Own("abc").x == 3
    refuses(module.Own, 3)
    module.NoInit()
    refuses(module.Typed, "a")
    refuses(module.Child, 1, 2)
    refuses(module.Child, "a", "a")


def test_what_is_left_out(load: Load) -> None:
    module = load("""
        import typing
        from typing import no_type_check, overload

        @no_type_check
        def skipped(x: int) -> int: return x
        @typing.no_type_check
        class Skipped:
            def m(self, x: int) -> int: return x
        def outer():
            def inner(x: int) -> int: return x
            return inner
        @overload
        def two(x: int) -> int: ...
        @overload
        def two(x: str) -> str: ...
        def two(x: int | str) -> int | str: return x
        async def items(x: int):
            yield x
        f = lambda x: x
    """)
    assert module.skipped("a") == module.Skipped().m("a") == module.outer()("a") == "a"
    assert len(typing.get_overloads(module.two)) == 2
    refuses(module.two, 1.5)
    assert inspect.isasyncgenfunction(module.items)


def test_numba_is_left_out(load: Load) -> None:
    module = load("""
        class numba:
            jit = staticmethod(lambda f: f)
        def njit(**_): return lambda f: f
        @numba.jit
        def f(x: int) -> int: return x
        @njit(cache=True)
        def g(x: int) -> int: return x
        def jit(f): return f
        @jit
        def h(x: int) -> int: return x
    """)
    assert module.f("a") == module.g("a") == "a"
    refuses(module.h, "a")


def test_functions_stay_what_they_are(load: Load) -> None:
    module = load("""
        from collections.abc import AsyncGenerator, Generator
        def generate(x: int) -> Generator[int, str, str]:
            got = yield x
            return got
        async def later(x: int) -> int: return x
        async def each(x: int) -> AsyncGenerator[int, str]:
            try:
                got = yield x
            except KeyError:
                got = -1
            yield got
        def plain(x: int, y: str = "a") -> int:
            '''Says something.'''
            return x
    """)
    assert inspect.isgeneratorfunction(module.generate)
    running = module.generate(1)
    assert next(running) == 1
    with pytest.raises(StopIteration) as info:
        running.send("a")
    assert info.value.value == "a"
    with pytest.raises(AnnotationError):
        next(module.generate("a"))
    assert inspect.iscoroutinefunction(module.later)
    assert inspect.isasyncgenfunction(module.each)

    async def run() -> None:
        items = module.each(1)
        assert await anext(items) == 1
        assert await items.athrow(KeyError()) == -1
        items = module.each(1)
        await anext(items)
        with pytest.raises(AnnotationError, match="yielded item"):
            await items.asend("a")
        with pytest.raises(AnnotationError):
            await anext(module.each("a"))

    asyncio.run(run())
    assert module.plain.__doc__ == "Says something."
    assert str(inspect.signature(module.plain)) == "(x: int, y: str = 'a') -> int"
    assert inspect.getsource(module.plain).startswith("def plain(")
    assert "_@typingkit" not in inspect.getsource(module)


def test_lines_in_tracebacks(load: Load) -> None:
    module = load("""
        def fail(
            x: int,
        ) -> None:
            raise ValueError
    """)
    with pytest.raises(ValueError) as info:
        module.fail(1)
    last = traceback.extract_tb(info.value.__traceback__)[-1]
    assert last.lineno == 5
    assert last.line == "raise ValueError"


# ── Annotations that can't be read ────────────────────────────────────────────


def test_missing_names_leave_out_one_parameter(load: Load) -> None:
    module = load("""
        from __future__ import annotations
        from typing import TYPE_CHECKING
        if TYPE_CHECKING:
            from somewhere import Missing

        def f(x: Missing, y: int) -> list[Missing]: return [x]
        def g(x: Missing) -> int: return x
    """)
    with pytest.warns(RuntimeWarning, match="f aren't checked, as 'Missing'") as caught:
        assert module.f(1, 2) == [1]
        assert module.g(1) == 1
    assert len(caught) == 1  # For the whole module
    assert caught[0].filename == module.__file__
    refuses(module.f, 1, "a")
    refuses(module.g, "a")


def test_missing_names_without_strings(load: Load) -> None:
    if sys.version_info < (3, 14):
        pytest.skip("Python evaluates them when the function is defined")
    module = load("""
        def f(x: Missing, y: int, z: Missing | None = None) -> None: ...
    """)
    with pytest.warns(RuntimeWarning, match="'Missing'"):
        module.f(1, 2)
    refuses(module.f, 1, "a")


def test_annotations_that_are_not_types(load: Load) -> None:
    module = load("""
        def f(x: "the first one", y: 3, z: int): return x
    """)
    with pytest.warns(RuntimeWarning, match="Some annotations of f aren't checked"):
        assert module.f(1, 2, 3) == 1
    refuses(module.f, 1, 2, "a")


# ── Settings ──────────────────────────────────────────────────────────────────


def test_checker_and_rules(load: Load) -> None:
    code = "def f(x: float) -> None: ..."
    load(code).f(1)
    refuses(load(code, rules=Rules(int_as_float=False)).f, 1)
    load(code, checker=None).f("a")
    with pytest.raises(ConfigError):
        install_import_hook("a", checker="nothing")


def test_a_decorator_wins(load: Load) -> None:
    module = load("""
        import functools
        from typingkit.core import enforce_types, SizedList
        from typing_extensions import TypeVar
        N = TypeVar("N", bound=int)

        @enforce_types(checker=None)
        def f(x: int, a: SizedList[N, int], b: SizedList[N, int]) -> None: ...

        def other(func):
            @functools.wraps(func)
            def wrapper(*args): return func(*args)
            return wrapper
        @enforce_types
        @other
        def g(x: int) -> int: return x
    """)
    module.f("a", [1], [1])
    with pytest.raises(SizeError):
        module.f("a", [1], [])
    assert module.g(1) == 1
    refuses(module.g, "a")


def test_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    code = "def f(x: int) -> None: ..."
    for name in "hooked_pkg", "hooked_pkg/sub", "hooked_pkgs", "hooked_other":
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(code)
    for name in "mod", "new":
        (tmp_path / "hooked_pkg" / "sub" / f"{name}.py").write_text(code)
    hook = install_import_hook(["hooked_pkg", "hooked_other"])
    try:
        for name in "hooked_pkg", "hooked_pkg.sub.mod", "hooked_other":
            refuses(importlib.import_module(name).f, "a")
        importlib.import_module("hooked_pkgs").f("a")
        # An older hook doesn't check them twice, nor ask the newer one again
        with install_import_hook("hooked_pkg.sub.new", checker=None):
            importlib.import_module("hooked_pkg.sub.new").f("a")
    finally:
        hook.uninstall()
    hook.uninstall()  # Nothing happens
    with pytest.warns(RuntimeWarning, match="hooked_other") as caught:
        install_import_hook("hooked_other").uninstall()
    assert caught[0].filename == __file__
    for wrong in "", "a b", "a..b", "a.*":
        with pytest.raises(ValueError, match="name of a package"):
            install_import_hook(wrong)


def test_in_the_package_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path / "hooks_itself").mkdir()
    (tmp_path / "hooks_itself" / "__init__.py").write_text(
        "from typingkit.checkers import install_import_hook\n"
        "with install_import_hook(__name__):\n    from hooks_itself.mod import f\n"
    )
    (tmp_path / "hooks_itself" / "mod.py").write_text("def f(x: int) -> None: ...")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = importlib.import_module("hooks_itself")
    refuses(module.f, "a")


def test_leaves_no_bytecode(load: Load, tmp_path: Path) -> None:
    module = load("def f(x: int) -> None: ...")
    cached = tmp_path / "__pycache__"
    assert not cached.exists() or not list(cached.glob(f"{module.__name__}*"))


# ── Pytest and notebooks ──────────────────────────────────────────────────────


def run(
    folder: Path, *args: str, **environment: str
) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        [sys.executable, *args],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": str(folder), **environment},
        capture_output=True,
        text=True,
    )


def test_pytest_plugin(tmp_path: Path) -> None:
    (tmp_path / "mine.py").write_text("def f(x: int) -> None: ...")
    (tmp_path / "conftest.py").write_text("import mine")
    (tmp_path / "test_it.py").write_text("import mine\ndef test(): mine.f('a')\n")
    options = ("-m", "pytest", "-q", "-p", "no:cacheprovider")
    assert run(tmp_path, *options).returncode == 0
    result = run(tmp_path, *options, "--typingkit-packages=mine, other")
    assert result.returncode == 1
    assert "AnnotationError" in result.stdout
    assert "imported before" not in result.stdout
    (tmp_path / "pytest.ini").write_text("[pytest]\ntypingkit_packages = mine\n")
    assert run(tmp_path, *options).returncode == 1
    assert run(tmp_path, *options, "--typingkit-packages=").returncode == 0


def test_notebooks() -> None:
    shell: Any = SimpleNamespace(ast_transformers=[])
    names: dict[str, Any] = {"__name__": "__main__"}

    def cell(code: str) -> None:
        tree = ast.parse(textwrap.dedent(code))
        for transformer in shell.ast_transformers:
            tree = transformer.visit(tree)
        exec(compile(tree, "<cell>", "exec"), names)

    cell("def before(x: int) -> None: ...")
    typingkit.load_ipython_extension(shell)
    typingkit.load_ipython_extension(shell)  # As with %reload_ext
    assert len(shell.ast_transformers) == 1
    cell("def f(x: int) -> None: ...")
    cell("x = 1")
    typingkit.unload_ipython_extension(shell)
    cell("def after(x: int) -> None: ...")
    names["before"]("a")
    names["after"]("a")
    refuses(names["f"], "a")


# ── Turned off by the environment ─────────────────────────────────────────────

OFF = """
import sys
from dataclasses import dataclass
from typing import Literal
from typingkit.core import *
from typingkit.checkers import install_import_hook

def f(x: int) -> None: ...
print(enforce_types(f) is f, enforce_types(checker=None)(f) is f)
SizedList[Literal[2], int](["a"]).append(1)
@dataclass
class A(TypedDataclass):
    x: int
A("a")
with install_import_hook("mine"):
    import mine
mine.f("a")
set_global_default_runtime_options(RuntimeOptions())
A("a")
reset_global_default_runtime_options()
A("a")
with RuntimeOptions.scoped(validate=True):
    A("a")
a = A("a")
a.x = "b"
print(a)
print(check_type("a", int), fits_type("a", int), fits_type(1, int))
try:
    enforce_types(int)
except TypeError:
    print("still says what is wrong with the code")
"""


def test_disabled_by_the_environment(tmp_path: Path) -> None:
    (tmp_path / "mine.py").write_text("def f(x: int) -> None: ...")
    for value in "1", "true", "Yes":
        result = run(tmp_path, "-c", OFF, TYPINGKIT_DISABLE=value)
        assert result.stderr == ""
        assert result.stdout.splitlines() == [
            "True True",
            "A(x='b')",
            "a False True",
            "still says what is wrong with the code",
        ]
    for value in "", "0", "off":
        assert "LengthError" in run(tmp_path, "-c", OFF, TYPINGKIT_DISABLE=value).stderr
    result = run(tmp_path, "-c", OFF, TYPINGKIT_DISABLE="maybe")
    assert "TYPINGKIT_DISABLE has to be 1 or 0, got 'maybe'" in result.stderr

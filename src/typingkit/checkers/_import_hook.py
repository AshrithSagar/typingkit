"""
Import hook
=======
Checks the functions of whole packages, by adding a decorator to each when its module is
imported.
"""
# src/typingkit/checkers/_import_hook.py

import ast
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from types import CodeType, ModuleType
from typing import Any, NamedTuple, override

from typingkit._environment import IS_DISABLED
from typingkit.checkers._rules import Checker, Rules
from typingkit.checkers._settings import UNSET, USED_INSIDE, check_arguments

__all__ = ["ImportHook", "install_import_hook", "Transformer"]


class Decorators(NamedTuple):
    """What the code of a module is given, for the settings of one hook."""

    function: Callable[[Any], Any]
    dataclass: Callable[[Any], Any]


_known: list[Decorators] = []  # Never removed, as modules that use them stay


def decorators(index: int) -> Decorators:
    """Those that the code of a module asks for."""
    return _known[index]


def register(checker: Checker | str | None, rules: Rules | None) -> int:
    """Make decorators with these settings. The number is for ``Transformer``."""
    # Only now, as that module needs this package
    from typingkit.core._hooked import make_decorators

    _known.append(Decorators(*make_decorators(checker, rules)))
    return len(_known) - 1


# ── Code ──────────────────────────────────────────────────────────────────────

# Not a name that code can have. With an underscore, so that `import *` leaves it out
_NAME = "_@typingkit"
_SKIPPED = frozenset({"overload", "no_type_check"})
# Those of Numba compile the code of a function, and can't do that with a wrapper
_NUMBA = frozenset({"njit", "cfunc", "guvectorize", "numba.jit", "nb.jit"})

type _Function = ast.FunctionDef | ast.AsyncFunctionDef


class Transformer(ast.NodeTransformer):
    """
    Adds a decorator to the functions and dataclasses of a module, but not to functions
    inside of others. Those are made again in each call, and so would be read each time.
    """

    def __init__(self, index: int) -> None:
        self.index: int = index
        self.is_used: bool = False

    @override
    def visit_Module(self, node: ast.Module) -> ast.Module:
        self.is_used = False
        self.generic_visit(node)
        if self.is_used:
            start = _start_of_code(node.body)
            line = node.body[start].lineno if start < len(node.body) else 1
            place: dict[str, Any] = dict.fromkeys(("lineno", "end_lineno"), line)
            place |= dict.fromkeys(("col_offset", "end_col_offset"), 0)
            alias = ast.alias("decorators", _NAME, **place)
            imported = ast.ImportFrom(__name__, [alias], 0, **place)
            node.body.insert(start, imported)
        return node

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._function(node)

    @override
    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef:
        return self._function(node)

    @override
    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        return node

    @override
    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        names = _names_of(node.decorator_list)
        if "no_type_check" in names:
            return node
        self.generic_visit(node)
        if "dataclass" in names:
            # Above the others, as it needs the ``__init__`` that they make
            decorator = self._decorator("dataclass", node.decorator_list[0])
            node.decorator_list.insert(0, decorator)
        return node

    def _function[F: _Function](self, node: F) -> F:
        names = _names_of(node.decorator_list)
        if names.isdisjoint(_SKIPPED | _NUMBA) and (
            _is_annotated(node) or _uses_checks(node)
        ):
            # Below the others, which may return something else than a function
            at = node.decorator_list[-1] if node.decorator_list else node
            node.decorator_list.append(self._decorator("function", at))
        return node

    def _decorator(self, name: str, at: ast.expr | ast.stmt) -> ast.expr:
        self.is_used = True
        call = ast.Call(ast.Name(_NAME, ast.Load()), [ast.Constant(self.index)], [])
        decorator = ast.Attribute(call, name, ast.Load())
        for node in ast.walk(decorator):
            if isinstance(node, ast.expr):
                ast.copy_location(node, at)
                # Else this seems to end after the whole function
                node.end_lineno, node.end_col_offset = node.lineno, node.col_offset
        return decorator


def _names_of(decorator_list: Iterable[ast.expr]) -> set[str]:
    """The names of decorators, and only their last part, as of ``@typing.overload``."""
    names = set[str]()
    for node in decorator_list:
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
            names.add(ast.unparse(node))
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names


def _is_annotated(node: _Function) -> bool:
    args = node.args
    every = (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
    return node.returns is not None or any(
        arg is not None and arg.annotation is not None for arg in every
    )


def _uses_checks(node: _Function) -> bool:
    """Whether sizes are checked inside of it, which are kept for a whole call."""
    names = {
        inner.id if isinstance(inner, ast.Name) else inner.attr
        for inner in ast.walk(node)
        if isinstance(inner, (ast.Name, ast.Attribute))
    }
    return not names.isdisjoint(USED_INSIDE)


def _start_of_code(body: Sequence[ast.stmt]) -> int:
    """Where the docstring and imports from ``__future__`` have ended."""
    for index, node in enumerate(body):
        is_docstring = (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if not is_docstring and not is_future:
            return index
    return len(body)


# ── Importing ─────────────────────────────────────────────────────────────────


class _Loader(SourceFileLoader):
    def __init__(self, fullname: str, path: str, index: int) -> None:
        super().__init__(fullname, path)
        self._index: int = index

    @override
    def get_code(self, fullname: str) -> CodeType:
        # Not from ``__pycache__``, nor into it, as this isn't the code of the file
        path = self.get_filename(fullname)
        tree = ast.parse(self.get_data(path), path)
        Transformer(self._index).visit(tree)
        code: Any = compile(tree, path, "exec", dont_inherit=True)
        return code  # type: ignore[no-any-return]


class ImportHook(MetaPathFinder):
    """
    Returned by ``install_import_hook``. As a context manager, it calls ``uninstall`` at
    the end.
    """

    def __init__(self, packages: tuple[str, ...], index: int) -> None:
        self._packages: tuple[str, ...] = packages
        self._index: int = index

    def covers(self, module: str) -> bool:
        """Whether this is one of the packages, or inside of one."""
        return any(
            module == package or module.startswith(f"{package}.")
            for package in self._packages
        )

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
        /,
    ) -> ModuleSpec | None:
        if not self.covers(fullname):
            return None
        for finder in tuple(sys.meta_path):
            if isinstance(finder, ImportHook):
                continue
            find_spec = getattr(finder, "find_spec", None)
            spec: ModuleSpec | None = (
                None if find_spec is None else find_spec(fullname, path, target)
            )
            if spec is not None:
                # Others do something else with the code, such as pytest for its tests
                if type(spec.loader) is SourceFileLoader:
                    spec.loader = _Loader(fullname, spec.loader.path, self._index)
                return spec
        return None

    def uninstall(self) -> None:
        """Stop checking modules that are imported from now on."""
        if self in sys.meta_path:
            sys.meta_path.remove(self)

    def __enter__(self) -> "ImportHook":
        return self

    def __exit__(self, *_: object) -> None:
        self.uninstall()


def _is_imported(name: str) -> bool:
    """Whether a module has been imported, and doesn't only call this meanwhile."""
    spec = getattr(sys.modules.get(name), "__spec__", None)
    return spec is not None and not getattr(spec, "_initializing", False)


def install_import_hook(
    packages: str | Iterable[str],
    *,
    checker: Checker | str | None = UNSET,
    rules: Rules | None = None,
) -> ImportHook:
    """
    Check the functions of whole packages, as if each had ``@enforce_types``:

        install_import_hook("my_package")

        import my_package  # Its functions are checked

    - Call it before the package is imported, or at the top of its ``__init__.py``. It
      covers the subpackages, and warns about modules that were imported before
    - Checks functions and methods with annotations, and the ``__init__`` that
      ``@dataclass`` makes. Not functions inside of others, and nothing with
      ``@typing.no_type_check``, nor what Numba compiles
    - If an annotation can't be read, that function isn't checked, with a
      ``RuntimeWarning``
    - ``checker`` and ``rules`` are as for ``enforce_types``, and so are the settings that
      count if they aren't given

    Returns a hook with ``uninstall``, which is also a context manager. Modules that were
    imported until then are still checked.
    """
    check_arguments(checker, rules)
    names = (packages,) if isinstance(packages, str) else tuple(packages)
    for name in names:
        if not all(part.isidentifier() for part in name.split(".")):
            raise ValueError(f"{name!r} isn't the name of a package or module")
    hook = ImportHook(names, 0)
    if IS_DISABLED:
        return hook
    hook = ImportHook(names, register(checker, rules))
    before = sorted(n for n in tuple(sys.modules) if hook.covers(n) and _is_imported(n))
    if before:
        shown = ", ".join(before[:3]) + (", ..." if len(before) > 3 else "")
        warnings.warn(
            f"These were imported before, so aren't checked: {shown}."
            + " Call install_import_hook before that",
            RuntimeWarning,
            stacklevel=2,
        )
    sys.meta_path.insert(0, hook)
    return hook

"""
Public API
=======
Everything a user needs is importable from a public path.
"""
# tests/test_public_api.py

import importlib
import subprocess
import sys
from typing import Any, Literal

import numpy as np
import pytest

from typingkit import core
from typingkit.numpy import DimensionError, Shaped, TypedNDArray, dims


@pytest.mark.parametrize("name", ["checkers", "core", "numpy", "numpy.dims", "values"])
def test_all_names_exist(name: str) -> None:
    module = importlib.import_module(f"typingkit.{name}")
    assert len(set(module.__all__)) == len(module.__all__)
    for public in module.__all__:
        assert hasattr(module, public)


@pytest.mark.parametrize("name", ["core", "numpy", "torch", "jax"])
def test_enforce_types_is_in_every_part(name: str) -> None:
    if name in ("torch", "jax"):
        pytest.importorskip(name)
    module = importlib.import_module(f"typingkit.{name}")
    assert "enforce_types" in module.__all__
    assert module.enforce_types is core.enforce_types


def test_public_operators_are_evaluated() -> None:
    dim: Any = dims.Sub[Literal[5], Literal[2]]
    Array: Any = TypedNDArray[tuple[dim]]
    assert Array(np.zeros(3)).shape == (3,)
    with pytest.raises(DimensionError):
        Array(np.zeros(4))


def test_custom_operator() -> None:
    class Half(dims.UnaryOp[dims.Arg1]):
        @classmethod
        def expr(cls, args: tuple[int], /) -> int:
            return args[0] // 2

    half: Any = Half
    Array: Any = TypedNDArray[tuple[half[Literal[6]]]]
    assert Array(np.zeros(3)).shape == (3,)
    with pytest.raises(DimensionError):
        Array(np.zeros(6))


def test_shaped() -> None:
    assert Shaped[2, 3]([[1, 2, 3], [4, 5, 6]]).shape == (2, 3)
    with pytest.raises(DimensionError):
        Shaped[2, 3]([[1, 2], [3, 4]])


def test_introspection_is_public() -> None:
    alias = core.SizedDict[Literal[2], str]
    assert core.get_runtime_args(alias) == (Literal[2], str, Any)
    assert core.is_runtime_specialised(alias)
    assert str in core.get_runtime_mapping(alias).values()
    assert core.resolve_runtime_annotation(list[int], alias) == list[int]


def import_without(libraries: str, *modules: str) -> str:
    """The error of a new Python that has none of ``libraries``, or nothing."""
    imports = "\n".join(f"import typingkit.{module}" for module in modules)
    code = f"""
import sys

class Missing:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name in {libraries.split()!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

sys.meta_path.insert(0, Missing)
{imports}
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    return result.stderr


def test_core_needs_no_other_library() -> None:
    assert import_without("numpy torch jax rich annotated_types", "core") == ""


def test_values_name_their_extra() -> None:
    error = import_without("annotated_types", "values")
    assert "ModuleNotFoundError" in error
    assert 'pip install "typingkit[annotated-types]"' in error


def test_core_leaves_slow_imports_for_later() -> None:
    assert import_without("difflib tomllib", "core") == ""


CHECKERS = ("checkers", "checkers._backends", "checkers._settings")


@pytest.mark.parametrize(
    "names", [("core",), CHECKERS, ("core", *CHECKERS), (*CHECKERS, "core")]
)
def test_needs_no_checker_library(names: tuple[str, ...]) -> None:
    assert import_without("numpy beartype typeguard", *names) == ""


def test_checkers_need_no_core() -> None:
    assert import_without("typingkit.core", *CHECKERS) == ""


@pytest.mark.parametrize("name", ["numpy", "torch", "jax", "tensorflow", "mlx"])
def test_missing_library_names_the_extra(name: str) -> None:
    error = import_without(name, name)
    assert "ModuleNotFoundError" in error
    assert f'pip install "typingkit[{name}]"' in error

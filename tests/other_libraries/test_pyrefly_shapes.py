"""
Shapes of Pyrefly
=======
``enforce_types`` for annotations that Pyrefly follows the shapes of, such as
``np.ndarray[[N, 4]]``. Needs ``pyrefly-shape-extensions``.
"""
# tests/other_libraries/test_pyrefly_shapes.py

# Only Pyrefly knows these annotations, and shape_extensions may be missing
# mypy: ignore-errors
# pyright: basic, reportMissingImports = false, reportInvalidTypeForm = false
# pyright: reportGeneralTypeIssues = false, reportArgumentType = false

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest

pytest.importorskip("shape_extensions")

from shape_extensions import Elements, Int, IntTuple, IntVar  # noqa: E402
from shape_extensions import TypeVar as ShapeVar  # noqa: E402

from typingkit.checkers import configure  # noqa: E402
from typingkit.core import SizeError, enforce_types  # noqa: E402
from typingkit.numpy import (  # noqa: E402
    DimensionError,
    DTypeError,
    RankError,
    TypedNDArray,
)

configure(__name__, static_type_checker="pyrefly")
configure("evaluated", static_type_checker="pyrefly")

F64 = np.dtype[np.float64]
LN = IntVar("LN")
LS = ShapeVar("LS", bound=IntTuple)
ones: Any = np.ones


@enforce_types
def project[B: IntVar, I: IntVar, O: IntVar](
    x: np.ndarray[[B, I]], w: np.ndarray[[I, O]], result: Any = None
) -> np.ndarray[[B, O]]:
    return x @ w if result is None else result


def test_sizes_are_compared() -> None:
    assert project(ones((2, 3)), ones((3, 5))).shape == (2, 5)
    with pytest.raises(DimensionError):
        project(ones((2, 3)), ones((4, 5)))
    with pytest.raises(RankError):
        project(ones(3), ones((3, 5)))
    with pytest.raises(DimensionError):
        project(ones((2, 3)), ones((3, 5)), ones((5, 2)))


def test_many_calls() -> None:
    # After some calls, quicker code takes over
    for size in range(1, 100):
        project(ones((2, size)), ones((size, 5)))
        with pytest.raises(DimensionError):
            project(ones((2, size)), ones((size + 1, 5)))


def test_fixed_sizes_and_dtype() -> None:
    @enforce_types
    def f(x: np.ndarray[[3, 4], F64]) -> None: ...

    f(ones((3, 4)))
    with pytest.raises(DimensionError):
        f(ones((3, 5)))
    with pytest.raises(DTypeError):
        f(ones((3, 4), np.int64))


# What the size N becomes, for N of 6
@enforce_types
def times[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[N * 4]]:
    return y


@enforce_types
def right_times[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[4 * N]]:
    return y


@enforce_types
def convolved[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[(N - 3) // 2 + 1]]:
    return y


@enforce_types
def negative[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[-N + 10]]:
    return y


@enforce_types
def power[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[N**2]]:
    return y


@enforce_types
def explicit[N: IntVar](x: np.ndarray[[N]], y: Any) -> np.ndarray[[IntVar[N] + 1]]:
    return y


@enforce_types
def legacy(x: np.ndarray[[LN]], y: Any) -> np.ndarray[[LN * 2]]:
    return y


@pytest.mark.parametrize(
    ("function", "size"),
    [
        (times, 24),
        (right_times, 24),
        (convolved, 2),
        (negative, 4),
        (power, 36),
        (explicit, 7),
        (legacy, 12),
    ],
)
def test_arithmetic(function: Any, size: int) -> None:
    for _ in range(40):
        function(ones(6), ones(size))
        with pytest.raises(DimensionError):
            function(ones(6), ones(size + 1))


def test_int() -> None:
    @enforce_types
    def head[N: IntVar, K: IntVar](
        x: np.ndarray[[N]], k: Int[K], p: Int[N] | None = None
    ) -> np.ndarray[[K]]:
        return x[:k]

    assert head(ones(5), 3).shape == (3,)
    head(ones(5), 3, 5)
    with pytest.raises(DimensionError):
        head(ones(5), 7)
    with pytest.raises((SizeError, DimensionError)):
        head(ones(5), 3, 4)


@enforce_types
def last_removed[S: IntTuple, N: IntVar](
    x: np.ndarray[[*S, N]], y: Any
) -> np.ndarray[S]:
    return y


@enforce_types
def with_elements[S: IntTuple](
    x: np.ndarray[[*Elements[S], 4]], y: Any
) -> np.ndarray[[2, *Elements[S]]]:
    return y


@enforce_types
def legacy_shape(x: np.ndarray[[*LS, LN]], y: Any) -> np.ndarray[LS]:
    return y


def test_any_number_of_dimensions() -> None:
    for function in (last_removed, legacy_shape):
        function(ones((2, 3, 4)), ones((2, 3)))
        function(ones(4), ones(()))
        with pytest.raises((DimensionError, RankError)):
            function(ones((2, 3, 4)), ones((3, 2)))
    with_elements(ones((5, 6, 4)), ones((2, 5, 6)))
    with pytest.raises((DimensionError, RankError)):
        with_elements(ones((5, 6, 4)), ones((2, 5, 7)))


def test_inside_of_other_types() -> None:
    @enforce_types
    def total[N: IntVar](
        xs: list[np.ndarray[[N]]], y: np.ndarray[[N]] | None = None
    ) -> tuple[np.ndarray[[N]], int]:
        return xs[0], len(xs)

    total([ones(3), ones(3)], ones(3))
    with pytest.raises(DimensionError):
        total([ones(3), ones(4)])
    with pytest.raises(DimensionError):
        total([ones(3)], ones(4))


def test_together_with_types_of_typingkit() -> None:
    # Works at runtime, but Pyrefly takes an IntVar only in its own annotations
    @enforce_types
    def f[N: IntVar](
        x: np.ndarray[[N]],
        y: TypedNDArray[tuple[N]],  # pyrefly: ignore
    ) -> None: ...

    f(ones(3), ones(3))
    with pytest.raises(DimensionError):
        f(ones(3), ones(4))


type Square[N: IntVar] = np.ndarray[[N, N]]


def test_alias() -> None:
    @enforce_types
    def f[N: IntVar](x: Square[N], y: np.ndarray[[N]]) -> None: ...

    f(ones((3, 3)), ones(3))
    with pytest.raises(DimensionError):
        f(ones((3, 4)), ones(3))
    with pytest.raises(DimensionError):
        f(ones((3, 3)), ones(4))


type Images[S: IntTuple] = np.ndarray[[*Elements[S], 3]]


def test_alias_is_used_twice() -> None:
    @enforce_types
    def f[M: IntVar, N: IntVar](x: Square[M], y: Square[N], z: Square) -> None: ...

    f(ones((3, 3)), ones((4, 4)), ones((5, 5)))
    with pytest.raises(DimensionError):
        f(ones((3, 3)), ones((4, 5)), ones((5, 5)))

    @enforce_types
    def g[S: IntTuple, T: IntTuple](
        x: Images[S], y: Images[T], z: np.ndarray[S], w: Images
    ) -> None: ...

    g(ones((2, 3)), ones((4, 5, 3)), ones(2), ones(3))
    with pytest.raises(DimensionError):
        g(ones((2, 3)), ones((4, 5, 3)), ones(3), ones(3))
    with pytest.raises(DimensionError):
        g(ones((2, 3)), ones((4, 5, 4)), ones(2), ones(3))


def test_methods_share_the_sizes_of_the_instance() -> None:
    class Linear[In: IntVar, Out: IntVar]:
        @enforce_types
        def __init__(self, weight: np.ndarray[[In, Out]]) -> None:
            self.weight = weight

        @enforce_types
        def __call__[B: IntVar](self, x: np.ndarray[[B, In]]) -> np.ndarray[[B, Out]]:
            return x @ self.weight

    layer = Linear(ones((3, 5)))
    assert layer(ones((2, 3))).shape == (2, 5)
    with pytest.raises(DimensionError, match="expected 3"):
        layer(ones((2, 4)))


def test_unknown_shape_is_accepted() -> None:
    @enforce_types
    def f(x: np.ndarray[IntTuple], y: np.ndarray) -> None: ...

    f(ones((3, 4)), ones(2))


# ── Without `from __future__ import annotations` ─────────────────────────────

_CODE = """
import numpy as np
from shape_extensions import Elements, Int, IntTuple, IntVar
from typingkit.core import enforce_types

LN = IntVar("LN")

@enforce_types
def same[N: IntVar](x: np.ndarray[[N]], y: np.ndarray[[N]]) -> None: ...

@enforce_types
def double[N: IntVar](x: np.ndarray[[N]], y: np.ndarray[[{double}]]) -> None: ...

@enforce_types
def old(x: np.ndarray[[LN]], y: np.ndarray[[LN * 2]]) -> None: ...
"""


def _run(double: str) -> dict[str, Any]:
    names: dict[str, Any] = {"__name__": "evaluated"}
    exec(compile(_CODE.format(double=double), "x", "exec", dont_inherit=True), names)
    return names


def test_evaluated_annotations() -> None:
    names = _run("IntVar[N] * 2")
    names["same"](ones(3), ones(3))
    names["double"](ones(3), ones(6))
    names["old"](ones(3), ones(6))
    for name in ("same", "double"):
        with pytest.raises(DimensionError):
            names[name](ones(3), ones(4))


@pytest.mark.skipif(sys.version_info < (3, 14), reason="evaluates N * 2 at once")
def test_arithmetic_in_lazy_annotations() -> None:
    names = _run("N * 2")
    for name in ("double", "old"):
        names[name](ones(3), ones(6))
        with pytest.raises(DimensionError):
            names[name](ones(3), ones(4))


def test_only_with_the_setting() -> None:
    code = _CODE.format(double="IntVar[N] * 2")
    names: dict[str, Any] = {"__name__": "not_configured"}
    exec(compile(code, "x", "exec", dont_inherit=True), names)
    with pytest.warns(RuntimeWarning, match='static-type-checker = "pyrefly"'):
        names["same"](ones(3), ones(4))  # Not checked


def test_nothing_changes_for_other_functions(recwarn: pytest.WarningsRecorder) -> None:
    names: dict[str, Any] = {"__name__": "not_configured", "enforce": enforce_types}
    exec("@enforce\ndef f[N: int](x: N, y: list[N]) -> None: ...", names)
    names["f"](3, [3])
    assert not recwarn.list


@pytest.mark.parametrize("type_checker", ["pyrefly", None])
def test_other_version_of_shape_extensions(type_checker: str | None) -> None:
    # In another process, as what is imported stays
    code = f"""
import sys, types
sys.modules["shape_extensions"] = types.ModuleType("shape_extensions")
from typingkit.checkers import ConfigError, configure
from typingkit.core import enforce_types
configure("__main__", static_type_checker={type_checker!r})

@enforce_types
def f(x: int) -> None: ...

try:
    f(1)
except ConfigError as error:
    print(error)
"""
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert ("doesn't work with this version" in done.stdout) == bool(type_checker)

"""
NumPy compatibility tests
=======
A ``TypedNDArray`` behaves like a NumPy array, apart from the checks when it is made. Each
operation here is run on both, and has to give the same result or error.
"""
# tests/arrays/test_numpy_compat.py

import copy
import operator
import pickle
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import SizedDataclass
from typingkit.numpy import DTypeError, RankError, TypedNDArray, enforce_shapes

N = TypeVar("N", bound=int, default=int)

ARRAYS: dict[str, Any] = {
    "0d": np.array(2.5),
    "1d": np.arange(1.0, 5),
    "2d": np.arange(1.0, 7).reshape(2, 3),
    "square": np.array([[2.0, 1], [1, 3]]),
    "3d": np.arange(24.0).reshape(2, 3, 4),
    "single": np.ones((1, 1), np.float32),
    "int": np.arange(1, 5),
    "bool": np.array([True, False]),
    "empty": np.zeros((0, 3)),
    "object": np.array([1, "a"], object),
    "str": np.array(["a", "bc"]),
    "record": np.array([(1, 2.0)], [("a", int), ("b", float)]),
    "complex": np.array([1 + 2j, 3]),
    "datetime": np.array(["2026-01-01", "2026-01-03"], "datetime64[D]"),
}

METHODS = """all any argmax argmin argsort copy cumsum diagonal flatten item max mean min
nonzero prod ravel round squeeze std sum tobytes tolist trace transpose var""".split()
REDUCTIONS = "all any argmax max mean min sum".split()
ATTRIBUTES = "T dtype flat imag nbytes ndim real shape size strides".split()

FUNCTIONS = """abs all any argmax array asanyarray asarray atleast_2d average copy
count_nonzero cumsum diff exp fft.fft flip isnan linalg.det linalg.eigh
linalg.inv linalg.norm linalg.svd max mean median modf nan_to_num ones_like ptp sign sort
sqrt squeeze sum trace unique zeros_like add.accumulate add.reduce""".split()
FUNCTIONS_OF_TWO = """add.outer allclose array_equal cross divmod dot inner isclose kron
linalg.solve matmul maximum outer vdot""".split()
OPERATORS = "add and_ eq floordiv ge lt matmul mod mul ne or_ pow sub truediv".split()


def _with(function: Callable[..., Any], a: Any, b: Any) -> Callable[[Any], Any]:
    """Call ``function`` with ``a`` and ``b``, or the array for one that is None."""
    return lambda x: function(x if a is None else a, x if b is None else b)


OPERATIONS: dict[str, Callable[[Any], Any]] = {
    "-x": operator.neg,
    "abs": abs,
    "x[0]": lambda x: x[0],
    "x[-1:]": lambda x: x[-1:],
    "x[()]": lambda x: x[()],
    "x[...]": lambda x: x[...],
    "x[x > 1]": lambda x: x[x > 1],
    "x[None]": lambda x: x[None],
    "x['a']": lambda x: x["a"],
    "list": list,
    "len": len,
    "bool": bool,
    "int": int,
    "float": float,
    "index": operator.index,
    "round": round,
    "hash": hash,
    "str": str,
    "repr": repr,
    "format": lambda x: f"{x:.2f}",
    "in": lambda x: 1 in x,
    "divmod": lambda x: divmod(x, 2),
    "pickle": lambda x: pickle.loads(pickle.dumps(x)),
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "astype": lambda x: x.astype(int),
    "reshape": lambda x: x.reshape(-1),
    "concatenate": lambda x: np.concatenate([x, x]),
    "stack": lambda x: np.stack([x, x]),
    "where": lambda x: np.where(x > 1, x, 0),
    "clip": lambda x: np.clip(x, 1, 2),
    "percentile": lambda x: np.percentile(x, 50),
    "einsum": lambda x: np.einsum("...->", x),
    "out": lambda x: np.add(x, 1, out=np.zeros(x.shape)),
    "+=": lambda x: operator.iadd(x, 1),
}
for name in METHODS:
    OPERATIONS[f"x.{name}()"] = operator.methodcaller(name)
for name in REDUCTIONS:
    OPERATIONS[f"x.{name}(axis=0)"] = operator.methodcaller(name, axis=0)
    OPERATIONS[f"x.{name}(keepdims)"] = operator.methodcaller(name, keepdims=True)
for name in ATTRIBUTES:
    OPERATIONS[f"x.{name}"] = operator.attrgetter(name)
for name in FUNCTIONS:
    OPERATIONS[f"np.{name}"] = operator.attrgetter(name)(np)
for name in FUNCTIONS_OF_TWO:
    OPERATIONS[f"np.{name}"] = _with(operator.attrgetter(name)(np), None, None)
for name in OPERATORS:
    function = getattr(operator, name)
    OPERATIONS[f"{name}(x, x)"] = _with(function, None, None)
    OPERATIONS[f"{name}(x, 2)"] = _with(function, None, 2)
    OPERATIONS[f"{name}(2, x)"] = _with(function, 2, None)
    OPERATIONS[f"{name}(scalar, x)"] = _with(function, np.float64(2), None)


def outcome(operation: Callable[[Any], Any], array: Any) -> Any:
    try:
        return operation(array)
    except Exception as error:
        return error


def assert_same(actual: Any, expected: Any) -> None:
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype)
        assert actual.tobytes() == expected.tobytes() or repr(actual) == repr(expected)
        return
    assert type(actual) is type(expected)
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            assert_same(actual_item, expected_item)
    elif not isinstance(expected, (Exception, np.flatiter)):
        assert repr(actual) == repr(expected)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_same_as_numpy(operation: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for array in ARRAYS.values():
            expected = outcome(OPERATIONS[operation], array.copy())
            assert_same(outcome(OPERATIONS[operation], TypedNDArray(array)), expected)


def test_results_that_are_arrays_stay_typed() -> None:
    a: Any = TypedNDArray(np.ones((2, 3)))
    for result in (a + 1, a.sum(axis=0), a.sum(keepdims=True), np.exp(a), a[0], a.T):
        assert type(result) is TypedNDArray


def test_subclasses() -> None:
    class Points(TypedNDArray[Any, Any]): ...

    a: Any = Points(np.ones((2, 3)))
    assert type(a + 1) is Points
    assert type(a.sum()) is np.float64


class TestScalars:
    """A NumPy scalar is fine where an array without dimensions is expected."""

    def test_enforce_shapes(self) -> None:
        @enforce_shapes
        def total(
            a: TypedNDArray[tuple[N], Any],
        ) -> TypedNDArray[tuple[()], np.dtype[np.float64]]:
            return a.sum()

        assert type(total(TypedNDArray(np.ones(3)))) is np.float64
        with pytest.raises(DTypeError):
            total(TypedNDArray(np.ones(3, int)))

    def test_dataclass(self) -> None:
        @dataclass
        class Loss(SizedDataclass[N]):
            each: TypedNDArray[tuple[N]]
            total: TypedNDArray[tuple[()]]

        make: Any = Loss
        each = np.ones(3)
        assert make(each, each.sum()).total == 3
        with pytest.raises(RankError):
            make(each.sum(), each.sum())

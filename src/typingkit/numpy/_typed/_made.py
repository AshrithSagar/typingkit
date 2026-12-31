"""
Random arrays
=======
The arrays that ``typingkit.strategies`` makes, for NumPy and other libraries.
"""
# src/typingkit/numpy/_typed/_made.py

# pyright: reportPrivateUsage = false

import contextlib
import importlib
import math
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple, cast, get_args, get_origin

import numpy as np
from hypothesis import assume
from hypothesis import strategies as st
from hypothesis.extra import numpy as nps
from typing_extensions import TypeVar

from typingkit.core._array_values import Every, Finite, SumsToOne
from typingkit.core._dims import Repeated
from typingkit.core._values import follow
from typingkit.core.generics import typevar_bound, unwrap_annotation
from typingkit.numpy._typed._arrays import ArrayCheck
from typingkit.numpy._typed.context import _extract_shape_dims
from typingkit.numpy._typed.ndarray import (
    TypedNDArray,
    _is_dtype_allowed,
    dtype_variable,
)

at: Any = None  # Without annotated-types, there are no rules either
with contextlib.suppress(ModuleNotFoundError):
    at = importlib.import_module("annotated_types")

# The simplest first, which Hypothesis goes back to
_NAMES = (
    "float64 float32 float16 int64 int32 int16 int8 uint8 uint16 uint32 uint64"
    + " bool complex128 complex64"
)
_DTYPES: tuple[np.dtype, ...] = tuple(map(np.dtype, _NAMES.split()))
_USUAL: tuple[np.dtype, ...] = _DTYPES[0], _DTYPES[1], _DTYPES[3]
# For a dtype that isn't one until it has a length or unit
_SPECIFIC: dict[Any, str] = {
    np.str_: "U3",
    np.bytes_: "S3",
    np.datetime64: "M8[s]",
    np.timedelta64: "m8[s]",
}


type Maker = Any
"""The one of ``typingkit.strategies``, which needs this module."""


def make_array(maker: Maker, tp: Any, ruled: Any) -> Any:
    """An array for ``tp``, which follows the rules in ``ruled`` if that isn't None."""
    cls: Any = get_origin(tp) or tp
    args = get_args(tp)
    dims = _extract_shape_dims(tp) if args else None
    shape = maker.shape((Repeated(Any),) if dims is None else dims)
    is_check = issubclass(cls, ArrayCheck)
    convert, is_known = _library(cls) if is_check else (None, _is_any)
    dtype = _dtype(maker, args[1] if len(args) > 1 else Any, is_known)
    limits = _limits(() if ruled is None else ruled.__metadata__)
    array = maker.draw(nps.arrays(dtype, shape, elements=_elements(dtype, limits)))
    if limits.sums_to_one:
        assume(array.size > 0)
        array = (array / array.sum(axis=-1, keepdims=True)).astype(dtype)
    if convert is not None:
        array = convert(array)
    elif issubclass(cls, TypedNDArray):
        array = cls(array)
    if ruled is not None:
        assume(follow(array, ruled))
    return array


# ── dtypes ────────────────────────────────────────────────────────────────────


def _is_any(_: np.dtype) -> bool:
    return True


def _is_small(dtype: np.dtype) -> bool:
    return dtype.name not in ("float64", "int64", "uint64", "complex128")


def _library(cls: Any) -> tuple[Any, Any]:
    """What makes an array of a library from one of NumPy, and which dtypes it keeps."""
    name = cls.array_type.__module__.partition(".")[0]
    if name == "torch":
        return importlib.import_module("torch").from_numpy, _is_any
    if name in ("jax", "jaxlib"):
        jax: Any = importlib.import_module("jax")
        return jax.numpy.asarray, _is_any if jax.config.jax_enable_x64 else _is_small
    if name == "tensorflow":
        return importlib.import_module("tensorflow").constant, _is_any
    if name == "mlx":
        return importlib.import_module("mlx.core").array, _is_small
    raise TypeError(f"Can't make a {cls.__name__}. Give a strategy for it")


def _dtype(maker: Maker, tp: Any, is_known: Any) -> np.dtype:
    variable = dtype_variable(tp)
    if variable in maker.dtypes:
        same: np.dtype = maker.dtypes[variable]
        return same
    tp = unwrap_annotation(tp)
    if isinstance(tp, TypeVar):
        tp = unwrap_annotation(typevar_bound(tp))
    scalar: Any = Any
    if get_origin(tp) is np.dtype:
        scalar = unwrap_annotation(get_args(tp)[0])
    choices = [
        dtype
        for dtype in (_USUAL if scalar is Any else _DTYPES)
        if _is_dtype_allowed(dtype, scalar)
    ]
    # Only if there are others, as it may ask for one that can't be kept
    choices = [dtype for dtype in choices if is_known(dtype)] or choices
    if not choices:
        try:
            specific: Any = _SPECIFIC.get(scalar, scalar)
            choices = [np.dtype(specific)]
        except TypeError:
            raise TypeError(
                f"Can't make an array with the dtype {scalar}. Give a strategy for it"
            ) from None
    chosen: np.dtype = maker.draw(st.sampled_from(choices))
    if variable is not None:
        maker.dtypes[variable] = chosen
    return chosen


# ── Numbers ───────────────────────────────────────────────────────────────────


class _Limits(NamedTuple):
    """What each number has to be, as far as that is known. Others are left out later."""

    rules: tuple[Any, ...] = ()
    is_finite: bool = False
    sums_to_one: bool = False


def _limits(metadata: Iterable[Any]) -> _Limits:
    rules: list[Any] = []
    is_finite = sums_to_one = False
    for item in metadata:
        rule = getattr(item, "func", None)
        if isinstance(rule, Every):
            rules.extend(_single_rules(rule.metadata))
        is_finite = is_finite or isinstance(rule, Finite)
        sums_to_one = sums_to_one or isinstance(rule, SumsToOne)
    return _Limits(tuple(rules), is_finite, sums_to_one)


def _single_rules(rules: Iterable[Any]) -> Iterator[Any]:
    for rule in rules:
        if isinstance(rule, at.GroupedMetadata):
            yield from _single_rules(cast(Iterable[Any], rule))
        else:
            yield rule


def _elements(dtype: np.dtype, limits: _Limits) -> st.SearchStrategy[Any]:
    if limits.sums_to_one:
        # Not too different, so that the sum is precise
        return st.integers(1, 9).map(dtype.type)
    is_float = dtype.kind in "fc"
    options: dict[str, Any] = {}
    if is_float and (limits.is_finite or limits.rules):
        options.update(allow_nan=False)
    if is_float and limits.is_finite:
        options.update(allow_infinity=False)
    if dtype.kind in "iuf":
        for rule in limits.rules:
            options.update(_bounds(rule, dtype))
    elements: st.SearchStrategy[Any] = nps.from_dtype(dtype, **options)
    return elements


def _bounds(rule: Any, dtype: np.dtype) -> dict[str, Any]:
    """The least and most that ``rule`` allows, as numbers that ``dtype`` has."""
    least = {at.Gt: "gt", at.Ge: "ge"}.get(type(rule))
    if least is not None:
        bound = getattr(rule, least)
        return {"min_value": _nearest(bound, dtype, 1, isinstance(rule, at.Gt))}
    most = {at.Lt: "lt", at.Le: "le"}.get(type(rule))
    if most is not None:
        bound = getattr(rule, most)
        return {"max_value": _nearest(bound, dtype, -1, isinstance(rule, at.Lt))}
    return {}


def _nearest(bound: Any, dtype: np.dtype, sign: int, is_excluded: bool) -> Any:
    """The number of ``dtype`` that is the next to ``bound``, in the direction ``sign``."""
    if dtype.kind != "f":
        number = sign * math.ceil(sign * bound)
        number += sign if is_excluded and number == bound else 0
        limits: Any = np.iinfo(cast(Any, dtype))
        return min(max(number, int(limits.min)), int(limits.max))
    found: Any = dtype.type(bound)
    if (float(found) - bound) * sign < 0 or (is_excluded and float(found) == bound):
        found = np.nextafter(found, dtype.type(sign * np.inf))
    return float(found)

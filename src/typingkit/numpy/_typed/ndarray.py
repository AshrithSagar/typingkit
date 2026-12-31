"""
NDArray
=======

``TypedNDArray`` is a ``numpy.ndarray`` subclass with static shape + dtype
typing 'and' runtime shape/dtype validation powered by ``RuntimeGeneric``.

Construction lifecycle
----------------------
Because ``np.ndarray`` instances are created via ``np.array(...).view(cls)``
rather than a normal ``__new__`` / ``__init__`` chain, the standard
``_RuntimeGenericAlias.__call__`` path cannot fire
``__runtime_generic_post_init__`` directly.

Instead the bridge is ``__array_finalize__``, which numpy guarantees to call
after 'every' ``.view()`` — including the one triggered during a specialised
``TypedNDArray[...]()`` call:

    _RuntimeGenericAlias.__call__
        resolves effective RuntimeOptions
        if not opts.validate → super().__call__ only, no ContextVars set
        else:
            sets _runtime_alias_ctx = TypedNDArray[tuple[3], np.dtype[np.int32]]
            -> TypedNDArray.__new__
                -> np.array(...)
                -> arr.view(TypedNDArray)
                    -> TypedNDArray.__array_finalize__   ← bridge fires here
                        alias = __runtime_generic_pending_alias__()
                        __runtime_generic_post_init__(alias)
                            _runtime_validated guard
                            __runtime_generic_validate__(alias)  ← shape/dtype
            resets _runtime_alias_ctx (already None — consumed above)

``__runtime_generic_pending_alias__`` resets the ContextVar on first read, so
subsequent ``__array_finalize__`` calls from slicing / further views see
``None`` and skip validation gracefully.
"""
# src/typingkit/numpy/_typed/ndarray.py

# pyright: reportPrivateUsage = false

# Names like ``np._OrderKACF`` exist only in numpy's stubs, so annotations here must
# never be evaluated at runtime. Python 3.14+ is lazy by default; this covers 3.12/3.13.
from __future__ import annotations

import builtins
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NoReturn,
    Protocol,
    Self,
    TypeAlias,
    TypeVarTuple,
    cast,
    get_args,
    get_origin,
    overload,
    override,
)
from typing import Literal as L

import numpy as np
import numpy._typing as npt_
import numpy.typing as npt
from typing_extensions import TypeVar

from typingkit._compat import is_union_origin
from typingkit.core._dimexpr import (
    _resolve_dim,
    computed_constraint,
    is_computed,
)
from typingkit.core._dims import (
    Broadcasting,
    BroadcastTo,
    CantBroadcast,
    DTypeOf,
    Found,
    Repeated,
    Size,
    broadcast_all,
    broadcasts_to,
    exact_dims,
    flat_dims,
    is_variable,
    is_variadic,
    map_dims,
    match_dims,
)
from typingkit.core._options import RuntimeOptions
from typingkit.core._sizes import class_sizes, method_sizes
from typingkit.core._validators import (
    describe_lengths,
    is_length_allowed,
    length_constraint,
)
from typingkit.core.generics import (
    AliasInfo,
    RuntimeGeneric,
    alias_info,
    remember_checked,
    typevar_bound,
    unwrap_annotation,
)
from typingkit.core.sizes import is_size_range

if TYPE_CHECKING:
    # A stub, so there is no source
    from typingkit.numpy._typed._static import (  # pyright: ignore[reportMissingModuleSource]
        StaticNDArray,
    )
else:
    StaticNDArray = np.ndarray

## ── Typings ──────────────────────────────────────────────────────────────────

_ShapeRest = TypeVarTuple("_ShapeRest")

# ``numpy`` privates
_Shape: TypeAlias = tuple[int, ...]
_AnyShape: TypeAlias = tuple[Any, ...]

if TYPE_CHECKING:
    # A TypeVarTuple has no bound, so tuple[*Batch, N] doesn't fit one of int. At runtime,
    # sizes that aren't integers are refused.
    _ShapeT_co = TypeVar(
        "_ShapeT_co", bound=_AnyShape, default=_AnyShape, covariant=True
    )
else:
    _ShapeT_co = TypeVar("_ShapeT_co", bound=_Shape, default=_AnyShape, covariant=True)
_DTypeT_co = TypeVar("_DTypeT_co", bound=np.dtype, default=np.dtype, covariant=True)

_ScalarT_co = TypeVar("_ScalarT_co", bound=np.generic, default=Any, covariant=True)
_NonObjectScalarT = TypeVar(
    "_NonObjectScalarT",
    bound=np.bool | np.number | np.flexible | np.datetime64 | np.timedelta64,
)

_ArrayT_co = TypeVar("_ArrayT_co", bound=np.ndarray, covariant=True)


class _SupportsArray(Protocol[_ArrayT_co]):
    def __array__(self, /) -> _ArrayT_co: ...


## ── Exceptions ───────────────────────────────────────────────────────────────


class ShapeError(Exception):
    """Raised when array shape doesn't match expected shape."""


class RankError(ShapeError):
    """Raised when array rank doesn't match expected dimensions."""


class DimensionError(ShapeError):
    """Raised when some dimension doesn't match expected."""


class DTypeError(Exception):
    """Raised when array dtype doesn't match expected dtype."""


## ── Options ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NDArrayOptions(RuntimeOptions):
    """
    Per-class options for ``TypedNDArray``.

    Attributes
    ----------
    validate_shape : bool
        Whether to check the shape.
    validate_dtype : bool
        Whether to check the dtype.
    """

    validate_shape: bool = True
    validate_dtype: bool = True


_DEFAULT_NDARRAY_OPTIONS = NDArrayOptions()

## ── Runtime validation ───────────────────────────────────────────────────────


_ABSTRACT_SCALARS: frozenset[Any] = frozenset(
    {
        np.generic,
        np.number,
        np.integer,
        np.signedinteger,
        np.unsignedinteger,
        np.inexact,
        np.floating,
        np.complexfloating,
        np.flexible,
        np.character,
    }
)


def _is_dtype_allowed(actual: np.dtype, expected: Any) -> bool:
    """Whether ``np.dtype[expected]`` describes ``actual``."""
    expected = unwrap_annotation(expected)
    if isinstance(expected, TypeVar):
        expected = unwrap_annotation(typevar_bound(expected))
    if expected is Any:
        return True
    if is_union_origin(get_origin(expected)):
        return any(_is_dtype_allowed(actual, arg) for arg in get_args(expected))
    # Abstract types too, such as np.floating
    if isinstance(expected, type) and issubclass(actual.type, expected):
        return True
    if expected in _ABSTRACT_SCALARS:
        return False  # NumPy can't convert these to a dtype, to compare them
    return bool(actual == expected)


def _validate_dtype(
    expected: GenericAlias | TypeVar | type[np.dtype], actual: np.dtype
) -> None:
    """
    Validate dtype at runtime.

    ### References:
    - https://numpy.org/doc/stable/reference/arrays.dtypes.html#checking-the-data-type
    """

    expected = unwrap_annotation(expected)

    # ~TypeVar
    if isinstance(expected, TypeVar):
        expected = unwrap_annotation(typevar_bound(expected))

    # np.dtype[...]
    if isinstance(expected, GenericAlias):
        if get_origin(expected) is np.dtype:
            if not (args := get_args(expected)):
                return None
            assert len(args) == 1
            exp = args[0]

            if not _is_dtype_allowed(actual, exp):
                name = exp.__name__ if isinstance(exp, type) else exp
                raise DTypeError(f"expected {name}, got {actual}")
        else:
            raise TypeError(f"Invalid dtype specification. {expected} is not a dtype")

    # <class np.dtype>
    if expected is np.dtype:
        return None

    return None  # Fallback


_ANY_DIMS: _AnyShape = (Repeated(Any),)


def shape_dims(shape: Any) -> _AnyShape:
    """The dimensions in a shape. Those of ``Any``, or another unknown one, can vary."""
    shape = unwrap_annotation(shape)
    return flat_dims(get_args(shape)) if get_origin(shape) is tuple else _ANY_DIMS


def _resolve_shape(args: _AnyShape) -> _AnyShape:
    return map_dims(_resolve_dim, flat_dims(args))


def _validate_shape(expected: _AnyShape, actual: _Shape) -> None:
    """Validate shapes at runtime."""

    dims = match_dims(expected, actual)
    if dims is None:
        count = sum(not is_variadic(dim) for dim in expected)
        limit = "" if count == len(expected) else "at least "
        if limit and len(actual) >= count:  # Too many to be broadcast
            count, limit = len(exact_dims(expected)), "at most "
        raise RankError(f"Expected {limit}{count} dimensions, got {len(actual)}")

    bindings = dict[TypeVar, tuple[int, int]]()
    # store: TypeVar -> (first_index, first_value)

    broadcast = dict[Any, list[tuple[int, int]]]()

    for exp, act, idx in dims:
        if not isinstance(act, int) or idx is None:
            continue  # Any sizes of a TypeVarTuple
        origin: Any = get_origin(exp)

        # TypeVar | Literal[1]
        if isinstance(exp, Broadcasting):
            broadcast.setdefault(exp.variable, []).append((idx, act))
            constraint = length_constraint(typevar_bound(exp.variable))
            if constraint is None or act == 1 or is_length_allowed(act, constraint):
                continue
            raise DimensionError(
                f"Dimension {idx}: expected 1 or {describe_lengths(constraint)}, got {act}"
            )

        # Literal
        if origin is Literal:
            args = get_args(exp)
            if act not in args:
                expected_str = f"{args[0]}" if len(args) == 1 else f"one of {set(args)}"
                raise DimensionError(
                    f"Dimension {idx}: expected {expected_str}, got {act}"
                )

        # TypeVar
        elif isinstance(exp, TypeVar):
            constraint = length_constraint(typevar_bound(exp))
            if constraint is not None and not is_length_allowed(act, constraint):
                raise DimensionError(
                    f"Dimension {idx}: expected {describe_lengths(constraint)}, got {act}"
                )
            if exp in bindings:
                prev_index, prev_value = bindings[exp]
                if prev_value != act:
                    raise DimensionError(
                        "Inconsistent dimensions.\n"
                        + f"Found Dimension {prev_index} to be {prev_value} and Dimension {idx} to be {act}"
                        + f" but both were constrained to the same TypeVar {exp}."
                    )
            else:
                bindings[exp] = (idx, act)

        # (Concrete) int
        elif isinstance(exp, int):
            if exp != act:
                raise DimensionError(
                    f"Shape mismatch: expected {expected}, got {actual}"
                )

        # Size limit, or a union that includes one
        elif is_size_range(exp) or is_union_origin(origin):
            constraint = length_constraint(exp)
            if constraint is not None and not is_length_allowed(act, constraint):
                raise DimensionError(
                    f"Dimension {idx}: expected {describe_lengths(constraint)}, got {act}"
                )

        # Anything else is a relaxed dimension, such as int or Any

    for variable, found in broadcast.items():
        known = bindings.get(variable)
        try:
            broadcast_all(
                [act for _, act in found], None if known is None else known[1]
            )
        except CantBroadcast as error:
            raise DimensionError(
                f"Dimension {found[error.index][0]} [{variable}]: {error.size} {error}"
            ) from None


class ShapeSpec:
    """
    The dimensions an array has to have, prepared to accept a shape quickly. What isn't
    accepted that way goes through ``_validate_shape``, which has the final say.
    """

    __slots__: tuple[str, ...] = (
        "dims",
        "least",
        "is_variadic",
        "is_matched",
        "fixed",
        "repeated",
        "is_simple",
        "typevars",
        "computed",
    )

    def __init__(self, dims: _AnyShape) -> None:
        self.dims: _AnyShape = dims
        position = next((i for i, d in enumerate(dims) if is_variadic(d)), len(dims))
        # How many dimensions there have to be, and whether there may be more
        self.is_variadic: bool = position < len(dims)
        self.least: int = len(dims) - self.is_variadic
        # Whether only ``match_dims`` knows what each dimension has to be
        self.is_matched: bool = False
        # Indices with the sizes they allow, and pairs of indices with equal sizes. After
        # a part with any number of dimensions, they count from the end.
        self.fixed: list[tuple[int, frozenset[Any]]] = []
        self.repeated: list[tuple[int, int]] = []
        self.is_simple: bool = Ellipsis not in dims
        # The TypeVars with their indices, only the first ones. A slice for a TypeVarTuple
        self.typevars: list[tuple[Any, Any]] = []
        self.computed: list[tuple[int, Any]] = []
        first = dict[Any, int]()
        for index, dim in enumerate(dims):
            if index > position:
                index -= len(dims)
            origin = get_origin(dim)
            if isinstance(dim, TypeVarTuple):
                self.typevars.append((slice(index, index - self.least or None), dim))
            elif isinstance(dim, Repeated):
                if dim.dim is not int and dim.dim is not Any:
                    self.is_matched, self.is_simple = True, False
            elif isinstance(dim, (Broadcasting, BroadcastTo)):
                self.is_matched, self.is_simple = True, False
            elif isinstance(dim, TypeVar):
                if length_constraint(typevar_bound(dim)) is not None:
                    self.is_simple = False
                if dim in first:
                    self.repeated.append((first[dim], index))
                else:
                    first[dim] = index
                    self.typevars.append((index, dim))
            elif origin is Literal:
                self.fixed.append((index, frozenset(get_args(dim))))
            elif isinstance(dim, int):
                self.fixed.append((index, frozenset((dim,))))
            elif is_size_range(dim) or is_union_origin(origin):
                self.is_simple = False
            if is_computed(dim):  # May have a limit as well, as in AtMost[N]
                self.computed.append((index, dim))

    def accepts(self, shape: _Shape) -> bool:
        """Whether ``shape`` fits. If not, ``validate`` has to say."""
        if not self.is_simple:
            return False
        if len(shape) != self.least and not (
            self.is_variadic and len(shape) > self.least
        ):
            return False
        for index, sizes in self.fixed:
            if shape[index] not in sizes:
                return False
        for index, other in self.repeated:
            if shape[index] != shape[other]:
                return False
        return True

    def sizes_in(self, shape: _Shape) -> list[Found]:
        """
        The sizes to compare to those of other shapes, and those that are computed from
        them, in a ``shape`` that fits.
        """
        if self.is_matched:
            return [
                found
                for found in match_dims(self.dims, shape) or ()
                if is_variable(found[0])
                or is_computed(found[0])
                or isinstance(found[0], Broadcasting)
            ]
        found: list[Found] = []
        for i, dim in self.typevars:
            size: Any = cast(Any, shape)[i]
            if isinstance(i, slice):
                found.append((dim, tuple(size), None))  # From a torch.Size too
            else:
                found.append((dim, size, i % len(shape)))
        found.extend((dim, shape[i], i % len(shape)) for i, dim in self.computed)
        return found

    def validate(self, shape: _Shape) -> None:
        """Raise a ``ShapeError`` unless ``shape`` fits."""
        if not self.accepts(shape):
            _validate_shape(self.dims, shape)

    def validate_in_context(self, shape: _Shape) -> None:
        """Compare the sizes of TypeVars to those in effect, and check computed ones."""
        if (
            self.computed
            or self.is_matched
            or (self.typevars and (method_sizes.get() or class_sizes.get()))
        ):
            _validate_in_contexts(self.sizes_in(shape))


# What each dtype is the same as, whatever its byte order and the library that it is from.
# Only simple ones, of which there are few
_scalars: dict[Any, Any] = {}


def scalar_of(dtype: Any) -> Any:
    """
    What to bind a TypeVar to for ``dtype``, which is the class of its scalars. As for
    ``np.dtype[...]``, the byte order isn't part of it, nor is the length of a string.
    """
    if not isinstance(dtype, np.dtype):
        return dtype.type
    known = _scalars.get(dtype)
    if known is not None:
        return known
    if dtype.kind not in "biufc":
        return cast(Any, dtype).type
    # Those that are the same may have separate classes, such as np.longlong and np.int64
    scalar = _scalars[dtype] = np.dtype(dtype.str).type
    return scalar


# With a type statement, they don't say what module they are from
_TYPEVARS_OF_NDARRAY: tuple[Any, ...] = getattr(npt.NDArray, "__type_params__", ())


def dtype_variable(expected: Any) -> DTypeOf | None:
    """The TypeVar that a dtype has to be bound to, as in ``np.dtype[D]``, if any."""
    expected = unwrap_annotation(expected)
    if get_origin(expected) is np.dtype:
        expected = unwrap_annotation(get_args(expected)[0])
    if not isinstance(expected, TypeVar):
        return None
    # Those of npt.NDArray and others without type arguments stand for any
    package = (expected.__module__ or "").partition(".")[0]
    if package in ("numpy", "typingkit") or expected in _TYPEVARS_OF_NDARRAY:
        return None
    return DTypeOf(expected)


class DTypeSpec:
    """The dtype an array has to have. Remembers the last one that was accepted."""

    __slots__: tuple[str, ...] = (
        "expected",
        "accepted",
        "seen",
        "seen_before",
        "variable",
    )

    def __init__(self, expected: Any) -> None:
        self.expected: Any = expected
        self.accepted: np.dtype | None = None
        # The same, but as the array has it, which may be of another library
        self.seen: Any = None
        self.seen_before: Any = None
        self.variable: DTypeOf | None = dtype_variable(expected)

    def validate(self, dtype: np.dtype) -> None:
        """Raise a ``DTypeError`` unless ``dtype`` fits."""
        if dtype is not self.accepted:
            _validate_dtype(self.expected, dtype)
            self.accepted = dtype
            self.saw(dtype)

    def validate_in_context(self, dtype: Any) -> None:
        """Compare ``dtype`` to the one in effect, if there is a TypeVar for it."""
        if self.variable is None:
            return
        expected: Any = method_sizes.get().get(self.variable)
        if expected is not None and scalar_of(dtype) is not expected:
            raise DTypeError(
                f"[{self.variable}] expected {expected.__name__}, got {dtype}"
            )

    def saw(self, dtype: Any) -> None:
        """Remember ``dtype``, which was accepted, along with the one before."""
        if dtype is not self.seen:
            self.seen_before, self.seen = self.seen, dtype


def _shape_spec(info: AliasInfo) -> ShapeSpec:
    spec = info.prepared.get("shape")
    if spec is None:
        dims = shape_dims(info.args[0])
        spec = info.prepared["shape"] = ShapeSpec(_resolve_shape(dims))
    return spec


def _dtype_spec(info: AliasInfo) -> DTypeSpec:
    spec = info.prepared.get("dtype")
    if spec is None:
        spec = info.prepared["dtype"] = DTypeSpec(info.args[1])
    return spec


def _validate_in_contexts(found: list[Found]) -> None:
    """Compare sizes in a shape to those in effect (class-level and method-level)."""
    method_context = method_sizes.get()
    class_context = class_sizes.get()
    own = dict[Any, Size]()
    for dim, size, idx in found:
        if isinstance(dim, Broadcasting):
            variable = dim.variable
            known = method_context.get(variable, class_context.get(variable))
            if known is not None and not broadcasts_to(size, known):
                raise DimensionError(
                    f"[{variable}] {size} can't be broadcast to {known}"
                )
        if not is_variable(dim):
            continue
        own[dim] = size
        # Check method_context first before class_context
        expected = method_context.get(dim, class_context.get(dim))
        if expected is not None and size != expected:
            where = "" if idx is None else f" at dimension {idx}"
            raise DimensionError(
                f"{type(dim).__name__} {dim} mismatch{where}: "
                + f"expected {expected}, got {size}"
            )

    # Dimensions computed from those, such as Add[N, Literal[1]]
    for dim, size, idx in found:
        if not is_computed(dim):
            continue
        sizes = {**class_context, **method_context, **own}
        constraint = computed_constraint(dim, sizes)
        if constraint is not None and not is_length_allowed(
            cast(int, size), constraint
        ):
            raise DimensionError(
                f"Dimension {idx}: expected {describe_lengths(constraint)}, got {size}"
            )


## ── Typed NDArray ─────────────────────────────────────────────────────────────


class TypedNDArray(  # type: ignore[type-var]
    RuntimeGeneric[_ShapeT_co, _DTypeT_co],
    StaticNDArray[_ShapeT_co, _DTypeT_co],
    options=_DEFAULT_NDARRAY_OPTIONS,
):
    """
    Generic ``numpy.ndarray`` subclass with static shape typing and runtime
    shape/dtype validation.

    Specialise with a shape tuple and an optional dtype:

        Array3x4   = TypedNDArray[tuple[Literal[3], Literal[4]]]
        IntArray3  = TypedNDArray[tuple[Literal[3]], np.dtype[np.int32]]

    Calling the specialised alias constructs and validates the array:

        arr = Array3x4([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        # ShapeError raised if shape doesn't match

    Disabling validation for a subclass:

        class UncheckedArray(TypedNDArray[tuple[Any], np.dtype[np.float64]],
                             options=NDArrayOptions(validate_shape=False,
                                                    validate_dtype=False)):
            ...

    Temporarily disabling validation:

        with RuntimeOptions.scoped(validate=False):
            arr = IntArray3([1, 2, 3])
    """

    # ── RuntimeGeneric hooks ──────────────────────────────────────────────────

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        # For non-object dtypes, elements are numpy scalars — never RuntimeGeneric.
        # Iterating them would be expensive and always a no-op, so skip early.
        # For object dtype, elements may be arbitrary Python objects including
        # RuntimeGeneric instances, so we do propagate.
        if cast(Any, self).dtype != object:
            return

        # 0-d object arrays hold a single Python object, not iterable via __iter__.
        if self.ndim == 0:
            item_type = mapping.get(_DTypeT_co, Any)  # type: ignore[misc]
            yield self.item(), item_type
            return

        item_type = mapping.get(_DTypeT_co, Any)  # type: ignore[misc]
        for elem in cast(Any, self):
            yield elem, item_type

    @staticmethod
    def __runtime_generic_quick_call__(alias: Any, info: AliasInfo, value: Any) -> Any:
        """
        What calling ``alias`` with only ``value`` does, if nothing else is going on.
        None if that isn't known here.
        """
        array: Any = np.array(value).view(TypedNDArray)
        if array.dtype.hasobject:  # What is in it may have to be checked too
            return None
        spec, shape = _shape_spec(info), array.shape
        spec.validate(shape)
        spec.validate_in_context(shape)
        dtype = _dtype_spec(info)
        dtype.validate(array.dtype)
        dtype.validate_in_context(array.dtype)
        remember_checked(array, alias)
        return array

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        """
        Validate shape and dtype against the specialised alias.

        Called by the base ``__runtime_generic_post_init__`` after the
        ``_runtime_validated`` guard and options checks pass.  Respects
        per-class ``NDArrayOptions.validate_shape`` and
        ``NDArrayOptions.validate_dtype`` flags independently.
        """
        info = alias_info(alias)

        opts = self.__runtime_generic_options__()
        # Narrow to NDArrayOptions for domain-specific flags.
        if isinstance(opts, NDArrayOptions):
            check_shape = opts.validate_shape
            check_dtype = opts.validate_dtype
        else:
            check_shape = check_dtype = True

        if check_shape:
            spec, shape = _shape_spec(info), self.shape
            spec.validate(shape)
            spec.validate_in_context(shape)

        if check_dtype:
            dtype = _dtype_spec(info)
            dtype.validate(self.dtype)
            dtype.validate_in_context(self.dtype)

    @override
    @classmethod
    def __runtime_generic_view__(cls, value: Any) -> Self:
        if isinstance(value, cls):
            return value
        if isinstance(value, np.generic):
            value = np.asarray(value)  # The result of a.sum(), for tuple[()]
        if isinstance(value, np.ndarray):
            view: Self = value.view(cls)
            return view
        raise TypeError(f"expected an array, got {type(value).__name__!r}")

    @override
    @classmethod
    def __runtime_generic_plain_type__(cls) -> Any:
        return np.ndarray | np.generic  # The latter for a.sum(), as in the view

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, Size]]:
        info = alias_info(alias)
        dims = info.prepared.get("dims")
        if dims is None:
            dims = info.prepared["dims"] = shape_dims(info.args[0])
        # Otherwise validation raises RankError
        for dim, size, _ in match_dims(dims, self.shape) or ():
            yield dim, size

    # ── numpy construction bridge ─────────────────────────────────────────────

    # [NOTE]: Some overloads are typed as if TypedNDArray is typed as @final, although it is not to allow subclassing usage.
    # Without HKTs, this is really difficult to type in the general case.
    # It is recommended to override `__new__` when subclassing, to whatever typed precision one wants.
    @overload
    def __new__[ArrayT: np.ndarray](  # type: ignore[misc]  # pyright: ignore[reportOverlappingOverload]
        cls,
        object: ArrayT,
        dtype: None = None,
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: L[True],
        ndmin: int = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> ArrayT: ...
    @overload
    def __new__[ArrayT: np.ndarray](  # type: ignore[misc]
        cls,
        object: _SupportsArray[ArrayT],
        dtype: None = None,
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: L[True],
        ndmin: L[0] = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> ArrayT: ...
    @overload
    def __new__[ScalarT: np.generic](
        cls,
        object: npt_._ArrayLike[ScalarT],
        dtype: None = None,
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: bool = False,
        ndmin: int = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype[ScalarT]]": ...
    @overload
    # NOTE: This is prolly the best we can do without HKTs
    def __new__[ScalarT: np.generic](
        cls,
        object: Any,
        dtype: npt_._DTypeLike[ScalarT],
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: bool = False,
        ndmin: int = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype[ScalarT]]": ...
    @overload
    def __new__(
        cls,
        object: Any,
        dtype: npt.DTypeLike | None = None,
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: bool = False,
        ndmin: int = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype[Any]]": ...
    #
    # [FIXME]: Can we skip this method? It just uses
    #   `np.asarray(object, dtype=dtype).view(cls)`
    #   all of which are regular `numpy`.
    def __new__(  # type: ignore[misc]  # pyright: ignore[reportInconsistentOverload]
        cls,
        object: npt.ArrayLike,
        dtype: npt.DTypeLike | None = None,
        # NOTE: This is prolly the best we can do without HKTs
        *,
        copy: bool | np._CopyMode | None = True,
        order: np._OrderKACF = "K",
        subok: bool = False,
        ndmin: int = 0,
        like: npt_._SupportsArrayFunc | None = None,
    ) -> Self:
        """
        Construct a ``TypedNDArray`` by delegating to ``numpy.array``.

        Does not follow ``numpy.ndarray.__new__`` directly; instead mimics
        ``numpy.array(...)`` so the full array-creation pipeline (copy,
        order, subok, ndmin) is respected.

        The ``.view(cls)`` call here triggers ``__array_finalize__``, which
        is where the ``RuntimeGeneric`` validation bridge fires when a
        specialised alias is active.
        """
        arr = np.array(
            object, dtype, copy=copy, order=order, subok=subok, ndmin=ndmin, like=like
        )
        view: Self = arr.view(cls)
        return view

    @override
    def __array_finalize__(self, obj: npt.NDArray[Any] | None, /) -> None:
        """
        numpy post-construction hook — bridge to ``RuntimeGeneric`` validation.

        Called after every ``.view()``.  Consumes the pending alias from
        ``_runtime_alias_ctx`` on the first call (during construction) and
        fires ``__runtime_generic_post_init__``.  Subsequent calls from
        slicing/views see ``None`` and are no-ops.
        """
        if obj is None:
            # Called during ndarray.__new__ for brand-new allocations;
            # no source array exists yet, nothing to validate.
            return

        # Attempt to consume the pending alias set by _RuntimeGenericAlias.__call__.
        # Returns None (and skips validation) for slices, views, and any
        # construction that did not go through a specialised alias.
        alias = self.__runtime_generic_pending_alias__()
        if alias is not None:
            self.__runtime_generic_post_init__(alias)

    @override
    def __array_wrap__(  # type: ignore[override]
        self,
        array: np.ndarray,
        context: tuple[np.ufunc, tuple[Any, ...], int] | None = None,
        return_scalar: builtins.bool = False,
        /,
    ) -> Any:
        """
        numpy hook for the results of functions. By default, those of a subclass are
        never scalars, but ``a.sum()`` should be the same here as for any array.
        """
        if return_scalar:
            return array[()]
        return super().__array_wrap__(array, context, return_scalar)

    # ── numpy API ─────────────────────────────────────────────────────────────

    @override
    def __repr__(self) -> str:
        return repr(np.asarray(self))

    @overload  # == 0D --> Not iterable
    def __iter__(self: "TypedNDArray[tuple[()], _DTypeT_co]", /) -> NoReturn: ...
    @overload  # == 1-d & dtype[T \ object_]
    def __iter__(
        self: "TypedNDArray[tuple[int], np.dtype[_NonObjectScalarT]]", /
    ) -> Iterator[_NonObjectScalarT]: ...
    @overload  # == 1-d & StringDType
    def __iter__(
        self: "TypedNDArray[tuple[int], np.dtypes.StringDType]", /
    ) -> Iterator[str]: ...
    @overload  # >= 1D
    # Currently, TypeVarTuple doesn't support bounds/constraints,
    # which we'd want to bound/constrain to `_ShapeT_co` := `tuple[int, ...]`.
    # We can relax `_ShapeT_co` to `tuple[Any, ...]` which would make the following overload type fine,
    # but would relax bounds for each dimension, which is a trade off.
    # So we just allow the following ~unsafely typed overload, which is just complained here
    # and shouldn't affect when using `__iter__` in downstream code, hopefully.
    def __iter__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]
        /,
    ) -> Iterator["TypedNDArray[tuple[*_ShapeRest], _DTypeT_co]"]: ...  # type: ignore[type-var]
    @overload  # ?-d
    # Not required, but can keep as a fallback
    def __iter__(self, /) -> Iterator[Any]: ...  # type: ignore[overload-cannot-match]  # pyright: ignore[reportOverlappingOverload]
    #
    @override
    def __iter__(self, /) -> Iterator[Any]:  # type: ignore[misc]  # pyright: ignore[reportIncompatibleMethodOverride]
        return super().__iter__()

    @overload
    def astype[ScalarT: np.generic](
        self,
        dtype: npt_._DTypeLike[ScalarT],
        order: np._OrderKACF = ...,
        casting: np._CastingKind = ...,
        subok: builtins.bool = ...,
        copy: builtins.bool | np._CopyMode = ...,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype[ScalarT]]": ...
    @overload
    def astype(
        self,
        dtype: npt_.DTypeLike | None,
        order: np._OrderKACF = ...,
        casting: np._CastingKind = ...,
        subok: builtins.bool = ...,
        copy: builtins.bool | np._CopyMode = ...,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype]": ...
    #
    @override
    def astype(
        self,
        dtype: npt_.DTypeLike | None,
        order: np._OrderKACF = "K",
        casting: np._CastingKind = "unsafe",
        subok: builtins.bool = True,
        copy: builtins.bool | np._CopyMode = True,
    ) -> "TypedNDArray[_ShapeT_co, np.dtype]":
        array: Any = super().astype(
            dtype=dtype, order=order, casting=casting, subok=subok, copy=copy
        )
        return array  # type: ignore[no-any-return]

    @override
    def flatten(
        self, /, order: np._OrderKACF = "C"
    ) -> "TypedNDArray[tuple[int], _DTypeT_co]":
        array: Any = super().flatten(order=order)
        return array  # type: ignore[no-any-return]

    @overload  # type: ignore[override]
    def __getitem__(
        self: "TypedNDArray[tuple[int], np.dtype[_ScalarT_co]]", key: int
    ) -> _ScalarT_co: ...
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]
        key: int,
    ) -> "TypedNDArray[tuple[*_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]
        key: slice,
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], np.dtype[_ScalarT_co]]",  # type: ignore[type-var]
        key: tuple[int, *_ShapeRest],
    ) -> _ScalarT_co: ...
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]
        key: tuple[int, slice],
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, int, int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]
        key: tuple[int, int],
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]
    @overload
    def __getitem__(self, key: Any) -> Any: ...
    #
    @override
    def __getitem__(self, key: Any) -> Any:  # type: ignore[misc]  # pyright: ignore[reportIncompatibleMethodOverride]
        return super().__getitem__(key)  # pyright: ignore[reportUnknownVariableType]


if not TYPE_CHECKING:
    # beartype can't read np.ndarray with TypeVars for its shape and dtype, and raises
    # on any function that names TypedNDArray. Plain np.ndarray says enough to it.
    # typingkit needs those to find the shape and dtype, so it reads them from here.
    TypedNDArray.__runtime_generic_bases__ = TypedNDArray.__orig_bases__
    TypedNDArray.__orig_bases__ = (TypedNDArray.__orig_bases__[0], np.ndarray)

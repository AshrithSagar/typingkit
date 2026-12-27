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
``TypedNDArray[...]()`` call::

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
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    describe_lengths,
    is_length_allowed,
    length_constraint,
)
from typingkit.core.generics import (
    AliasInfo,
    RuntimeGeneric,
    alias_info,
    get_runtime_args,
    typevar_bound,
    unwrap_annotation,
)
from typingkit.core.sizes import is_size_range
from typingkit.numpy._typed._sizes import class_sizes, method_sizes
from typingkit.numpy._typed.dimexpr import (
    _resolve_dim,
    computed_constraint,
    is_computed,
)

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

    Inherits ``validate`` (master switch) and ``propagate`` from
    ``RuntimeOptions``, and adds::

        validate_shape : bool
            Check ``self.shape`` against the ``_ShapeT_co`` type argument.
            Default: ``True``.

        validate_dtype : bool
            Check ``self.dtype`` against the ``_DTypeT_co`` type argument.
            Default: ``True``.

    Examples::

        # Disable shape checking for a subclass
        class LooseArray(TypedNDArray[tuple[Any], np.dtype[np.float64]],
                         options=NDArrayOptions(validate_shape=False)):
            ...

        # Disable all validation for a hot-path scope
        with RuntimeOptions.scoped(validate=False):
            arr = TypedNDArray[tuple[Literal[3]]]([1, 2, 3])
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


def shape_dims(shape: Any) -> _AnyShape:
    """The dimensions in a shape. Those of ``Any``, or another unknown one, can vary."""
    shape = unwrap_annotation(shape)
    return get_args(shape) if get_origin(shape) is tuple else (Any, Ellipsis)


def _resolve_shape(args: _AnyShape) -> _AnyShape:
    return tuple(_resolve_dim(arg) for arg in args)


def _validate_shape(expected: _AnyShape, actual: _Shape) -> None:
    """Validate shapes at runtime."""

    # tuple[T, ...]  (variadic shape)
    is_variadic = len(expected) == 2 and expected[1] is Ellipsis

    ## Rank enforcement
    # In the variadic case, rank is not enforced.
    if not is_variadic:
        if len(expected) != len(actual):
            raise RankError(f"Expected {len(expected)} dimensions, got {len(actual)}")

    ## Shape enforcement

    if is_variadic:
        dim_specs = tuple([expected[0]] * len(actual))
    else:
        dim_specs = expected

    bindings = dict[TypeVar, tuple[int, int]]()
    # store: TypeVar -> (first_index, first_value)

    for idx, (exp, act) in enumerate(zip(dim_specs, actual)):
        origin = get_origin(exp)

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

        # Relaxed dimension
        elif exp is int or exp is Any:
            continue


class ShapeSpec:
    """
    The dimensions an array has to have, prepared to accept a shape quickly. What isn't
    accepted that way goes through ``_validate_shape``, which has the final say.
    """

    __slots__: tuple[str, ...] = (
        "dims",
        "fixed",
        "repeated",
        "is_simple",
        "typevars",
        "computed",
    )

    def __init__(self, dims: _AnyShape) -> None:
        self.dims: _AnyShape = dims
        # Indices with the sizes they allow, and pairs of indices with equal sizes
        self.fixed: list[tuple[int, frozenset[Any]]] = []
        self.repeated: list[tuple[int, int]] = []
        self.is_simple: bool = Ellipsis not in dims
        first = dict[Any, int]()
        for index, dim in enumerate(dims):
            origin = get_origin(dim)
            if isinstance(dim, TypeVar):
                if length_constraint(typevar_bound(dim)) is not None:
                    self.is_simple = False
                if dim in first:
                    self.repeated.append((first[dim], index))
                else:
                    first[dim] = index
            elif origin is Literal:
                self.fixed.append((index, frozenset(get_args(dim))))
            elif isinstance(dim, int):
                self.fixed.append((index, frozenset((dim,))))
            elif is_size_range(dim) or is_union_origin(origin):
                self.is_simple = False
        # With their indices, for a TypeVar only the first one
        self.typevars: list[tuple[int, TypeVar]] = [
            (i, dim) for dim, i in first.items()
        ]
        self.computed: list[tuple[int, Any]] = [
            (index, dim) for index, dim in enumerate(dims) if is_computed(dim)
        ]

    def _accepts(self, shape: _Shape) -> bool:
        if not self.is_simple or len(shape) != len(self.dims):
            return False
        for index, sizes in self.fixed:
            if shape[index] not in sizes:
                return False
        for index, other in self.repeated:
            if shape[index] != shape[other]:
                return False
        return True

    def validate(self, shape: _Shape) -> None:
        """Raise a ``ShapeError`` unless ``shape`` fits."""
        if not self._accepts(shape):
            _validate_shape(self.dims, shape)

    def validate_in_context(self, shape: _Shape) -> None:
        """Compare the sizes of TypeVars to those in effect, and check computed ones."""
        if self.computed or (
            self.typevars and (method_sizes.get() or class_sizes.get())
        ):
            _validate_shape_against_contexts(self.dims, shape)


class DTypeSpec:
    """The dtype an array has to have. Remembers the last one that was accepted."""

    __slots__: tuple[str, ...] = ("expected", "accepted")

    def __init__(self, expected: Any) -> None:
        self.expected: Any = expected
        self.accepted: np.dtype | None = None

    def validate(self, dtype: np.dtype) -> None:
        """Raise a ``DTypeError`` unless ``dtype`` fits."""
        if dtype is not self.accepted:
            _validate_dtype(self.expected, dtype)
            self.accepted = dtype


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


def _validate_shape_against_contexts(shape_spec: _AnyShape, actual: _Shape) -> None:
    """Validate shape against active TypeVar contexts (class-level and method-level)."""
    method_context = method_sizes.get()
    class_context = class_sizes.get()
    typevar_bindings = dict[TypeVar, int]()
    for idx, dim in enumerate(shape_spec):
        if not isinstance(dim, TypeVar):
            continue
        if idx >= len(actual):
            continue
        actual_dim = actual[idx]
        # Check method_context first before class_context
        expected_dim = method_context.get(dim, class_context.get(dim))
        if expected_dim is not None and actual_dim != expected_dim:
            raise DimensionError(
                f"TypeVar {dim} mismatch at dimension {idx}: "
                + f"expected {expected_dim}, got {actual_dim}"
            )
        # Consistency check
        if dim in typevar_bindings:
            if actual_dim != typevar_bindings[dim]:
                raise DimensionError(
                    f"TypeVar {dim} inconsistent: dimension {idx} is {actual_dim}, "
                    + f"but previous occurrence required {typevar_bindings[dim]}"
                )
        else:
            typevar_bindings[dim] = actual_dim

    # Dimensions computed from those, such as Add[N, Literal[1]]
    for idx, (dim, actual_dim) in enumerate(zip(shape_spec, actual)):
        if not is_computed(dim):
            continue
        constraint = computed_constraint(
            dim, {**class_context, **method_context, **typevar_bindings}
        )
        if constraint is not None and not is_length_allowed(actual_dim, constraint):
            raise DimensionError(
                f"Dimension {idx}: expected {describe_lengths(constraint)}, got {actual_dim}"
            )


## ── Typed NDArray ─────────────────────────────────────────────────────────────


class TypedNDArray(
    RuntimeGeneric[_ShapeT_co, _DTypeT_co],
    StaticNDArray[_ShapeT_co, _DTypeT_co],
    options=_DEFAULT_NDARRAY_OPTIONS,
):
    """
    Generic ``numpy.ndarray`` subclass with static shape typing and runtime
    shape/dtype validation.

    Specialise with a shape tuple and an optional dtype::

        Array3x4   = TypedNDArray[tuple[Literal[3], Literal[4]]]
        IntArray3  = TypedNDArray[tuple[Literal[3]], np.dtype[np.int32]]

    Calling the specialised alias constructs and validates the array::

        arr = Array3x4([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
        # ShapeError raised if shape doesn't match

    Disabling validation for a subclass::

        class UncheckedArray(TypedNDArray[tuple[Any], np.dtype[np.float64]],
                             options=NDArrayOptions(validate_shape=False,
                                                    validate_dtype=False)):
            ...

    Temporarily disabling validation::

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
        if self.dtype != object:
            return

        # 0-d object arrays hold a single Python object, not iterable via __iter__.
        if self.ndim == 0:
            item_type = mapping.get(_DTypeT_co, Any)  # type: ignore[misc]
            yield self.item(), item_type
            return

        item_type = mapping.get(_DTypeT_co, Any)  # type: ignore[misc]
        for elem in self:
            yield elem, item_type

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
            _dtype_spec(info).validate(self.dtype)

    @override
    @classmethod
    def __runtime_generic_view__(cls, value: Any) -> Self:
        if isinstance(value, cls):
            return value
        if isinstance(value, np.generic):
            value = np.asarray(value)  # The result of a.sum(), for tuple[()]
        if isinstance(value, np.ndarray):
            return cast(Self, value.view(cls))  # pyright: ignore[reportUnnecessaryCast]
        raise TypeError(f"expected an array, got {type(value).__name__!r}")

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, int]]:
        shape = shape_dims(get_runtime_args(alias)[0])
        dims = tuple(unwrap_annotation(dim) for dim in shape)
        if len(dims) == 2 and dims[1] is Ellipsis:  # tuple[N, ...]
            dims = dims[:1] * self.ndim
        if len(dims) == self.ndim:  # Otherwise validation raises RankError
            yield from zip(dims, self.shape)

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
        obj = arr.view(cls)
        obj = cast(Self, obj)  # pyright: ignore[reportUnnecessaryCast]  # pyrefly: ignore [redundant-cast]
        return obj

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
        return str(np.asarray(self).__repr__())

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
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        /,
    ) -> Iterator["TypedNDArray[tuple[*_ShapeRest], _DTypeT_co]"]: ...  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
    @overload  # ?-d
    # Not required, but can keep as a fallback
    def __iter__(self, /) -> Iterator[Any]: ...  # pyright: ignore[reportOverlappingOverload]
    #
    @override
    def __iter__(self, /) -> Iterator[Any]:  # pyright: ignore[reportIncompatibleMethodOverride]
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
        return super().astype(  # type: ignore[return-value]  # pyright: ignore[reportReturnType]
            dtype=dtype, order=order, casting=casting, subok=subok, copy=copy
        )

    @override
    def flatten(
        self, /, order: np._OrderKACF = "C"
    ) -> "TypedNDArray[tuple[int], _DTypeT_co]":
        return super().flatten(order=order)  # type: ignore[return-value]  # pyright: ignore[reportReturnType]

    @overload  # type: ignore
    def __getitem__(
        self: "TypedNDArray[tuple[int], np.dtype[_ScalarT_co]]", key: int
    ) -> _ScalarT_co: ...
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        key: int,
    ) -> "TypedNDArray[tuple[*_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        key: slice,
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, *_ShapeRest], np.dtype[_ScalarT_co]]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        key: tuple[int, *_ShapeRest],
    ) -> _ScalarT_co: ...
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        key: tuple[int, slice],
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
    @overload
    def __getitem__(
        self: "TypedNDArray[tuple[int, int, int, *_ShapeRest], _DTypeT_co]",  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
        key: tuple[int, int],
    ) -> "TypedNDArray[tuple[int, *_ShapeRest], _DTypeT_co]": ...  # type: ignore[type-var]  # pyright: ignore[reportInvalidTypeArguments]
    @overload
    def __getitem__(self, key: Any) -> Any: ...
    #
    @override
    def __getitem__(self, key: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
        return super().__getitem__(key)  # pyright: ignore[reportUnknownVariableType]

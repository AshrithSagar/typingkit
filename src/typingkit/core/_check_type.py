"""
Checks inside functions
=======
``check_type`` and ``fits_type``, which check one value where they are called. In a function
with ``enforce_types``, sizes are compared to those of its call, and added to them.
"""
# src/typingkit/core/_check_type.py

# pyright: reportPrivateUsage = false

import sys
from collections.abc import Hashable
from functools import lru_cache
from types import CodeType, FunctionType
from typing import Any, TypeGuard, cast, override

from typing_extensions import TypeForm, TypeVar

import typingkit.core._quick as _quick
from typingkit.checkers._backends import Backend, Known
from typingkit.checkers._rules import Checker
from typingkit.checkers._settings import UNSET, backend_for
from typingkit.core._binding import (
    AnnotationError,
    Annotations,
    Call,
    Checked,
    find_sizes,
    outside_constructors,
)
from typingkit.core._options import RuntimeOptions, turned_on
from typingkit.core._plain import Scope
from typingkit.core._running import Running, running_with

__all__ = ["check_type", "fits_type"]

T = TypeVar("T")

_WHERE = "checked value"
_NOWHERE = "", ""
_MOST_TYPES = 256  # In case a new one is made each time


class _Expected:
    """A type to check values against."""

    __slots__: tuple[str, ...] = ("checked", "known", "unsized", "checks", "quick")

    def __init__(self, tp: Any, names: dict[str, Any], sizes: frozenset[Any]) -> None:
        annotations = Annotations(Scope(names, {}))
        with outside_constructors():
            self.checked: Checked = annotations.checked(tp, True)
            found = find_sizes((self.checked,), annotations.scope)
        # Also without an array here, as others are checked in the same function
        found = dict.fromkeys((*found, *sizes), True)
        annotations.sizes.update(found)
        plain = self.checked.plain
        # None if the checker has nothing to do
        self.known: Known | None = (
            None if plain is Any or plain is object else Known(plain)
        )
        # The TypeVars of numbers that may be a size, but only the function can say so
        self.unsized: frozenset[Any] = frozenset(self.checked.reads.numbers - {*found})
        # Written once this is used more than a few times
        self.checks: int = 0
        self.quick: Any = None

    def count(self, check: Checker) -> None:
        """Say that a value was checked, and found to be right."""
        if self.checks <= _quick.CALLS_BEFORE:
            self.checks += 1
            if self.checks == _quick.CALLS_BEFORE:
                fits = getattr(check, "fits_by_type", None)
                if fits is not None or self.known is None:
                    self.quick = _quick.quick_check(self.checked, self.known, fits)


class BodyTypes:
    """The types that are checked in one function or module, and the checker for them."""

    __slots__: tuple[str, ...] = ("names", "check", "refusals", "_types", "_by_id")

    def __init__(self, names: dict[str, Any], backend: Backend | None) -> None:
        self.names: dict[str, Any] = names
        if backend is None:
            # No checker is for annotations. This was asked to check something
            backend = _builtin_backend()
        self.check: Checker = backend.check
        self.refusals: tuple[type[Exception], ...] = backend.refusals
        self._types: dict[Hashable, _Expected] = {}
        # The same by ``id``, as hashing a type takes long. Only if no size matters
        self._by_id: dict[int, tuple[Any, _Expected]] = {}

    def get(self, tp: Any, sizes: dict[Any, Any]) -> _Expected:
        """``sizes`` are those that are known in the function."""
        same = self._by_id.get(id(tp))
        if same is not None:
            return same[1]
        expected = self._get(tp, frozenset())
        if expected.unsized:
            known = {v for v in expected.unsized if sizes.get(v) is not None}
            if known:
                return self._get(tp, frozenset(known))
        else:
            if len(self._by_id) >= _MOST_TYPES:
                self._by_id.clear()
            self._by_id[id(tp)] = tp, expected  # Kept, so that no other gets its id
        return expected

    def _get(self, tp: Any, sizes: frozenset[Any]) -> _Expected:
        try:
            expected = self._types.get((tp, sizes))
        except TypeError:  # Not hashable
            return _Expected(tp, self.names, sizes)
        if expected is None:
            if len(self._types) >= _MOST_TYPES:
                self._types.clear()
            expected = self._types[tp, sizes] = _Expected(tp, self.names, sizes)
        return expected


@lru_cache(maxsize=1)
def _builtin_backend() -> Backend:
    backend = backend_for(_builtin_backend, "builtin", None)
    assert backend is not None
    return backend


class _Module:
    """The variables of a module, compared by which ones they are, and one file of it."""

    __slots__: tuple[str, ...] = ("names", "file")

    def __init__(self, names: dict[str, Any], file: str) -> None:
        self.names: dict[str, Any] = names
        self.file: str = file

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Module) and other.names is self.names

    @override
    def __hash__(self) -> int:
        return id(self.names)


@lru_cache(maxsize=128)
def _types_of_module(module: _Module) -> BodyTypes:
    """For what isn't in a checked function: the settings of a function in that module."""
    code = _nothing.__code__.replace(co_filename=module.file)
    function = FunctionType(code, module.names)
    return BodyTypes(module.names, backend_for(function, UNSET, None))


def _nothing() -> None: ...


class _AcceptAll:
    """A checker for what no checker is for, so that only sizes are checked."""

    def __call__(self, value: Any, expected: Any, /) -> None: ...

    def fits_by_type(self, value_type: type, expected: Any, /) -> bool:
        return True


def types_of_annotations(found: Running) -> BodyTypes:
    """For what the annotations of the function say, rather than ``check_type``."""
    types = found.function.body_types or _types_of(found)
    if found.function.check is not None:
        return types
    return BodyTypes(types.names, Backend(_AcceptAll(), ()))


def _types_of(found: Running) -> BodyTypes:
    function = found.function
    if function.body_types is None:
        backend = None
        if function.check is not None:
            backend = Backend(function.check, function.refusals)
        names = {**getattr(function.func, "__globals__", {}), **function.names}
        function.body_types = BodyTypes(names, backend)
    types: BodyTypes = function.body_types
    return types


def _refusal(
    value: Any, tp: Any, code: CodeType, names: dict[str, Any]
) -> Exception | None:
    """
    Check ``value``, and add its sizes to those of the function that ``code`` is in. If it
    doesn't fit, give the error, and add nothing.
    """
    found = running_with(code)
    if found is not None:
        return refusal_in(found, value, tp)
    types = _types_of_module(_Module(names, code.co_filename))
    expected = types.get(tp, {})
    if expected.quick is not None:
        if expected.quick(value, {}, None, _NOWHERE) is not None:
            return None
    name = "check_type" if code.co_name.startswith("<") else code.co_name
    return _refusal_of(Call(name, None, _NOWHERE), value, expected, types, _WHERE)


def refusal_in(
    found: Running,
    value: Any,
    tp: Any,
    where: str = _WHERE,
    types: BodyTypes | None = None,
) -> Exception | None:
    """
    Check ``value`` as part of the call ``found``, and add its sizes to that. If it
    doesn't fit, give the error, and add nothing. ``where`` is what to call it in that,
    and ``types`` are others than those of ``check_type``.
    """
    function = found.function
    if types is None:
        known: BodyTypes | None = function.body_types
        types = _types_of(found) if known is None else known
    expected = types.get(tp, found.sizes)
    if expected.quick is not None:
        has_new = expected.quick(value, found.sizes, found.owner, function.defined_in)
        if has_new is not None:
            found.has_new = found.has_new or has_new
            return None
    call = Call(function.name, found.owner, function.defined_in)
    call.start_with(found.sizes)
    if expected.unsized:  # The instance may have it
        expected = types.get(tp, {**call.class_context, **call.method_context})
    error = _refusal_of(call, value, expected, types, where)
    if error is None:
        for typevar, size in call.method_context.items():
            if found.sizes.get(typevar) is None:
                found.sizes[typevar] = size
                found.has_new = True
        found.numbers.update(call.numbers)
    return error


def _refusal_of(
    call: Call, value: Any, expected: _Expected, types: BodyTypes, where: str
) -> Exception | None:
    call.checker = Backend(types.check, types.refusals)
    is_right_size = False

    def check() -> None:
        nonlocal is_right_size
        if expected.checked.is_checkable:
            call.check(value, expected.checked, where)
            call.check_computed()
        is_right_size = True
        known = expected.known
        if known is None or value in known:
            return
        plain = expected.checked.plain
        try:
            types.check(value, plain)
        except types.refusals as error:
            reason = str(error) or repr(error)
            raise AnnotationError(
                f"In {call.func_name}(...), {where}: {reason}"
            ) from error
        known.add(types.check, value, plain)

    if expected.checked.is_checkable and not expected.checked.is_read:
        expected.checked.read()  # An error of the type itself isn't about the value
    try:
        call.run(check)
    except RecursionError:
        raise
    except Exception as error:
        if is_right_size and not isinstance(error, AnnotationError):
            raise  # Of the checker itself
        return error
    expected.count(types.check)
    return None


def check_type(value: object, tp: TypeForm[T], /) -> T:  # type: ignore[valid-type]
    """
    Check that ``value`` is of the type ``tp``, and return it:

        @enforce_types
        def scale(x: TypedNDArray[tuple[M, N]]) -> TypedNDArray[tuple[M, K]]:
            weights = check_type(load(), TypedNDArray[tuple[N, K]])  # N is that of x
            return TypedNDArray(x @ weights)  # K has to be that of weights

    - In a function with ``enforce_types``, sizes have to be the same as in its arguments,
      and new ones are kept for the rest of the call. In a method, that includes the sizes
      of the instance
    - Elsewhere, sizes only have to be the same within ``value``
    - Raises what a call with a wrong argument does
    - Uses the checker of the function, or the builtin one if that is None
    - Checks nothing while ``RuntimeOptions`` has ``validate=False``
    """
    if not RuntimeOptions.is_turned_off():
        caller = sys._getframe(1)
        error = _refusal(value, tp, caller.f_code, caller.f_globals)
        if error is not None:
            try:
                raise error
            finally:
                # Its traceback leads back here, which would keep the value alive
                del error, caller
    return cast(T, value)


def fits_type(value: object, tp: TypeForm[T], /) -> TypeGuard[T]:  # type: ignore[valid-type]
    """
    Whether ``value`` is of the type ``tp``, where ``isinstance`` can't be used:

        if fits_type(x, TypedNDArray[tuple[N, N]]):
            ...  # N is known from here on, if it wasn't before

    Sizes are compared and kept as by ``check_type``, but not if this is ``False``. This
    looks at the value even if checks are turned off, as code may depend on it.
    """
    caller = sys._getframe(1)
    if RuntimeOptions.is_turned_off():
        with turned_on():
            return _refusal(value, tp, caller.f_code, caller.f_globals) is None
    return _refusal(value, tp, caller.f_code, caller.f_globals) is None

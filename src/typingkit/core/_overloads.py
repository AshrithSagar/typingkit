"""
Overloads
=======
Which ``@overload`` of a function a call is for, to compare the result to what that says.
"""
# src/typingkit/core/_overloads.py

# pyright: reportPrivateUsage = false

import inspect
from collections import deque
from collections.abc import Iterable, Mapping
from types import EllipsisType
from typing import (
    Annotated,
    Any,
    Literal,
    NamedTuple,
    Protocol,
    cast,
    get_args,
    get_origin,
    get_overloads,
)

from typing_extensions import is_typeddict

from typingkit._compat import is_union_origin, signature_of
from typingkit.checkers._settings import defined_function
from typingkit.core._binding import AnnotationError, Call, Checked
from typingkit.core._matching import (
    _COLLECTION_TYPES,
    _MAPPING_TYPES,
    DEFAULT_MATCHER,
    has_own_instances,
)
from typingkit.core._values import resolve

__all__ = ["Overloads", "find_overloads"]


def find_overloads(func: Any) -> list[Any]:
    """The overloads that were written above ``func``. Empty if some may be missing."""
    defined = defined_function(func)
    code = getattr(defined, "__code__", None)
    if code is None or not hasattr(defined, "__qualname__"):
        return []
    found: list[Any] = []
    for each in get_overloads(defined):
        overload: Any = each  # With the decorator that is below, if there is one
        if isinstance(overload, (classmethod, staticmethod)):
            overload = cast(Any, overload).__func__
        if hasattr(overload, "__wrapped__"):
            # Python goes by the line, which is the same for all with this decorator, so
            # it may have forgotten others
            return []
        own: Any = getattr(overload, "__code__", None)
        if (
            own is not None
            # Else it is of another function that had this name, such as in a notebook
            and own.co_filename == code.co_filename
            and own.co_firstlineno < code.co_firstlineno
        ):
            found.append(overload)
    return found


class Function(Protocol):
    """What is needed of the ``Function`` in ``_enforce``, which needs this module."""

    func: Any
    name: str
    defined_in: tuple[str, str]
    is_method: bool
    positional: tuple[str, ...]
    expected: dict[str, Any]
    result: Checked | None
    backend: Any
    check: Any
    by_position: tuple[Any, ...]

    def check_arguments(
        self, call: Call, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None: ...

    def check_result(self, call: Call, result: Any, checked: Checked) -> None: ...


class Fitting(NamedTuple):
    """An overload that a call may be for, and the sizes that this binds."""

    overload: "_Overload"
    call: Call

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.overload.function.func)


class _Overload:
    def __init__(self, function: Function) -> None:
        self.function: Function = function
        self.signature: inspect.Signature = signature_of(function.func)
        parameters = self.signature.parameters.values()
        required = [p for p in parameters if p.default is p.empty]
        # How many arguments it takes if all are given by position. None if it can't
        self.counts: range | None = None
        if all(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in required
        ):
            self.counts = range(len(required), len(function.positional) + 1)

    def takes(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        """Whether it has those parameters, whatever their types."""
        if not kwargs and self.counts is not None and len(args) in self.counts:
            return True
        try:
            self.signature.bind(*args, **kwargs)
        except TypeError:
            return False
        return True

    def is_refused(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
        """
        Whether some argument is of a wrong type, if that is known quickly. Else checking
        it raises an error, which takes much longer to make.
        """
        function = self.function
        fits = getattr(function.check, "fits", None)  # Only of the builtin checker
        if fits is None:
            return False
        for value, expected in zip(args, function.by_position):
            if expected is not None and value not in expected[2]:
                if not fits(value, expected[0]):
                    return True
        return any(
            name in function.expected and not fits(value, function.expected[name][0])
            for name, value in kwargs.items()
        )

    def is_certain(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
        """Whether arguments that fit say for sure that this is the one that is meant."""
        given = {**dict(zip(self.function.positional, args)), **kwargs}
        expected = self.function.expected
        return all(
            is_certain(value, expected[name][0])
            for name, value in given.items()
            if name in expected
        )


class Overloads:
    """The overloads of a function."""

    def __init__(self, function: Function, overloads: Iterable[Function]) -> None:
        # The implementation, whose signature type checkers don't show
        self.function: Function = function
        self.overloads: list[_Overload] = [_Overload(found) for found in overloads]

    def choose(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[Fitting]:
        """
        Those that a call may be for. As for type checkers, the first one that fits counts.
        Others are there only if that one can't be told, such as for an empty list.

        Raises if the arguments fit none. If none has such parameters at all, a decorator
        may have changed them, so that isn't an error.
        """
        found: list[Fitting] = []
        refusing: list[_Overload] = []
        for overload in self.overloads:
            if not overload.takes(args, kwargs):
                continue
            if overload.is_refused(args, kwargs):
                refusing.append(overload)
                continue
            call = self._new_call(args)
            before = call.instance_sizes.copy()
            try:
                call.run(overload.function.check_arguments, call, args, kwargs)
            except RecursionError:
                raise
            except Exception:  # Any that says what is wrong
                refusing.append(overload)
                continue
            if found:  # An instance keeps the sizes of the first one
                call.instance_sizes.clear()
                call.instance_sizes.update(before)
            found.append(Fitting(overload, call))
            if overload.is_certain(args, kwargs):
                break
        if not found and refusing:
            self._refuse(args, kwargs, refusing)
        return found

    def _new_call(self, args: tuple[Any, ...]) -> Call:
        function = self.function
        owner = args[0] if function.is_method and args else None
        call = Call(function.name, owner, function.defined_in)
        call.checker = function.backend
        return call

    def _refuse(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        refusing: list[_Overload],
    ) -> None:
        # If the implementation doesn't take them either, its error says more
        call = self._new_call(args)
        call.run(self.function.check_arguments, call, args, kwargs)
        count = len(self.overloads)
        refusal = AnnotationError(
            f"In {self.function.name}(...), the arguments fit none of the"
            + f" {count} overloads"
        )
        for overload in refusing:
            call = self._new_call(args)
            try:
                call.run(overload.function.check_arguments, call, args, kwargs)
            except Exception as error:
                reason = str(error).removeprefix(f"In {self.function.name}(...), ")
                refusal.add_note(f"{overload.signature}: {reason}")
        try:
            raise refusal
        finally:
            del refusal  # Its traceback leads back here, which would keep args alive

    def check_result(self, found: list[Fitting], result: Any) -> None:
        """Raise unless ``result`` is what one of those overloads says."""
        refusal: Exception | None = None
        for overload, call in found:
            function = overload.function
            if function.result is None:
                return
            try:
                call.run(function.check_result, call, result, function.result)
                return
            except RecursionError:
                raise
            except Exception as error:
                if refusal is None:
                    refusal = error
                refusal.add_note(f"This call is for the overload {overload.signature}")
        if refusal is not None:
            try:
                raise refusal
            finally:
                del refusal


_CONTAINERS = (list, tuple, set, frozenset, deque, dict)


def is_certain(value: Any, tp: Any) -> bool:
    """
    Whether ``value``, which fits ``tp``, wouldn't if it was meant for something else. That
    isn't so for an empty list, or for a ``lambda``, which says nothing about its types.
    """
    try:
        tp = resolve(tp)
    except NameError:
        return False
    origin = get_origin(tp)
    if origin is Annotated:
        return is_certain(value, tp.__origin__)
    if origin is None:
        return tp is Any or tp is object or has_own_instances(tp) or is_typeddict(tp)
    if origin is Literal or origin is type:
        return True
    if is_union_origin(origin):
        return any(
            is_certain(value, arg)
            for arg in get_args(tp)
            if DEFAULT_MATCHER.fits(value, arg)
        )
    if not isinstance(value, _CONTAINERS):
        return False
    args = [arg for arg in get_args(tp) if not isinstance(arg, EllipsisType)]
    items: Any = cast(Any, value)
    if origin is tuple:
        types = args * len(items) if len(args) != len(items) else args
        return all(map(is_certain, items, types))
    if origin in _MAPPING_TYPES:
        items = [*items.items()] if isinstance(value, dict) else []
        return any(all(map(is_certain, pair, args)) for pair in items)
    return origin in _COLLECTION_TYPES and any(is_certain(i, args[0]) for i in items)

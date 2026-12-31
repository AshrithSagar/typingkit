"""
Callables
=======
Whether a function fits ``Callable[[int], str]``, going by what it says about itself. It is
never called to find out.
"""
# src/typingkit/core/_callables.py

# pyright: reportPrivateUsage = false

import inspect
import sys
from collections.abc import Callable, Coroutine, Mapping
from functools import _lru_cache_wrapper, partial
from types import BuiltinFunctionType, FunctionType, MethodType, NoneType
from typing import Any, NamedTuple, cast, get_args
from weakref import WeakKeyDictionary

from typingkit._compat import signature_of
from typingkit.core.generics import (
    _type_name,
    is_unpacked,
    read_annotations,
    satisfies_bound,
)

__all__ = ["what_is_wrong"]


def what_is_wrong(func: Any, expected: Any) -> str | None:
    """
    Why ``func`` can't be called as ``expected`` says, a ``Callable[...]`` with type
    arguments, for an error message. None if it can, or if that can't be told.
    """
    args = get_args(expected)
    if len(args) != 2:
        return None
    parameters: Any = args[0]
    func, is_bound = _function_in(func)
    if isinstance(parameters, list):
        count = _count(parameters)
        accepts = None if count is None else _accepted_by(func, is_bound)
        if count is not None and accepts is not None:
            wrong = accepts.refuses(count)
            if wrong is not None:
                return wrong
    if not isinstance(func, FunctionType) or _is_unannotated(func):
        return None
    return _wrong_types(func, is_bound, expected)


def _count(parameters: Any) -> int | None:
    """How many there are. None if one stands for any number of them."""
    return None if any(map(is_unpacked, parameters)) else len(parameters)


def _function_in(func: Any) -> tuple[Any, bool]:
    """The function that a call of ``func`` runs, and whether that is given ``self`` too."""
    is_bound = False
    while True:
        if isinstance(func, MethodType):
            func, is_bound = func.__func__, True
        elif isinstance(func, _lru_cache_wrapper) or (
            # Those of typingkit take any arguments, but give all of them to the function
            isinstance(func, FunctionType)
            and func.__globals__.get("__name__") == "typingkit.core._enforce"
            and hasattr(func, "__wrapped__")
        ):
            func = cast(Any, func).__wrapped__
        else:
            called = getattr(cast(Any, type(func)), "__call__", None)
            if is_bound or not isinstance(called, FunctionType):
                return func, is_bound  # This includes functions, and classes
            func, is_bound = called, True


# ── The number of arguments ───────────────────────────────────────────────────


class _Accepted(NamedTuple):
    """How many arguments a function takes by position."""

    least: int
    most: int | None
    keyword: str | None = None
    """One that has to be given by name."""

    def refuses(self, count: int) -> str | None:
        """What is wrong with calling it with ``count`` arguments."""
        if self.keyword is not None:
            return f"needs the keyword argument `{self.keyword}`"
        if count < self.least:
            return f"needs {_arguments(self.least)}, not {count}"
        if self.most is not None and count > self.most:
            return f"takes only {_arguments(self.most)}, not {count}"
        return None


def _arguments(count: int) -> str:
    return f"{count or 'no'} argument{'' if count == 1 else 's'}"


def _accepted_by(func: Any, is_bound: bool) -> _Accepted | None:
    if isinstance(func, type):
        # Others may do anything when they are called
        cls: Any = func
        init = cls.__init__
        if (
            type(cls).__call__ is not type.__call__
            or cls.__new__ is not object.__new__
            or not isinstance(init, FunctionType)
        ):
            return None
        func, is_bound = init, True
    accepted: _Accepted | None
    if isinstance(func, FunctionType):
        accepted = _read_code(func)
    elif isinstance(func, (BuiltinFunctionType, partial)):
        accepted = _read_signature(func)
    else:
        return None
    if accepted is None or not is_bound:
        return accepted
    least, most, keyword = accepted
    return _Accepted(max(least - 1, 0), None if most is None else most - 1, keyword)


def _read_code(func: FunctionType) -> _Accepted:
    """This is what happens in a call, whatever the ``__signature__`` says."""
    code = func.__code__
    names = code.co_varnames[code.co_argcount :][: code.co_kwonlyargcount]
    defaults: Mapping[str, Any] = func.__kwdefaults__ or {}
    keyword = next((name for name in names if name not in defaults), None)
    takes_any = code.co_flags & inspect.CO_VARARGS
    return _Accepted(
        code.co_argcount - len(func.__defaults__ or ()),
        None if takes_any else code.co_argcount,
        keyword,
    )


def _read_signature(func: Any) -> _Accepted | None:
    try:
        parameters = signature_of(func, follow_wrapped=False).parameters.values()
    except (TypeError, ValueError):  # Doesn't have one
        return None
    by_position = [
        p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    takes_any = any(p.kind is p.VAR_POSITIONAL for p in parameters)
    keyword = next(
        (
            p.name
            for p in parameters
            if p.kind is p.KEYWORD_ONLY and p.default is p.empty
        ),
        None,
    )
    return _Accepted(
        sum(p.default is p.empty for p in by_position),
        None if takes_any else len(by_position),
        keyword,
    )


# ── Types ─────────────────────────────────────────────────────────────────────

# What was found for a function, by what was expected. Only for those with annotations
_known: "WeakKeyDictionary[FunctionType, dict[Any, str | None]]" = WeakKeyDictionary()
_MOST = 64  # In case what is expected is another type each time


def _keep(tp: Any, _: Any) -> Any:
    return tp


replace_types: Callable[[Any, Any], Any] = _keep
"""
Gives a type with only ordinary types in it, and ``Any`` for TypeVars. The second argument
is the function that has it as an annotation, if any. ``_plain`` sets this, as it needs
this module.
"""


def _is_unannotated(func: Any) -> bool:
    # Reading the annotations takes long, and many functions such as lambdas have none
    if sys.version_info >= (3, 14) and func.__annotate__ is not None:
        return False
    return not func.__annotations__


def _wrong_types(func: FunctionType, is_bound: bool, expected: Any) -> str | None:
    if hasattr(func, "__wrapped__"):
        return None  # The annotations are of another function, which this may change
    known = _known.setdefault(func, {})
    key = is_bound, expected
    try:
        return known[key]
    except KeyError:
        pass
    except TypeError:  # Not hashable
        return _compare_types(func, is_bound, expected)
    if len(known) >= _MOST:
        known.clear()
    known[key] = wrong = _compare_types(func, is_bound, expected)
    return wrong


def _compare_types(func: FunctionType, is_bound: bool, expected: Any) -> str | None:
    try:
        hints = read_annotations(func, include_extras=True)
        hints = {name: replace_types(tp, func) for name, tp in hints.items()}
        given, result = get_args(replace_types(expected, None))
    except Exception:  # Any, from code in annotations, such as names that don't exist
        return None
    code = func.__code__
    names = code.co_varnames[: code.co_argcount]
    rest = Any
    if code.co_flags & inspect.CO_VARARGS:
        name = code.co_varnames[code.co_argcount + code.co_kwonlyargcount]
        rest = hints.get(name, Any)
        rest = Any if is_unpacked(rest) else rest
    if type(given) is list:
        for index, tp in enumerate(cast(Any, given), start=is_bound):
            has_name = index < len(names)
            takes = hints.get(names[index], Any) if has_name else rest
            if not satisfies_bound(tp, takes):
                where = f" for `{names[index]}`" if has_name else ""
                return f"takes {_type_name(takes)}{where}, not {_type_name(tp)}"
    if "return" not in hints:
        return None
    returned: Any = hints["return"]
    if inspect.iscoroutinefunction(func):
        returned = Coroutine[Any, Any, returned]
    elif result is None or result is NoneType:
        return None  # Whoever calls it doesn't look at that
    if satisfies_bound(returned, result):
        return None
    return f"returns {_type_name(returned)}, not {_type_name(result)}"

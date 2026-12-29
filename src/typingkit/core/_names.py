"""
Names
=======
The names around a function that annotations in it may use, if those are strings.

Python looks strings up in the module only. Other annotations can also use what is in the
functions and classes around it, and the type parameters of those classes.
"""
# src/typingkit/core/_names.py

import __future__

import sys
from collections.abc import Iterable, Iterator, Mapping
from inspect import CO_OPTIMIZED, currentframe
from types import CodeType, FrameType, FunctionType
from typing import Any, ForwardRef, cast, get_args

__all__ = ["NamesAround"]

# In a class, a name may be that of a method or a value too, such as `list`
_NOT_TYPES = (
    FunctionType,
    classmethod,
    staticmethod,
    property,
    str,
    int,
    float,
    complex,
    bytes,
    list,
    tuple,
    set,
    dict,
)


class NamesAround:
    """
    What the names in the annotations of a function mean around it.

    Make it where the function is decorated. It only keeps what the names stand for, not
    the other variables there.
    """

    __slots__: tuple[str, ...] = ("_func", "_found", "_missing", "_frames")

    def __init__(self, func: Any) -> None:
        func = getattr(func, "__func__", func)  # Of an object with __call__
        self._func: Any = func
        self._found: dict[str, Any] = {}
        self._missing: set[str] = set()
        # Those around the function: their code, and the id of the frame
        self._frames: set[tuple[CodeType, int]] = set()
        # Functions of a module only have the names in there
        if not isinstance(func, FunctionType) or "." not in func.__qualname__:
            return
        self._missing = _names_in(_strings_of(func))
        if not self._missing:
            return
        for frame in _frames_around(func.__code__, currentframe()):
            self._frames.add((frame.f_code, id(frame)))
            self._look_in(frame.f_locals)

    def _look_in(self, names: Mapping[str, Any]) -> None:
        while found := [
            name
            for name in self._missing
            if name in names and not isinstance(names[name], _NOT_TYPES)
        ]:
            for name in found:
                self._found[name] = names[name]
                self._missing.remove(name)
                # An alias may have strings in it, whose names are from here too
                inside = _names_in(_strings_in(names[name]))
                self._missing |= inside - self._found.keys()

    def get(self, args: tuple[Any, ...]) -> dict[str, Any]:
        """
        The names that were found, and those defined since. ``args`` are the arguments of
        the call: the first may be an instance of the class that the function is in.
        """
        if self._missing:
            self._look_in(self._own_class(args))
        if self._missing and self._frames:
            # Only while the functions around it still run, as keeping their variables
            # for longer would keep all of them alive
            frame = currentframe()
            while frame is not None:
                if (frame.f_code, id(frame)) in self._frames:
                    self._look_in(frame.f_locals)
                frame = frame.f_back
        return self._found.copy()

    def _own_class(self, args: tuple[Any, ...]) -> dict[str, Any]:
        """The class that the function is in, by its name."""
        path = self._func.__qualname__.rpartition(".")[0]
        if args and not path.endswith("<locals>"):
            cls: type = args[0] if isinstance(args[0], type) else type(args[0])
            # With exec, functions may have none, but classes say this
            module = self._func.__module__ or "builtins"
            for base in cls.__mro__:
                if (base.__module__, base.__qualname__) == (module, path):
                    return {base.__name__: base}
        return {}


def _frames_around(code: CodeType, frame: FrameType | None) -> Iterator[FrameType]:
    """
    The frames of what a function was defined in, from the inside out, without the module.
    Decorators and others that are called in between are left out.
    """
    while frame is not None:
        if _defines(frame.f_code, code):
            if frame.f_code.co_name == "<module>":
                return
            yield frame
            code = frame.f_code
        frame = frame.f_back


def _defines(outer: CodeType, code: CodeType) -> bool:
    """
    Whether ``code`` is written in ``outer``, but not in another function inside of it.
    """
    for const in outer.co_consts:
        if const is code:
            return True
        # Classes, and what makes the type parameters, may have finished already
        if isinstance(const, CodeType) and (
            not const.co_flags & CO_OPTIMIZED
            or const.co_name.startswith("<generic parameters of ")
        ):
            if _defines(const, code):
                return True
    return False


# ── Names in strings ──────────────────────────────────────────────────────────


def _strings_of(func: Any) -> Iterator[str]:
    """The annotations of ``func``, or parts of them, that are strings."""
    if sys.version_info >= (3, 14):
        is_text = func.__code__.co_flags & __future__.annotations.compiler_flag
        if not is_text:
            # Reading them the usual way may raise, if a name in them is defined later
            from annotationlib import Format, get_annotations

            yield from get_annotations(func, format=Format.STRING).values()
            return
    for annotation in func.__annotations__.values():
        yield from _strings_in(annotation)


def _strings_in(tp: Any) -> Iterator[str]:
    if isinstance(tp, str):
        yield tp
    elif isinstance(tp, ForwardRef):
        yield tp.__forward_arg__
    else:
        inside = cast(Iterable[Any], tp if isinstance(tp, list) else get_args(tp))
        for arg in inside:
            yield from _strings_in(arg)


def _names_in(strings: Iterable[str]) -> set[str]:
    """The names that these annotations use, also in the strings inside of them."""
    names = set[str]()
    for string in strings:
        try:
            # In brackets, as it may have several lines, or start with a *
            code = compile(f"[{string}\n]", "<annotation>", "eval", dont_inherit=True)
        except (SyntaxError, ValueError):  # Such as in Literal["a b"]
            continue
        names.update(code.co_names)
        names |= _names_in(const for const in code.co_consts if isinstance(const, str))
    return names

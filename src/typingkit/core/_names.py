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
from typing import Any, ForwardRef, TypeAliasType, cast, get_args, get_origin

from typing_extensions import TypeVar

__all__ = ["NamesAround", "NamesAroundClass"]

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
        # The code of the frames around the function, by the id of the frame. Not a set, as
        # code that torch.compile has made can't be hashed
        self._frames: dict[int, CodeType] = {}
        # Functions of a module only have the names in there
        if not isinstance(func, FunctionType) or "." not in func.__qualname__:
            return
        self._missing = _names_in(_strings_of(func))
        if not self._missing:
            return
        self._look_in_frames(func.__code__, currentframe())

    def _look_in_frames(self, code: CodeType, frame: FrameType | None) -> None:
        for around in _frames_around(code, frame):
            self._frames[id(around)] = around.f_code
            self._look_in(around.f_locals)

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
        if self._missing and args:
            self._look_in(self._own_class(args))
        if self._missing and self._frames:
            # Only while the functions around it still run, as keeping their variables
            # for longer would keep all of them alive
            frame = currentframe()
            while frame is not None:
                if self._frames.get(id(frame)) is frame.f_code:
                    self._look_in(frame.f_locals)
                frame = frame.f_back
        return self._found.copy()

    def _own_class(self, args: tuple[Any, ...]) -> dict[str, Any]:
        """The class that the function is in, by its name."""
        path = self._func.__qualname__.rpartition(".")[0]
        if not path.endswith("<locals>"):
            cls: type = args[0] if isinstance(args[0], type) else type(args[0])
            # With exec, functions may have none, but classes say this
            module = self._func.__module__ or "builtins"
            for base in cls.__mro__:
                if (base.__module__, base.__qualname__) == (module, path):
                    return {base.__name__: base}
        return {}


class NamesAroundClass(NamesAround):
    """
    The same for the annotations in a class. Make it in ``__init_subclass__``.
    """

    __slots__: tuple[str, ...] = ("module",)

    def __init__(self, cls: type) -> None:  # pyright: ignore[reportMissingSuperCall]
        self._func: Any = None
        self._found: dict[str, Any] = {}
        self._frames: dict[int, CodeType] = {}
        # The names of its module, which may not be in sys.modules, as with exec
        self.module: dict[str, Any] | None = None
        self._missing: set[str] = _names_in(_strings_of_class(cls))
        if not self._missing:
            return
        self._look_in(_types_in(cls))
        # What has this name may be an older class. The class itself isn't known yet, as
        # a decorator may replace it
        self._missing.discard(cls.__name__)
        frame = currentframe()
        while frame is not None:
            code = _code_of_class(frame.f_code, cls.__qualname__)
            if code is not None:
                self.module = frame.f_globals
                self._look_in_frames(code, frame)
                break
            frame = frame.f_back

    def get_for(self, cls: type) -> dict[str, Any]:
        """The names for the annotations of ``cls``, which was made from this class."""
        params: tuple[Any, ...] = getattr(cls, "__type_params__", ())
        return {
            cls.__name__: cls,
            **self.get(()),
            **{param.__name__: param for param in params},
        }


def _types_in(cls: type) -> dict[str, Any]:
    """The types in the body of a class. A field may have the name of its own type."""
    return {
        name: value
        for name, value in vars(cls).items()
        if isinstance(value, (type, TypeVar, TypeAliasType))
        or get_origin(value) is not None
    }


def _code_of_class(outer: CodeType, qualname: str) -> CodeType | None:
    """The body of a class that ``outer`` makes, or None if it doesn't."""
    for const in outer.co_consts:
        if isinstance(const, CodeType) and _runs_in_place(const):
            if const.co_qualname == qualname and not const.co_flags & CO_OPTIMIZED:
                return const
            if (found := _code_of_class(const, qualname)) is not None:
                return found
    return None


def _runs_in_place(code: CodeType) -> bool:
    """Whether it runs where it is written: a class, or what makes type parameters."""
    return not code.co_flags & CO_OPTIMIZED or code.co_name.startswith(
        "<generic parameters of "
    )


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
        # That may have finished already
        if isinstance(const, CodeType) and _runs_in_place(const):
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


def _strings_of_class(cls: Any) -> Iterator[str]:
    if sys.version_info >= (3, 14):
        from annotationlib import Format, get_annotations

        yield from get_annotations(cls, format=Format.STRING).values()
    else:
        for annotation in vars(cls).get("__annotations__", {}).values():  # pyright: ignore[reportUnreachable]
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

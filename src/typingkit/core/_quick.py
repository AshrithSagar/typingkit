"""
Quick checks
=======
Python code that is written for one function or dataclass, and accepts calls in which
everything is as it mostly is.

It never refuses anything by itself. What it doesn't accept is checked by ``_enforce`` or
``typed_dataclass``, as if this wasn't there, which raise the errors. So this has to be
right about what it accepts, but may leave out whatever is rare or complicated.
"""
# src/typingkit/core/_quick.py

# pyright: reportPrivateUsage = false

from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
from types import CodeType
from typing import Any, Literal, cast, get_args, get_origin

import typingkit.core._options as _options
from typingkit.checkers._backends import Known
from typingkit.core._binding import Checked, _Size
from typingkit.core._dims import Repeated, is_variable, is_variadic
from typingkit.core._instances import known_sizes
from typingkit.core._matching import DEFAULT_MATCHER
from typingkit.core._parsed import QuickContainer
from typingkit.core._sizes import class_sizes, method_sizes, only_size
from typingkit.core._validators import is_length_allowed

CALLS_BEFORE: int = 16
"""
How often something is checked before code is written for it. That takes as long as about
100 checks, so isn't worth it for what is called once or twice.
"""

_MISSING: Any = object()
_NO_SIZES: Mapping[Any, Any] = {}


@lru_cache(maxsize=512)
def _compiled(source: str) -> CodeType:
    # Functions of the same kind have the same code, as what differs is given to it
    return compile(source, "<typingkit>", "exec")


class _Code:
    """
    Code that is being written. It has no text from outside in it, apart from the names of
    fields: what it needs is in variables, see ``given``.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.values: list[Any] = []
        # The variable with the size of each TypeVar, and those that always have one
        self.sizes: dict[Any, str] = {}
        self.certain: set[Any] = set()

    def given(self, value: Any) -> str:
        """A variable that has ``value``."""
        self.values.append(value)
        return f"v{len(self.values) - 1}"

    def add(self, indent: int, *lines: str) -> None:
        self.lines.extend("    " * indent + line for line in lines)

    def finish(self, first_line: str) -> Any:
        """The function that was written."""
        names = ", ".join(f"v{i}" for i in range(len(self.values)))
        body = [f"    {line}" for line in (first_line, *self._start(), *self.lines)]
        source = "\n".join((f"def make({names}):", *body, "    return quick", ""))
        namespace: dict[str, Any] = {}
        exec(_compiled(source), namespace)
        return namespace["make"](*self.values)

    def _start(self) -> Iterable[str]:
        for variable, name in self.sizes.items():
            if variable not in self.certain:
                yield f"    {name} = None"

    # ── Checks ────────────────────────────────────────────────────────────────

    def check(
        self,
        indent: int,
        name: str,
        checked: Checked | None,
        known: Known | None,
        refuse: str,
        is_certain: bool = True,
    ) -> bool:
        """
        Write a check of the variable ``name``, which does ``refuse`` unless it is right.
        ``is_certain`` says whether that always runs. False if it can't be written.
        """
        if checked is None or not checked.is_checkable:
            if known is not None:
                self._check_type(indent, name, known, refuse)
            return True
        if not checked.is_read:
            checked.read()
        parsed = checked.parsed
        if parsed is None or checked.union is not None:
            return False
        container = parsed.quick_container()
        shape = None if isinstance(parsed, _Size) else parsed.quick_shape()
        if (
            shape is None
            and container is None
            and not (isinstance(parsed, _Size) and parsed.in_signature)
        ):
            return False
        if DEFAULT_MATCHER.fits(None, checked.plain):
            self.add(indent, f"if {name} is not None:")
            indent, is_certain = indent + 1, False
        if container is not None:
            self._check_container(indent, name, container, refuse, is_certain)
            return True
        if shape is None:
            # Not a bool, nor an integer of NumPy, which may be right too
            self.add(indent, f"if type({name}) is not int: {refuse}")
            self._bind(indent, parsed.annotation, name, refuse, is_certain)
            return True
        types = shape.types
        if types is None:
            if known is None:
                return False
            types = known.types
        self.add(indent, f"if type({name}) not in {self.given(types)}: {refuse}")
        if shape.dtype is not None:
            dtype = self.given(shape.dtype)
            self.add(
                indent,
                f"if {name}.dtype is not {dtype}.seen"
                + f" and {name}.dtype is not {dtype}.seen_before: {refuse}",
            )
        self._check_shape(indent, name, shape.dims, refuse, is_certain)
        return True

    def _check_container(
        self,
        indent: int,
        name: str,
        container: QuickContainer,
        refuse: str,
        is_certain: bool,
    ) -> None:
        types = self.given(container.types)
        self.add(indent, f"if type({name}) not in {types}: {refuse}")
        only, allowed = only_size(container.allowed), container.allowed
        if only is not None:
            self.add(indent, f"if len({name}) != {only}: {refuse}")
        elif allowed is not None:
            is_allowed = f"{self.given(is_length_allowed)}(len({name}), "
            self.add(indent, f"if not {is_allowed}{self.given(allowed)}): {refuse}")
        if is_variable(container.length):
            self._bind(indent, container.length, f"len({name})", refuse, is_certain)
        # Read each time, as there are none until some items were accepted
        self.add(
            indent,
            f"known = {self.given(container.known)}.types",
            f"if known is None: {refuse}",
        )
        columns = (name, f"{name}.values()") if container.is_mapping else (name,)
        for index, column in enumerate(columns):
            self.add(
                indent,
                f"if not known[{index}].issuperset(map(type, {column})): {refuse}",
            )

    def _check_type(self, indent: int, name: str, known: Known, refuse: str) -> None:
        condition = f"type({name}) not in {self.given(known.types)}"
        if known.origin is not None:
            condition += f" and {name} not in {self.given(known)}"
        self.add(indent, f"if {condition}: {refuse}")

    def _check_shape(
        self,
        indent: int,
        name: str,
        dims: tuple[Any, ...],
        refuse: str,
        is_certain: bool,
    ) -> None:
        at = next((i for i, dim in enumerate(dims) if is_variadic(dim)), None)
        if len(dims) == 1 and isinstance(dims[0], Repeated):
            return  # Any shape
        self.add(indent, f"shape = {name}.shape")
        if at is None:
            self.add(indent, f"if len(shape) != {len(dims)}: {refuse}")
        elif len(dims) > 1:
            self.add(indent, f"if len(shape) < {len(dims) - 1}: {refuse}")
        for index, dim in enumerate(dims):
            if at is not None and index > at:
                index -= len(dims)  # From the end
            size = f"shape[{index}]"
            if index == at:
                end = index + 1 - len(dims)
                size = f"tuple(shape[{index}:{end or ''}])"
            if is_variable(dim):
                self._bind(indent, dim, size, refuse, is_certain)
            elif type(dim) is int:
                self.add(indent, f"if {size} != {dim}: {refuse}")
            elif cast(Any, get_origin(dim)) is Literal:
                sizes = self.given(frozenset(get_args(dim)))
                self.add(indent, f"if {size} not in {sizes}: {refuse}")

    def _bind(
        self, indent: int, variable: Any, size: str, refuse: str, is_certain: bool
    ) -> None:
        """Compare the size of a TypeVar to the one it has, if any, or keep it."""
        name = self.sizes.get(variable)
        if variable in self.certain:
            self.add(indent, f"if {size} != {name}: {refuse}")
        elif name is None and is_certain:
            name = self.sizes[variable] = f"n{len(self.sizes)}"
            self.certain.add(variable)
            self.add(indent, f"{name} = {size}")
        else:
            if name is None:
                name = self.sizes[variable] = f"n{len(self.sizes)}"
            self.add(
                indent,
                f"if {name} is None: {name} = {size}",
                f"elif {size} != {name}: {refuse}",
            )

    def options_are_changed(self) -> str:
        """An expression for whether something may be turned off."""
        scoped = self.given(_options._scoped_overrides.get)
        options, initial = self.given(_options), self.given(_options.INITIAL_DEFAULT)
        changed = f"{options}.global_default_runtime_options is not {initial}"
        return f"{scoped}() or {changed}"


## ── Functions ────────────────────────────────────────────────────────────────


class Parameter:
    """One to check: what it is called, and where it is in the arguments."""

    __slots__: tuple[str, ...] = (
        "name",
        "position",
        "checked",
        "known",
        "has_default",
        "default",
    )

    def __init__(
        self,
        name: str,
        position: int | None,
        checked: Checked | None,
        known: Known | None,
        has_default: bool,
        default: Any,
    ) -> None:
        self.name: str = name
        self.position: int | None = position
        self.checked: Checked | None = checked
        self.known: Known | None = known
        self.has_default: bool = has_default
        # Only if its size is checked. None if that isn't needed
        self.default: Any = default


def quick_function(
    func: Callable[..., Any],
    parameters: list[Parameter],
    count: int,
    result: tuple[Checked | None, Known | None] | None,
    method_of: tuple[str, str] | None,
    slowly: Callable[..., Any],
    finish: Callable[..., Any],
) -> Callable[..., Any] | None:
    """
    A function that does the same as ``slowly``: check the arguments, call ``func`` and
    check the result. None if there is something in the signature that this doesn't know.

    ``count`` is the number of positional parameters, and ``method_of`` where the class is
    of which it is a method. ``finish`` is given the arguments, sizes and result if that
    may be wrong, as the function has run by then.
    """
    code = _Code()
    slow = f"return {code.given(slowly)}(*args, **kwargs)"
    keys_of_sizes: list[tuple[Any, str]] = []
    if method_of is not None:
        # They may be of the instance, which is only known in a call
        # That of the result alone too, for which the instance may have a size already
        of_result = None if result is None else result[0]
        for variable in _variables((*(p.checked for p in parameters), of_result)):
            code.sizes[variable] = f"n{len(code.sizes)}"
            keys_of_sizes.append((variable, code.sizes[variable]))
    run = code.given(func)
    code.add(
        1,
        f"if {code.options_are_changed()}:",
        f"    if {code.given(_options.RuntimeOptions.is_turned_off)}(): return {run}(*args, **kwargs)",
        f"    {slow}",
    )
    if method_of is not None:
        find, where = code.given(known_sizes), code.given(method_of)
        code.add(
            1,
            f"if not args: {slow}",
            f"own = {find}(args[0], {where})",
            f"if own is None: {slow}",
            "keys, sizes, around = own",
        )
        if keys_of_sizes:
            code.add(1, "if keys:")
        for variable, name in keys_of_sizes:
            typevar = code.given(variable)
            code.add(
                2,
                f"if {typevar} in keys:",
                f"    {name} = sizes.get(keys[{typevar}])",
                f"    if {name} is None: {slow}",
            )
    _write_arguments(code, parameters, count, slow)
    for index, p in enumerate(parameters):
        indent = 1
        if p.has_default:
            code.add(1, f"if a{index} is not missing:")
            indent = 2
        start = len(code.lines)
        if not code.check(
            indent, f"a{index}", p.checked, p.known, slow, is_certain=not p.has_default
        ):
            return None
        if len(code.lines) == start:
            code.add(indent, "pass")
        if p.default is not None:
            code.add(1, f"else: {slow}")

    sizes = ", ".join(f"{code.given(v)}: {name}" for v, name in code.sizes.items())
    _write_call(code, run, sizes, method_of is not None)
    if result is not None:
        ends = f"return {code.given(finish)}(args, {{{sizes}}}, result)"
        before = len(code.lines), code.sizes.copy(), code.certain.copy()
        if not code.check(1, "result", *result, ends):
            del code.lines[before[0] :]
            code.sizes, code.certain = before[1:]
            code.add(1, ends)
    code.add(1, "return result")
    code.lines.insert(0, f"    missing = {code.given(_MISSING)}")
    quick: Callable[..., Any] = code.finish("def quick(*args, **kwargs):")
    return quick


def _variables(all_checked: Iterable[Checked | None]) -> Iterable[Any]:
    """The TypeVars in annotations, each once."""
    found: dict[Any, None] = {}
    for checked in all_checked:
        if checked is None or not checked.is_checkable:
            continue
        if not checked.is_read:
            checked.read()
        parsed = checked.parsed
        if isinstance(parsed, _Size):
            found[parsed.annotation] = None
        elif parsed is not None and (own := parsed.quick_container()) is not None:
            if is_variable(own.length):
                found[own.length] = None
        elif parsed is not None and (shape := parsed.quick_shape()) is not None:
            found.update(dict.fromkeys(filter(is_variable, shape.dims)))
    return found


def _write_arguments(
    code: _Code, parameters: list[Parameter], count: int, slow: str
) -> None:
    """Put the arguments that are checked in ``a0``, ``a1``, ..., or ``missing``."""
    if not parameters:
        return
    code.add(1, "count = len(args)", f"if count == {count} and not kwargs:")
    names = ["_"] * count
    for index, p in enumerate(parameters):
        if p.position is None:
            code.add(2, f"a{index} = missing")
        else:
            names[p.position] = f"a{index}"
    if names:
        code.add(2, f"{', '.join(names)}, = args")
    code.add(1, "else:")
    for index, p in enumerate(parameters):
        by_name = f"kwargs.get({p.name!r}, missing)"
        if p.position is not None:
            by_name = f"args[{p.position}] if count > {p.position} else {by_name}"
        code.add(2, f"a{index} = {by_name}")
        if not p.has_default:
            code.add(2, f"if a{index} is missing: {slow}")


def _write_call(code: _Code, run: str, sizes: str, is_method: bool) -> None:
    call = f"result = {run}(*args, **kwargs)"
    set_own, set_class = code.given(method_sizes.set), code.given(class_sizes.set)
    reset_own, reset_class = (
        code.given(method_sizes.reset),
        code.given(class_sizes.reset),
    )
    indent = 1
    if not sizes:
        # The function may make arrays, to which sizes around it must not apply
        around = f"{code.given(method_sizes.get)}() or {code.given(class_sizes.get)}()"
        condition = f"keys or {around}" if is_method else around
        code.add(1, f"if not ({condition}): {call}", "else:")
        indent = 2
    of_class = "around" if is_method else code.given(_NO_SIZES)
    code.add(
        indent,
        f"own_token = {set_own}({{{sizes}}})",
        f"class_token = {set_class}({of_class})",
        f"try: {call}",
        "finally:",
        f"    {reset_own}(own_token)",
        f"    {reset_class}(class_token)",
    )


## ── Dataclasses ──────────────────────────────────────────────────────────────


class QuickFields:
    """``quick_fields``, once instances with those fields are made more than a few times."""

    __slots__: tuple[str, ...] = ("fields", "checks", "accept")

    def __init__(self, fields: tuple[tuple[str, Checked, Known | None], ...]) -> None:
        self.fields: tuple[tuple[str, Checked, Known | None], ...] = fields
        self.checks: int = 0
        self.accept: Callable[[Any], bool] | None = None

    def count(self) -> None:
        """Say that an instance was checked, and found to be right."""
        if self.checks <= CALLS_BEFORE:
            self.checks += 1
            if self.checks == CALLS_BEFORE:
                self.accept = quick_fields(self.fields)


def quick_fields(
    fields: Iterable[tuple[str, Checked, Known | None]],
) -> Callable[[Any], bool] | None:
    """
    A function that says whether the fields of an instance are right for sure. None if
    there is one that this doesn't know.
    """
    code = _Code()
    code.add(1, f"if {code.options_are_changed()}: return False", "try:")
    names: list[str] = []
    for index, (name, _, _) in enumerate(fields := tuple(fields)):
        if not name.isidentifier():  # From make_dataclass, which refuses these too
            return None
        names.append(f"a{index}")
        code.add(2, f"a{index} = self.{name}")
    if not names:
        return None
    code.add(1, "except AttributeError: return False")  # Not set yet
    for name, (_, checked, known) in zip(names, fields):
        if not code.check(1, name, checked, known, "return False"):
            return None
    code.add(1, "return True")
    quick: Callable[[Any], bool] = code.finish("def quick(self):")
    return quick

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

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
from types import CodeType, UnionType
from typing import Any, Literal, TypeVarTuple, cast, get_args, get_origin

from typing_extensions import TypeVar

import typingkit.core._options as _options
from typingkit._compat import subscript_origin
from typingkit.checkers._backends import Known
from typingkit.core._binding import Checked, _Size
from typingkit.core._dimexpr import computed_constraint, is_computed
from typingkit.core._dims import (
    Broadcasting,
    Repeated,
    broadcast,
    broadcasts_to,
    exact_dims,
    is_variable,
    is_variadic,
)
from typingkit.core._instances import known_sizes
from typingkit.core._matching import _MAPPING_TYPES, DEFAULT_MATCHER
from typingkit.core._parsed import QuickContainer, QuickShape
from typingkit.core._running import Running, running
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


type Fits = Callable[[type, Any], bool]

_MAX_DEPTH = 4  # A type alias may contain itself


class Accepted:
    """The types that are accepted for ``plain``."""

    __slots__: tuple[str, ...] = ("fits", "plain", "types")
    _MOST: int = 16  # Few are common, and each is kept alive

    def __init__(self, fits: Fits, plain: Any) -> None:
        self.fits: Fits = fits
        self.plain: Any = plain
        self.types: set[type] = set()

    def add(self, tp: type) -> bool:
        """Whether every value of ``tp`` is accepted. Remembers that."""
        is_accepted = self.fits(tp, self.plain)
        if is_accepted and len(self.types) < self._MOST:
            self.types.add(tp)
        return is_accepted


class Computed:
    """The sizes of a dimension that is computed, such as ``Add[N, Literal[1]]``."""

    __slots__: tuple[str, ...] = ("dim", "variables", "known")
    _MOST: int = 1024

    def __init__(self, dim: Any) -> None:
        self.dim: Any = dim
        self.variables: tuple[Any, ...] = dim.__parameters__
        # By those of its TypeVars: a tuple if it has several. Only if it can be one
        self.known: dict[Any, int] = {}

    def allows(self, sizes: Any, size: int) -> bool:
        """Whether it can be ``size``, given ``sizes``. Remembers that."""
        several = sizes if len(self.variables) > 1 else (sizes,)
        if None in several:
            return False
        try:
            allowed = computed_constraint(self.dim, dict(zip(self.variables, several)))
        except Exception:  # Such as for a Log that isn't an integer
            return False
        only = only_size(allowed)
        if isinstance(only, int):
            if len(self.known) >= self._MOST:
                self.known.clear()
            self.known[sizes] = only
        return allowed is None or is_length_allowed(size, allowed)


def _union(types: Iterable[Any]) -> Any:
    return subscript_origin(UnionType, tuple(types))


def _is_other_class(tp: Any, arrays: Iterable[Any]) -> bool:
    """Whether ``tp`` is an ordinary class that none of ``arrays`` is a kind of."""
    try:
        return isinstance(tp, type) and not any(issubclass(a, tp) for a in arrays)
    except TypeError:  # Such as for some protocols
        return False


def _can_be_computed(dim: Any) -> bool:
    return is_computed(dim) and all(isinstance(v, TypeVar) for v in dim.__parameters__)


class _Code:
    """
    Code that is being written. It has no text from outside in it, apart from the names of
    fields: what it needs is in variables, see ``given``.
    """

    def __init__(self, fits: Fits | None, is_method: bool = False) -> None:
        # Says what a type is accepted for. None if ordinary types aren't checked
        self.fits: Fits | None = fits
        # Then a size may be that of the instance, so none is known when writing this
        self.is_method: bool = is_method
        self.lines: list[str] = []
        self.values: list[Any] = []
        # The variable with the size of each TypeVar, and those that always have one
        self.sizes: dict[Any, str] = {}
        self.certain: set[Any] = set()
        # Those that have to be broadcast to that of a TypeVar, once this has one: the
        # variable, and whether it always has a size
        self.broadcast: dict[Any, list[tuple[str, bool]]] = {}
        # Those that are computed from others: the variable, what the annotation says, and
        # whether it always has a size
        self.computed: list[tuple[str, Any, bool]] = []
        # Variables that are None at first
        self.initial: list[str] = []
        self._count: int = 0

    def given(self, value: Any) -> str:
        """A variable that has ``value``."""
        self.values.append(value)
        return f"v{len(self.values) - 1}"

    def new(self, letter: str) -> str:
        """A variable that isn't used yet."""
        self._count += 1
        return f"{letter}{self._count}"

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
        uncertain = [n for v, n in self.sizes.items() if v not in self.certain]
        for name in (*uncertain, *self.initial):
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
        depth: int = 0,
    ) -> bool:
        """
        Write a check of the variable ``name``, which does ``refuse`` unless it is right.
        ``is_certain`` says whether that always runs, and ``depth`` how many containers it
        is in. False if it can't be written. ``check_others`` has to come after all.
        """
        if checked is None or not checked.is_checkable:
            if known is not None:
                self._check_type(indent, name, known, refuse)
            elif checked is not None and depth:
                self._check_by_type(indent, name, checked.plain, refuse)
            return True
        if not checked.is_read:
            checked.read()
        parsed = checked.parsed
        if checked.union is not None:
            return self._check_union(indent, name, checked, refuse, depth)
        if parsed is None:
            return self._check_contents(indent, name, checked, refuse, depth)
        container = parsed.quick_container()
        shape = None if isinstance(parsed, _Size) else parsed.quick_shape()
        if (
            shape is None
            and container is None
            and not (isinstance(parsed, _Size) and parsed.in_signature)
        ):
            return False
        if shape is not None and not self._knows_dims(shape.dims, depth):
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
        self.add(indent, f"if not ({self._is_array(name, shape)}): {refuse}")
        self._check_array(indent, name, shape, refuse, is_certain, depth)
        return True

    def _is_array(self, name: str, shape: QuickShape) -> str:
        """An expression for whether it is an array of that library, for sure."""
        if shape.types is not None:
            return f"type({name}) in {self.given(shape.types)}"
        is_one = shape.is_one
        assert is_one is not None
        accepted = Accepted(lambda tp, _: is_one(tp), None)
        types, add = self.given(accepted.types), self.given(accepted.add)
        return f"type({name}) in {types} or {add}(type({name}))"

    def _shape(self, name: str, shape: QuickShape) -> str:
        if shape.shape_of is None:
            return f"{name}.shape"
        return f"{self.given(shape.shape_of)}({name})"

    def _knows_dims(self, dims: tuple[Any, ...], depth: int) -> bool:
        # The items of a container are many, so what is computed for each isn't kept
        return all(_can_be_computed(d) and not depth for d in dims if is_computed(d))

    def _check_array(
        self,
        indent: int,
        name: str,
        shape: QuickShape,
        refuse: str,
        is_certain: bool,
        depth: int,
    ) -> None:
        """Check the dtype and shape of what is known to be an array."""
        if shape.dtype is not None:
            dtype = self.given(shape.dtype)
            wrong = (
                f"{name}.dtype is not {dtype}.seen"
                + f" and {name}.dtype is not {dtype}.seen_before"
            )
            if shape.types is None:
                # Some libraries make a new one each time. To NumPy, None is float64
                wrong += f" and ({dtype}.seen is None or {name}.dtype != {dtype}.seen)"
            self.add(indent, f"if {wrong}: {refuse}")
        # The items of a container are many, so aren't kept to broadcast them
        dims = exact_dims(shape.dims) if depth else shape.dims
        self._check_shape(indent, self._shape(name, shape), dims, refuse, is_certain)

    def _check_union(
        self, indent: int, name: str, checked: Checked, refuse: str, depth: int
    ) -> bool:
        """
        Check a union of arrays with different numbers of dimensions, so that at most one
        of them can be meant. Also with ordinary classes in it, as in ``Vector[N] | float``.
        """
        shapes = dict[int, QuickShape]()
        members = checked.union or ()
        for member in members:
            if not member.is_read:
                member.read()
            parsed = member.parsed
            shape = None if parsed is None else parsed.quick_shape()
            if (
                shape is None
                or len(shape.dims) in shapes
                or any(map(is_variadic, shape.dims))
                or any(
                    isinstance(dim, Broadcasting) and is_variadic(dim.variable)
                    for dim in shape.dims
                )
                or not self._knows_dims(shape.dims, depth)
            ):
                return False
            shapes[len(shape.dims)] = shape
        others = checked.others
        if not shapes or checked.others_of_items:
            return False
        first = next(iter(shapes.values()))
        if any(
            (s.types, s.is_one) != (first.types, first.is_one) for s in shapes.values()
        ):
            return False  # Of several libraries
        arrays = first.types or [member.plain for member in members]
        if others and (
            self.fits is None or not all(_is_other_class(tp, arrays) for tp in others)
        ):
            return False
        if DEFAULT_MATCHER.fits(None, checked.plain):
            self.add(indent, f"if {name} is not None:")
            indent += 1
        is_array = self._is_array(name, first)
        self.add(
            indent, f"if {is_array}:", f"    rank = len({self._shape(name, first)})"
        )
        for rank, shape in shapes.items():
            self.add(indent + 1, f"if rank == {rank}:")
            self._check_array(indent + 2, name, shape, refuse, False, depth)
            self.add(indent + 2, "pass")
        self.add(
            indent + 1, f"if rank not in {self.given(frozenset(shapes))}: {refuse}"
        )
        if others:
            self.add(indent, "else:")
            self._check_by_type(indent + 1, name, _union(others), refuse)
        else:
            self.add(indent, f"else: {refuse}")
        return True

    def _check_contents(
        self, indent: int, name: str, checked: Checked, refuse: str, depth: int
    ) -> bool:
        """Check each item of an ordinary container, such as a list of arrays."""
        if depth >= _MAX_DEPTH or DEFAULT_MATCHER.fits(None, checked.plain):
            return False
        depth += 1
        if checked.items and not checked.is_homogeneous:
            self.add(
                indent,
                f"if type({name}) is not tuple: {refuse}",
                f"if len({name}) != {len(checked.items)}: {refuse}",
            )
            for index, item in enumerate(checked.items):
                own = self.new("i")
                self.add(indent, f"{own} = {name}[{index}]")
                if not self.check(indent, own, item, None, refuse, False, depth):
                    return False
            return True
        origin, inside = checked.origin, checked.items or checked.inside
        types: Iterable[type]
        if origin in _MAPPING_TYPES:
            types, columns = (dict,), f"{name}.items()"
        else:
            types, columns = (list, tuple, set, frozenset, deque), name
        types = frozenset(tp for tp in types if issubclass(tp, origin))
        if not types or not inside:
            return False
        self.add(indent, f"if type({name}) not in {self.given(types)}: {refuse}")
        names = [self.new("i") for _ in inside]
        self.add(indent, f"for {', '.join(names)} in {columns}:")
        for own, item in zip(names, inside):
            if not self.check(indent + 1, own, item, None, refuse, False, depth):
                return False
        self.add(indent + 1, "pass")
        return True

    def _check_by_type(self, indent: int, name: str, plain: Any, refuse: str) -> None:
        """Check that every value of that type is right, for what has no ``Known``."""
        if self.fits is None or plain is Any or plain is object:
            return
        accepted = Accepted(self.fits, plain)
        self.add(
            indent,
            f"if type({name}) not in {self.given(accepted.types)}"
            + f" and not {self.given(accepted.add)}(type({name})): {refuse}",
        )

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
        actual: str,
        dims: tuple[Any, ...],
        refuse: str,
        is_certain: bool,
    ) -> None:
        """``actual`` is an expression for the shape."""
        at = next(
            (
                i
                for i, dim in enumerate(dims)
                if is_variadic(dim.variable if isinstance(dim, Broadcasting) else dim)
            ),
            None,
        )
        if len(dims) == 1 and isinstance(dims[0], Repeated):
            return  # Any shape
        self.add(indent, f"shape = {actual}")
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
            elif type(dim) is Broadcasting:
                own = self.new("b")
                self.add(indent, f"{own} = {size}")
                self.broadcast.setdefault(dim.variable, []).append((own, is_certain))
                if not is_certain:
                    self.initial.append(own)
            elif is_computed(dim):
                own = self.new("c")
                self.add(indent, f"{own} = {size}")
                self.computed.append((own, dim, is_certain))
                if not is_certain:
                    self.initial.append(own)
            elif type(dim) is int:
                self.add(indent, f"if {size} != {dim}: {refuse}")
            elif cast(Any, get_origin(dim)) is Literal:
                sizes = self.given(frozenset(get_args(dim)))
                self.add(indent, f"if {size} not in {sizes}: {refuse}")

    def check_others(self, indent: int, refuse: str) -> None:
        """Check the sizes that depend on others, which have to be known by then."""
        self._check_broadcast(indent, refuse)
        for own, dim, is_certain in self.computed:
            computed = Computed(dim)
            names = [
                self.sizes.setdefault(variable, f"n{len(self.sizes)}")
                for variable in computed.variables
            ]
            sizes = names[0] if len(names) == 1 else f"({', '.join(names)})"
            wrong = f"{own} != {self.given(computed.known)}.get({sizes})"
            if not is_certain:
                wrong = f"{own} is not None and {wrong}"
            allows = self.given(computed.allows)
            self.add(indent, f"if {wrong} and not {allows}({sizes}, {own}): {refuse}")
        self.computed = []

    def _check_broadcast(self, indent: int, refuse: str) -> None:
        """
        Compare the sizes that are broadcast to those of the TypeVars, or say that these
        are what all of them are broadcast to.
        """
        for variable, found in self.broadcast.items():
            is_batch = isinstance(variable, TypeVarTuple)
            name = self.sizes.setdefault(variable, f"n{len(self.sizes)}")
            is_known = variable in self.certain
            if not is_known:
                self.add(indent, f"if {name} is None:")
                both = self.given(broadcast)
                for own, is_certain in found:
                    exists = "" if is_certain else f"{own} is not None and "
                    self.add(
                        indent + 1,
                        f"if {name} is None: {name} = {own}",
                        f"elif {exists}{own} != {name}:",
                        f"    {name} = {both}({name}, {own})",
                        f"    if {name} is None: {refuse}",
                    )
                self.add(indent, "else:")
            for own, is_certain in found:
                wrong = f"{own} != {name}"
                if not is_certain:
                    wrong += f" and {own} is not None"
                if is_batch:
                    wrong += f" and not {self.given(broadcasts_to)}({own}, {name})"
                else:
                    wrong += f" and {own} != 1"
                self.add(indent + (not is_known), f"if {wrong}: {refuse}")
            if not self.is_method and any(is_certain for _, is_certain in found):
                if not is_known:
                    self.initial.append(name)  # As it may be read before that
                self.certain.add(variable)
        self.broadcast = {}

    def _bind(
        self, indent: int, variable: Any, size: str, refuse: str, is_certain: bool
    ) -> None:
        """Compare the size of a TypeVar to the one it has, if any, or keep it."""
        name = self.sizes.get(variable)
        if variable in self.certain:
            self.add(indent, f"if {size} != {name}: {refuse}")
        elif name is None and is_certain and not self.is_method:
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
    fits: Fits | None,
    slowly: Callable[..., Any],
    finish: Callable[..., Any],
    uses_checks: Any = None,
) -> Callable[..., Any] | None:
    """
    A function that does the same as ``slowly``: check the arguments, call ``func`` and
    check the result. None if there is something in the signature that this doesn't know.

    ``count`` is the number of positional parameters, and ``method_of`` where the class is
    of which it is a method. ``fits`` says for which types the checker accepts a type of
    value. ``finish`` is given the arguments, sizes and result if that
    may be wrong, as the function has run by then. ``uses_checks`` is what the function is
    for a ``Running``, if it needs one.
    """
    code = _Code(fits, method_of is not None)
    slow = f"return {code.given(slowly)}(*args, **kwargs)"
    run = code.given(func)
    code.add(
        1,
        f"if {code.options_are_changed()}:",
        f"    if {code.given(_options.RuntimeOptions.is_turned_off)}(): return {run}(*args, **kwargs)",
        f"    {slow}",
    )
    start_of_checks = len(code.lines)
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
    code.check_others(1, slow)

    sizes = ", ".join(f"{code.given(v)}: {name}" for v, name in code.sizes.items())
    _write_call(code, run, sizes, method_of is not None, uses_checks)
    if result is not None:
        # Not the sizes of the result itself, which may be bound to the wrong one of them
        known = "own_sizes" if sizes or uses_checks else "{}"
        ends = f"return {code.given(finish)}(args, {known}, result)"
        if uses_checks:
            code.add(1, f"if now.has_new: {ends}")
        length = len(code.lines)
        if code.check(1, "result", *result, ends):
            code.check_others(1, ends)
        else:  # What was written before that may stay in the rest of ``code``
            del code.lines[length:]
            code.add(1, ends)
    code.add(1, "return result")
    if method_of is not None:
        own_sizes = _write_own_sizes(code, method_of, slow)
        code.lines[start_of_checks:start_of_checks] = own_sizes
    code.lines.insert(0, f"    missing = {code.given(_MISSING)}")
    quick: Callable[..., Any] = code.finish("def quick(*args, **kwargs):")
    return quick


def _write_own_sizes(code: _Code, method_of: tuple[str, str], slow: str) -> list[str]:
    """
    Start with the sizes that the instance has, for each TypeVar that the rest of ``code``
    is about. Also for that of the result alone.
    """
    lines = code.lines
    code.lines = []
    find, where = code.given(known_sizes), code.given(method_of)
    code.add(
        1,
        f"if not args: {slow}",
        f"own = {find}(args[0], {where})",
        f"if own is None: {slow}",
        "keys, sizes, around = own",
    )
    if code.sizes:
        code.add(1, "if keys:")
    for variable, name in code.sizes.items():
        typevar = code.given(variable)
        code.add(
            2,
            f"if {typevar} in keys:",
            f"    {name} = sizes.get(keys[{typevar}])",
            f"    if {name} is None: {slow}",
        )
    written = code.lines
    code.lines = lines
    return written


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


def _write_call(
    code: _Code, run: str, sizes: str, is_method: bool, uses_checks: Any
) -> None:
    call = f"result = {run}(*args, **kwargs)"
    set_own, set_class = code.given(method_sizes.set), code.given(class_sizes.set)
    reset_own, reset_class = (
        code.given(method_sizes.reset),
        code.given(class_sizes.reset),
    )
    indent = 1
    if not sizes and not uses_checks:
        # The function may make arrays, to which sizes around it must not apply
        around = f"{code.given(method_sizes.get)}() or {code.given(class_sizes.get)}()"
        condition = f"keys or {around}" if is_method else around
        code.add(1, f"if not ({condition}): {call}", "else:")
        indent = 2
    of_class = "around" if is_method else code.given(_NO_SIZES)
    start = [
        f"own_sizes = {{{sizes}}}",
        f"own_token = {set_own}(own_sizes)",
        f"class_token = {set_class}({of_class})",
    ]
    end = [f"    {reset_own}(own_token)", f"    {reset_class}(class_token)"]
    if uses_checks:
        owner = "args[0]" if is_method else "None"
        make, function = code.given(Running), code.given(uses_checks)
        start += [
            f"now = {make}({function}, {owner}, own_sizes)",
            f"now_token = {code.given(running.set)}(now)",
        ]
        end.append(f"    {code.given(running.reset)}(now_token)")
    code.add(indent, *start, f"try: {call}", "finally:", *end)


def quick_check(
    checked: Checked, known: Known | None, fits: Fits | None
) -> Callable[[Any, dict[Any, Any], Any, tuple[str, str]], bool | None] | None:
    """
    A function for ``check_type``, which is given a value, the sizes that are known, the
    instance if this is in a method, and where its class is. It says whether it has added
    sizes, or None if the value may be wrong. None if this doesn't know the type.
    """
    refuse = "return None"
    code = _Code(fits, is_method=True)  # As some sizes may be known
    code.add(
        1,
        f"if {code.options_are_changed()}: {refuse}",
        "keys = ()",
        "if owner is not None:",
        f"    own = {code.given(known_sizes)}(owner, where)",
        f"    if own is None: {refuse}",
        "    keys, of_owner, _ = own",
    )
    before = len(code.lines)
    if not code.check(1, "value", checked, known, refuse):
        return None
    code.check_others(1, refuse)
    checks = code.lines[before:]
    del code.lines[before:]
    keep: list[str] = []
    for variable, name in code.sizes.items():
        typevar = code.given(variable)
        code.add(
            1,
            f"if {typevar} in keys:",
            f"    {name} = of_owner.get(keys[{typevar}])",
            # The instance has to keep it, or a number is compared to it
            f"    if {name} is None: {refuse}",
            f"else: {name} = sizes.get({typevar})",
        )
        keep += [
            f"    if {name} is not None and sizes.get({typevar}) is None"
            + f" and {typevar} not in keys:",
            f"        sizes[{typevar}] = {name}",
            "        has_new = True",
        ]
    code.lines += [*checks, "    has_new = False", *keep, "    return has_new"]
    quick: Any = code.finish("def quick(value, sizes, owner, where):")
    return quick  # type: ignore[no-any-return]


## ── Dataclasses ──────────────────────────────────────────────────────────────


class QuickFields:
    """``quick_fields``, once instances with those fields are made more than a few times."""

    __slots__: tuple[str, ...] = ("fields", "fits", "checks", "accept")

    def __init__(
        self,
        fields: tuple[tuple[str, Checked, Known | None], ...],
        fits: Fits | None,
    ) -> None:
        self.fits: Fits | None = fits
        self.fields: tuple[tuple[str, Checked, Known | None], ...] = fields
        self.checks: int = 0
        self.accept: Callable[[Any], bool] | None = None

    def count(self) -> None:
        """Say that an instance was checked, and found to be right."""
        if self.checks <= CALLS_BEFORE:
            self.checks += 1
            if self.checks == CALLS_BEFORE:
                self.accept = quick_fields(self.fields, self.fits)


def quick_fields(
    fields: Iterable[tuple[str, Checked, Known | None]], fits: Fits | None
) -> Callable[[Any], bool] | None:
    """
    A function that says whether the fields of an instance are right for sure. None if
    there is one that this doesn't know.
    """
    code = _Code(fits)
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
    code.check_others(1, "return False")
    code.add(1, "return True")
    quick: Callable[[Any], bool] = code.finish("def quick(self):")
    return quick

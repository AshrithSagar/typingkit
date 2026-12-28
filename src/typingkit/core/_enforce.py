"""
Enforce types
=======
Checks every annotation of a function. ``typingkit.core._binding`` checks typingkit's own
types and binds their sizes, and a checker from ``typingkit.checkers`` checks the rest.
"""
# src/typingkit/core/_enforce.py

# pyright: reportPrivateUsage = false

import inspect
import sys
from collections import deque
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral
from operator import index
from types import MappingProxyType, NoneType, SimpleNamespace
from typing import (
    Annotated,
    Any,
    ClassVar,
    ForwardRef,
    Literal,
    NamedTuple,
    NewType,
    ParamSpec,
    ParamSpecArgs,
    ParamSpecKwargs,
    Protocol,
    Self,
    TypeGuard,
    TypeVarTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
    override,
)

import typing_extensions
from typing_extensions import TypeVar

from typingkit._compat import is_union_origin, subscript_origin
from typingkit.checkers._rules import Checker, Rules
from typingkit.checkers._settings import UNSET, _defined, backend_for
from typingkit.core._binding import (
    Call,
    Checked,
    Function,
    Parsed,
    _is_numpy_array,
    _parse,
    with_checks,
)
from typingkit.core._dimexpr import DimExpr
from typingkit.core._matching import (
    _COLLECTION_TYPES,
    _MAPPING_TYPES,
    DEFAULT_MATCHER,
)
from typingkit.core._validators import SizeError
from typingkit.core.generics import (
    _ALIAS_TYPES,
    RuntimeGeneric,
    _build_mapping,
    _runtime_typevar_ctx,
    _substitute,
    is_unpacked,
    read_annotations,
    typevar_bound,
)
from typingkit.core.mapping import SizedMapping
from typingkit.core.sequence import SizedSequence
from typingkit.core.sizes import SizeRange

__all__ = [
    "AnnotationError",
    "enforce_types",
    "plain_annotation",
]

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


class AnnotationError(TypeError):
    """
    Raised when a value doesn't fit the annotation of a parameter or result. The error of
    the checker that refused it is the ``__cause__``.
    """


## ── What the checker gets ────────────────────────────────────────────────────

_BOOLEANS: tuple[Any, ...] = (
    TypeGuard,
    typing_extensions.TypeGuard,
    typing_extensions.TypeIs,
)

# An alias that contains itself with ever longer type arguments never repeats. So stop
# after this many of the same one inside each other.
_MAX_DEPTH = 5


class _Scope(NamedTuple):
    """Where types that are strings are looked up: the names around a function."""

    module: Mapping[str, Any] = MappingProxyType({})
    type_params: Mapping[str, Any] = MappingProxyType({})


@dataclass(slots=True)
class _Alias:
    """What a type alias stands for, and the other aliases that this leads to."""

    value: Any
    is_replaced: bool
    reached: set[Any]


def _key(tp: Any) -> Any:
    """``tp``, or something that is the same for an equal one if it can't be hashed."""
    try:
        hash(tp)
    except TypeError:
        return repr(tp)
    return tp


class _Plain:
    """
    Replaces typingkit's own types in annotations, and collects what it comes across.
    """

    def __init__(self, scope: _Scope) -> None:
        self.scope: _Scope = scope
        # What typingkit checks itself
        self.parsed: list[Parsed] = []
        # The TypeVars that stand for a single int, which may be a size
        self.numbers: set[TypeVar] = set()
        # The TypeVars and aliases being replaced, which may contain themselves
        self._typevars: list[TypeVar] = []
        self._active: list[Any] = []
        # What is known about aliases, and those met while finding that out
        self._aliases: dict[Any, _Alias] = {}
        self._met: list[Any] | None = None
        # The results, by the alias and what they depend on
        self._replaced: dict[Any, Any] = {}

    def replace(self, tp: Any, is_single: bool = False) -> Any:
        """
        ``tp`` for a checker that only knows ordinary types. The same object if there is
        nothing to replace. ``is_single`` says that it is for one value, not for any
        number of them.
        """
        if isinstance(tp, TypeVar):
            if is_single:
                self.numbers.add(tp)
            return self._replace_typevar(tp)
        if tp is Self or isinstance(tp, (ParamSpecArgs, ParamSpecKwargs)):
            return Any
        if isinstance(tp, NewType):
            plain = self.replace(tp.__supertype__)
            return tp if plain is tp.__supertype__ else plain
        origin = get_origin(tp)
        if origin is Annotated:
            plain = self.replace(tp.__origin__, is_single)
            if plain is tp.__origin__:
                return tp
            return subscript_origin(Annotated, (plain, *tp.__metadata__))
        if isinstance(tp, _ALIAS_TYPES) or isinstance(origin, _ALIAS_TYPES):
            return self._replace_alias(tp, is_single)
        if origin is Literal:
            return tp
        if any(origin is boolean for boolean in _BOOLEANS):
            return bool
        if is_unpacked(tp):
            inner = _packed(tp)
            plain = self.replace(inner)
            return tp if plain is inner else subscript_origin(Unpack, (plain,))
        cls = tp if origin is None else origin
        if isinstance(cls, type):
            if cls is SizedSequence or cls is SizedMapping:
                return Any  # Can't be checked at runtime
            if issubclass(cls, (DimExpr, SizeRange)):
                return int
            if issubclass(cls, RuntimeGeneric) or _is_numpy_array(tp):
                return self._replace_own(tp, cls)
            if origin is not None and not _is_in_standard_library(cls):
                self._parse(tp)  # May have a shape too
        return self._replace_arguments(tp, origin, is_single)

    def _parse(self, tp: Any) -> None:
        parsed = _parse(tp)
        if parsed is not None:
            self.parsed.append(parsed)

    def _replace_own(self, tp: Any, cls: Any) -> Any:
        self._parse(tp)
        for arg in get_args(tp):
            self.replace(arg)  # Only for the sizes in it
        if issubclass(cls, RuntimeGeneric):
            return cls.__runtime_generic_plain_type__()
        return cls

    def _replace_typevar(self, typevar: TypeVar) -> Any:
        if typevar in self._typevars:
            return Any
        self._typevars.append(typevar)
        plain = self.replace(_bound(typevar, self.scope))
        self._typevars.pop()
        return plain

    def _replace_alias(self, tp: Any, is_single: bool) -> Any:
        if self._met is not None:
            self._met.append(tp)
            return tp
        key = _key(tp)
        if key not in self._aliases:
            if self._active:
                return Any  # Too deep
            self._explore(tp)
        alias = self._aliases[key]
        if not alias.is_replaced:
            return tp
        if key in self._active:
            # The alias would bring back what was replaced, so nothing is known here
            return Any
        around = frozenset(alias.reached.intersection(self._active))
        result = key, around, frozenset(self._typevars), is_single
        if result not in self._replaced:
            self._active.append(key)
            self._replaced[result] = self.replace(alias.value, is_single)
            self._active.pop()
        return self._replaced[result]

    def _explore(self, tp: Any) -> None:
        """
        Find out which aliases that ``tp`` leads to have something to replace, going over
        each of them once, as there are many ways through those that contain each other.
        """
        typevars, self._typevars = self._typevars, []
        todo: deque[tuple[Any, tuple[Any, ...]]] = deque([(tp, ())])
        while todo:
            tp, path = todo.popleft()
            key = _key(tp)
            if key in self._aliases:
                continue
            value, is_quoted = _alias_value(tp)
            met: list[Any] = []
            self._met = met
            is_replaced = self.replace(value) is not value or is_quoted
            self._aliases[key] = _Alias(value, is_replaced, set(map(_key, met)))
            path = (*path, get_origin(tp) or tp)
            todo.extend(
                (other, path)
                for other in met
                if path.count(get_origin(other) or other) < _MAX_DEPTH
            )
        self._met = None
        self._typevars = typevars

        is_done = False
        while not is_done:
            is_done = True
            for alias in reversed(self._aliases.values()):
                count = len(alias.reached)
                for key in tuple(alias.reached):
                    other = self._aliases.get(key)
                    if other is not None:
                        alias.reached |= other.reached
                        if other.is_replaced and not alias.is_replaced:
                            alias.is_replaced, is_done = True, False
                if len(alias.reached) != count:
                    is_done = False

    def _replace_arguments(self, tp: Any, origin: Any, is_single: bool) -> Any:
        args = get_args(tp)
        is_single = is_single and (
            is_union_origin(origin) or (origin is tuple and _is_fixed(args))
        )
        plain = tuple(self._replace_argument(arg, is_single) for arg in args)
        if all(new is old for new, old in zip(plain, args)):
            return tp
        try:
            return subscript_origin(origin, plain)
        except TypeError:  # It only allows some type arguments
            return origin

    def _replace_argument(self, arg: Any, is_single: bool) -> Any:
        if not isinstance(arg, (list, tuple)):
            return self.replace(arg, is_single)
        # The parameters in Callable[[int, str], None]
        types: Iterable[Any] = cast(Any, arg)
        plain = [self.replace(tp) for tp in types]
        if all(new is old for new, old in zip(plain, types)):
            return cast(Any, arg)
        return type(cast(Any, arg))(plain)


def plain_annotation(annotation: Any) -> Any:
    """
    What a checker gets for ``annotation``: the same, but with the plain class of the
    values for each of typingkit's own types, and the bound for each TypeVar.
    """
    return _Plain(_Scope()).replace(annotation)


def _packed(tp: Any) -> Any:
    """What is unpacked in ``*tuple[int, ...]`` or ``Unpack[...]``."""
    origin, args = get_origin(tp), get_args(tp)
    return args[0] if origin is Unpack else subscript_origin(origin, args)


def _is_fixed(args: tuple[Any, ...]) -> bool:
    """Whether a ``tuple`` with these type arguments has a fixed number of items."""
    return not any(arg is Ellipsis or is_unpacked(arg) for arg in args)


def _is_in_standard_library(cls: Any) -> bool:
    return cls.__module__.partition(".")[0] in sys.stdlib_module_names


def _is_quoted(tp: Any) -> bool:
    """Whether there is a type in ``tp`` that is a string, as in ``list["int"]``."""
    if isinstance(tp, (str, ForwardRef)):
        return True
    if isinstance(tp, (list, tuple)):  # In Callable[[...], None], or constraints
        return any(map(_is_quoted, cast(Iterable[Any], tp)))
    origin = get_origin(tp)
    if origin is Annotated:
        return _is_quoted(tp.__origin__)
    return origin is not Literal and any(map(_is_quoted, get_args(tp)))


def _evaluate(tp: Any, scope: _Scope) -> Any:
    """``tp`` with the types in it that are strings, as if it were an annotation."""
    holder: Any = SimpleNamespace(__annotations__={"tp": tp})
    module, type_params = map(dict, scope)
    return get_type_hints(holder, module, type_params, include_extras=True)["tp"]


def _module_of(obj: Any) -> Mapping[str, Any]:
    return getattr(sys.modules.get(obj.__module__), "__dict__", {})


def _by_name(typevars: Iterable[Any]) -> dict[str, Any]:
    return {typevar.__name__: typevar for typevar in typevars}


def _bound(typevar: TypeVar, scope: _Scope) -> Any:
    """The types that a TypeVar can be."""
    bound = typevar_bound(typevar)
    if not _is_quoted(bound):
        return bound
    # Those in def f[T: "..."] don't say what module they are from
    module = scope.module if typevar.__module__ == "typing" else _module_of(typevar)
    type_params = {**scope.type_params, typevar.__name__: typevar}
    return _evaluate(bound, _Scope(module, type_params))


def _alias_value(tp: Any) -> tuple[Any, bool]:
    """
    What a type alias stands for, with its type arguments, and whether that was quoted.
    Unwraps only that one.
    """
    alias = get_origin(tp) or tp
    value = alias.__value__
    is_quoted = _is_quoted(value)
    if is_quoted:
        type_params = _by_name(alias.__type_params__)
        value = _evaluate(value, _Scope(_module_of(alias), type_params))
    if alias is not tp:
        mapping, _ = _build_mapping(alias.__type_params__, get_args(tp))
        value = _substitute(value, mapping)
    return value, is_quoted


def _unwrap(tp: Any) -> Any:
    """Like ``unwrap_annotation``, but evaluates types that are strings in aliases."""
    while True:
        if isinstance(tp, _ALIAS_TYPES) or isinstance(get_origin(tp), _ALIAS_TYPES):
            tp, _ = _alias_value(tp)
        elif get_origin(tp) is Annotated:
            tp = tp.__origin__
        elif isinstance(tp, NewType):
            tp = tp.__supertype__
        else:
            return tp


@contextmanager
def _outside_constructors() -> Generator[None]:
    """
    For reading annotations while an object is made. Else ``X[N]`` in an alias would get
    the type argument of that object for ``N``.
    """
    token = _runtime_typevar_ctx.set({})
    try:
        yield
    finally:
        _runtime_typevar_ctx.reset(token)


## ── What typingkit checks ────────────────────────────────────────────────────


_INTEGER: Any = Integral  # Type checkers don't know that a bool is one too


def _is_number(value: Any) -> bool:
    """Whether ``value`` can be a size. Includes the integers of NumPy."""
    return isinstance(value, _INTEGER) and not isinstance(value, bool)


class _Size(Parsed):
    """An ``int`` that is annotated with a size, as in ``n: N``."""

    size_error: ClassVar[type[Exception]] = SizeError

    def __init__(self, typevar: TypeVar, in_signature: bool) -> None:
        super().__init__(typevar)
        # Else it is one only if the instance has that size already
        self.in_signature: bool = in_signature

    @property
    @override
    def dims(self) -> tuple[Any, ...]:
        return (self.annotation,)

    @override
    def accepts(self, value: Any) -> bool:
        return _is_number(value)

    @override
    def check(self, value: Any) -> Iterable[tuple[Any, int, int | None]]:
        return ((self.annotation, index(value), None),) if _is_number(value) else ()


# The TypeVars that may be a size, and whether the signature says so, or only an instance
type _Sizes = dict[TypeVar, bool]


class _Checked(Checked):
    """
    Also looks into containers that aren't typingkit's, and compares numbers to ``sizes``.

    Read when there is a value to check, as type aliases may contain themselves.
    """

    __slots__: tuple[str, ...] = (
        "plain",
        "sizes",
        "scope",
        "reads",
        "needed",
        "is_read",
        "inside",
        "others",
    )

    def __init__(self, annotation: Any, sizes: _Sizes, scope: _Scope) -> None:
        super().__init__(Any)
        self.annotation: Any = annotation
        self.sizes: _Sizes = sizes
        self.scope: _Scope = scope
        self.reads: _Plain = _Plain(scope)
        self.plain: Any = self.reads.replace(annotation, is_single=True)
        # Not known until the sizes are
        self.needed: bool | None = None
        self.is_read: bool = False
        # The items of a container, or its keys and values
        self.inside: tuple[_Checked, ...] = ()
        # The types in a union that aren't checked here, for the checker
        self.others: tuple[Any, ...] = ()

    @property
    @override
    def is_checkable(self) -> bool:
        if self.needed is None:
            numbers = self.reads.numbers
            self.needed = bool(self.reads.parsed) or not numbers.isdisjoint(self.sizes)
        return self.needed

    def _read(self) -> None:
        if not self.is_checkable:
            self.is_read = True
            return
        with _outside_constructors():
            annotation = _unwrap(self.annotation)
            while True:
                members: tuple[Any, ...] = ()
                if isinstance(annotation, TypeVar) and annotation not in self.sizes:
                    annotation = _bound(annotation, self.scope)
                elif is_union_origin(get_origin(annotation)):
                    args = get_args(annotation)
                    members = tuple(arg for arg in args if arg is not NoneType)
                    if len(members) != 1:
                        break
                    annotation = members[0]  # X | None is like X
                else:
                    break
                annotation = _unwrap(annotation)
            self.annotation = annotation
            self.origin: Any = get_origin(annotation)
            if members:
                self._read_union(members)
            elif isinstance(annotation, TypeVar):
                self.parsed: Parsed | None = _Size(annotation, self.sizes[annotation])
            elif not is_unpacked(annotation):
                self._read_type(annotation)
        self.is_read = True

    def _read_union(self, members: tuple[Any, ...]) -> None:
        checked = [_Checked(member, self.sizes, self.scope) for member in members]
        self.union: tuple[Checked, ...] | None = tuple(
            member for member in checked if member.is_checkable
        )
        self.others = tuple(
            member.plain for member in checked if not member.is_checkable
        )

    def _read_type(self, annotation: Any) -> None:
        args = get_args(annotation)
        if self.origin is tuple:
            if any(is_unpacked(arg) for arg in args):
                return  # Of varying length, such as tuple[int, *tuple[str, ...]]
            self.is_homogeneous: bool = not _is_fixed(args)
            # Any number of them are just numbers, as in a list
            sizes = {} if self.is_homogeneous else self.sizes
            args = args[:1] if self.is_homogeneous else args
            self.items: tuple[Checked, ...] = tuple(
                _Checked(arg, sizes, self.scope) for arg in args
            )
        elif self.origin in _COLLECTION_TYPES or self.origin in _MAPPING_TYPES:
            self.inside = tuple(_Checked(arg, {}, self.scope) for arg in args)
        else:
            self.parsed = _parse(annotation)

    @override
    def accepts(self, value: Any) -> bool:
        if not self.is_read:
            self._read()
        if self.union is not None:
            return any(member.accepts(value) for member in self.union)
        return super().accepts(value)

    @override
    def member_for(self, value: Any) -> Checked | None:
        if not self.is_read:
            self._read()
        if self.union is None:
            return self
        fitting = [
            member.member_for(value) for member in self.union if member.accepts(value)
        ]
        if len(fitting) > 1:
            # An array is Iterable too, but only its own type says what size it has
            first = [m for m in fitting if m is None or m.parsed or m.items]
            if len(first) == 1 and first[0] is not None and first[0].parsed:
                fitting = first
        if len(fitting) != 1 or (member := fitting[0]) is None:
            return None
        if member.parsed is None or isinstance(member.parsed, _Size):
            # Not only for this one, such as a number for N | float
            if any(DEFAULT_MATCHER.fits(value, other) for other in self.others):
                return None
        return member


class _TypesCall(Call):
    """
    A call of a function under ``enforce_types``.

    Numbers never set the size of an instance, as an array or container of that size may
    not be there. They last for the call, in ``method_context``.
    """

    __slots__: tuple[str, ...] = ("numbers",)

    def __init__(self, func_name: str, owner: Any) -> None:
        super().__init__(func_name, owner)
        # Those for TypeVars of the class, while the instance has no such size
        self.numbers: dict[TypeVar, int] = {}

    @override
    def check(self, value: Any, checked: Any, where: str) -> None:
        member: Any = checked.member_for(value)
        if member is None:
            return
        parsed = member.parsed
        if parsed is not None:
            if type(parsed) is _Size:
                self._check_number(value, parsed, where)
            elif self.numbers:
                self._check_after_numbers(value, parsed, where)
            else:
                self._check_parsed(value, parsed, where)
        elif member.items:
            if isinstance(value, tuple):
                self._check_tuple(cast(Any, value), member, where)
        elif member.inside and isinstance(value, member.origin):
            self._check_inside(value, member, where)

    def _check_number(self, value: Any, size: _Size, where: str) -> None:
        typevar = size.annotation
        if typevar in self.class_context or (
            size.in_signature and typevar not in self.class_typevars
        ):
            self._check_parsed(value, size, where)
        elif size.in_signature and size.accepts(value):
            number = index(value)
            expected = self.numbers.setdefault(typevar, number)
            if number != expected:
                raise SizeError(
                    f"In {self.func_name}(...), {where} [{typevar}] "
                    + f"expected {expected} (method-level binding), got {number}"
                )
            self.method_context[typevar] = number

    def _check_after_numbers(self, value: Any, parsed: Parsed, where: str) -> None:
        """Check an array or container that may bind what a number was given for."""
        self._check_parsed(value, parsed, where)
        for typevar, number in self.numbers.items():
            size = self.class_context.get(typevar, number)
            if size != number:
                # Check it again, as if the instance had the size that the number says
                self.class_context[typevar] = number
                self._check_parsed(value, parsed, where)
                self.class_context[typevar] = size  # It was for another array

    def _check_inside(self, value: Any, checked: Any, where: str) -> None:
        """Check what is in a container. Only builtin ones, as others may be lazy."""
        if checked.origin in _MAPPING_TYPES:
            if isinstance(value, dict):
                keys, values = checked.inside
                pairs: dict[Any, Any] = cast(Any, value)
                for key, item in pairs.items():
                    if keys.is_checkable:
                        self.check(key, keys, f"{where} key {key!r}")
                    if values.is_checkable:
                        self.check(item, values, f"{where} value of key {key!r}")
            return
        (items,) = checked.inside
        if isinstance(value, (set, frozenset)):
            for item in cast(Iterable[Any], value):
                self.check(item, items, f"{where} item {item!r}")
        elif isinstance(value, (list, tuple, deque, dict)):
            for position, item in enumerate(cast(Iterable[Any], value)):
                self.check(item, items, f"{where} item {position}")


## ── Functions ────────────────────────────────────────────────────────────────

_KINDS: tuple[Callable[[Any], bool], ...] = (
    inspect.iscoroutinefunction,
    inspect.isgeneratorfunction,
    inspect.isasyncgenfunction,
)


class _Types(Function):
    """What to check in the calls of a function, with the checker for its types."""

    __slots__: tuple[str, ...] = (
        "func",
        "own_signature",
        "expected",
        "var_args",
        "var_kwargs",
        "packed",
        "packed_args",
        "check",
        "refusals",
    )

    def __init__(
        self,
        func: Callable[..., Any],
        checker: Checker | str | None,
        rules: Rules | None,
    ) -> None:
        self.func: Callable[..., Any] = func
        self.own_signature: inspect.Signature | None = _own_signature(func)
        # What the checker gets, and what to call it in errors, by name
        self.expected: dict[str, tuple[Any, str]] = {}
        # The names of *args and **kwargs, if annotated, and which of those annotations
        # are for all of them together, as in *args: *tuple[int, str]
        self.var_args: str | None = None
        self.var_kwargs: str | None = None
        self.packed: set[str] = set()
        self.packed_args: Checked | None = None
        super().__init__(func)
        backend = backend_for(func, checker, rules)
        self.check: Checker | None = None
        self.refusals: tuple[type[Exception], ...] = ()
        if backend is not None:
            self.check, self.refusals = backend

    @override
    def _read(self, func: Callable[..., Any]) -> tuple[str, dict[str, Checked]]:
        # The same function that the settings are for
        defined = _defined(func)
        name: str = getattr(func, "__name__", None) or defined.__name__
        try:
            with _outside_constructors():
                return name, self._read_hints(func, defined)
        except NameError as error:
            error.add_note(f"In the annotations of {name}(...)")
            raise

    def _read_hints(self, func: Any, defined: Any) -> dict[str, Checked]:
        hints = read_annotations(defined, include_extras=True)
        if any(is_kind(func) != is_kind(defined) for is_kind in _KINDS):
            # Says what is awaited or yielded, which a wrapper such as contextmanager
            # returns in another way
            hints.pop("return", None)

        sizes: _Sizes = {}  # Filled below, once every annotation is read
        scope = _Scope(
            getattr(defined, "__globals__", {}),
            _by_name(getattr(defined, "__type_params__", ())),
        )
        checked: dict[str, _Checked] = {}
        parameters = inspect.signature(func).parameters
        for name, hint in hints.items():
            kind = parameters[name].kind if name in parameters else None
            where = f"parameter `{name}`" if name in parameters else "return value"
            sizes_here = sizes
            if kind is inspect.Parameter.VAR_POSITIONAL:
                where, self.var_args = f"parameter `*{name}`", name
            elif kind is inspect.Parameter.VAR_KEYWORD:
                where, self.var_kwargs = f"parameter `**{name}`", name
            if name in (self.var_args, self.var_kwargs):
                if is_unpacked(hint):
                    self.packed.add(name)
                    hint = _packed(hint)
                else:
                    sizes_here = {}  # Any number of them are just numbers, as in a list
            checked[name] = _Checked(hint, sizes_here, scope)
            plain = checked[name].plain
            if not (plain is Any or plain is object or isinstance(plain, TypeVarTuple)):
                self.expected[name] = plain, where
        sizes.update(_find_sizes(checked.values(), scope))
        if self.var_args in self.packed:
            self.packed_args = checked[self.var_args]
        return {name: c for name, c in checked.items() if name not in self.packed}

    @override
    def check_arguments(
        self, call: Call, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        try:
            if self.packed_args is not None:
                rest = args[len(self.positional) :]
                call.check(rest, self.packed_args, f"parameter `*{self.var_args}`")
            super().check_arguments(call, args, kwargs)
            if self.check is not None and self.expected:
                self._check_types(self.check, args, kwargs)
            return
        except Exception as error:
            refusal = error
        try:
            if self.own_signature is not None:
                try:
                    self.own_signature.bind(*args, **kwargs)
                except TypeError:
                    self.func(*args, **kwargs)  # Raises Python's own error
            raise refusal
        finally:
            # Its traceback leads back here, which would keep the arguments alive
            del refusal

    def _check_types(
        self, check: Checker, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Give the arguments to the checker, but not the defaults of others."""
        expected = self.expected
        for name, value in zip(self.positional, args):
            if name in expected:
                self._check_type(check, value, *expected[name])
        if self.var_args in expected:
            plain, where = expected[self.var_args]
            rest = args[len(self.positional) :]
            if self.var_args in self.packed:
                self._check_type(check, rest, plain, where)
            else:
                for position, value in enumerate(rest):
                    self._check_type(check, value, plain, f"{where} item {position}")
        for name, value in kwargs.items():
            if name in self.keywords:
                if name in expected:
                    self._check_type(check, value, *expected[name])
            elif self.var_kwargs in expected and self.var_kwargs not in self.packed:
                plain, _ = expected[self.var_kwargs]
                self._check_type(check, value, plain, f"parameter `{name}`")
        if self.var_kwargs in self.packed and self.var_kwargs in expected:
            named = {k: v for k, v in kwargs.items() if k not in self.keywords}
            self._check_type(check, named, *expected[self.var_kwargs])

    @override
    def check_result(self, call: Call, result: Any, checked: Checked) -> None:
        super().check_result(call, result, checked)
        if self.check is not None and "return" in self.expected:
            self._check_type(self.check, result, *self.expected["return"])

    def _check_type(self, check: Checker, value: Any, plain: Any, where: str) -> None:
        try:
            check(value, plain)
        except self.refusals as error:
            reason = str(error) or repr(error)
            raise AnnotationError(f"In {self.name}(...), {where}: {reason}") from error


def _own_signature(func: Any) -> inspect.Signature | None:
    """The arguments that ``func`` takes, not those of a function that it wraps."""
    if hasattr(func, "__signature__"):
        return None  # Says what it wants to show, which may differ
    try:
        return inspect.signature(func, follow_wrapped=False)
    except ValueError:  # Not written in Python, such as the result of functools.cache
        return None


def _find_sizes(found: Iterable[_Checked], scope: _Scope) -> _Sizes:
    """
    The TypeVars of single numbers in a signature that are a size: of an array or
    container in it, or maybe of the instance, which is only known in a call.
    """
    numbers = {typevar for checked in found for typevar in checked.reads.numbers}
    if not numbers:
        return {}
    in_signature = set[Any]()
    for checked in found:
        for parsed in checked.reads.parsed:
            if parsed.is_certain:
                for dim in parsed.dims:
                    in_signature.update(
                        (dim,)
                        if isinstance(dim, TypeVar)
                        else getattr(dim, "__parameters__", ())
                    )
    return {
        typevar: typevar in in_signature
        for typevar in numbers
        if typevar in in_signature or _unwrap(_bound(typevar, scope)) is int
    }


class _Decorator(Protocol):
    def __call__(self, func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def enforce_types(func: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def enforce_types(
    *, checker: Checker | str | None = UNSET, rules: Rules | None = None
) -> _Decorator: ...
def enforce_types(
    func: Callable[..., Any] | None = None,
    /,
    *,
    checker: Checker | str | None = UNSET,
    rules: Rules | None = None,
) -> Any:
    """
    Decorator that checks the arguments and the result of a function against its
    annotations:

        @enforce_types
        def zeros(n: N, name: str) -> SizedList[N, int]:
            return SizedList([0] * n)

        zeros(3, "a")  # Passes, and the result has to have 3 items
        zeros(3, 4)  # AnnotationError: `name` should be a str

    - Sizes with the same TypeVar have to be equal, in arrays, ``Sized`` containers and
      dataclasses, also inside of a ``list``, ``tuple``, ``dict``, ``set``, ``frozenset``
      or ``deque``
    - ``n: N`` has to be the size ``N``, if an array or container in the signature has
      that size, or one has set it for the instance before
    - Sizes of the TypeVars of a class are kept for each instance
    - Everything else is given to a checker, except defaults
    - Checks nothing while ``RuntimeOptions`` has ``validate=False``

    ``checker`` is ``"builtin"``, ``"beartype"``, ``"typeguard"``, a function that takes
    a value and a type, its name as ``"package.module:function"``, or None to check only
    typingkit's own types. ``rules`` say what the checker accepts. What isn't given comes
    from ``typingkit.checkers.configure``, or from ``pyproject.toml``.
    """

    def decorate(func: Callable[P, R], /) -> Callable[P, R]:
        if isinstance(func, type):
            raise TypeError(
                f"enforce_types can't check a class, got {func.__name__!r}."
                + " Decorate its methods instead"
            )
        return with_checks(func, lambda f: _Types(f, checker, rules), _TypesCall)

    return decorate if func is None else decorate(func)

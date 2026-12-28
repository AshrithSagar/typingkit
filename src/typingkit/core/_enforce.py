"""
Enforce types
=======
Checks every annotation of a function. ``typingkit.core._binding`` checks typingkit's own
types and binds their sizes, and a checker from ``typingkit.checkers`` checks the rest.
"""
# src/typingkit/core/_enforce.py

# pyright: reportPrivateUsage = false

import inspect
from collections import deque
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from numbers import Integral
from operator import index
from types import NoneType
from typing import (
    Any,
    ClassVar,
    ParamSpec,
    Protocol,
    TypeVarTuple,
    cast,
    get_args,
    get_origin,
    overload,
    override,
)

from typing_extensions import TypeVar

from typingkit._compat import is_union_origin
from typingkit.checkers._rules import Checker, Rules
from typingkit.checkers._settings import UNSET, _defined, backend_for
from typingkit.core._binding import (
    Call,
    Checked,
    Function,
    Parsed,
    _Container,
    _parse,
    with_checks,
)
from typingkit.core._matching import (
    _COLLECTION_TYPES,
    _MAPPING_TYPES,
    DEFAULT_MATCHER,
)
from typingkit.core._plain import (
    PlainTypes,
    Scope,
    by_name,
    is_fixed_tuple,
    packed,
    resolved_bound,
    unwrap_quoted,
)
from typingkit.core._validators import SizeError
from typingkit.core.generics import (
    _runtime_typevar_ctx,
    is_unpacked,
    read_annotations,
    unwrap_annotation,
)

__all__ = [
    "AnnotationError",
    "enforce_types",
]

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


class AnnotationError(TypeError):
    """
    Raised when a value doesn't fit the annotation of a parameter or result. The error of
    the checker that refused it is the ``__cause__``.
    """


## ── What typingkit checks ────────────────────────────────────────────────────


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
        "others_of_items",
    )

    def __init__(self, annotation: Any, sizes: _Sizes, scope: Scope) -> None:
        super().__init__(Any)
        self.annotation: Any = annotation
        self.sizes: _Sizes = sizes
        self.scope: Scope = scope
        self.reads: PlainTypes = PlainTypes(scope)
        self.plain: Any = self.reads.replace(annotation, is_single=True)
        # Not known until the sizes are
        self.needed: bool | None = None
        self.is_read: bool = False
        # The items of a container, or its keys and values
        self.inside: tuple[_Checked, ...] = ()
        # The types in a union that aren't checked here, for the checker. Apart are those
        # about the items of something, such as Iterable[float]
        self.others: tuple[Any, ...] = ()
        self.others_of_items: tuple[Any, ...] = ()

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
            annotation = unwrap_quoted(self.annotation, self.scope)
            while True:
                members: tuple[Any, ...] = ()
                if isinstance(annotation, TypeVar) and annotation not in self.sizes:
                    annotation = resolved_bound(annotation, self.scope)
                elif is_union_origin(get_origin(annotation)):
                    args = get_args(annotation)
                    members = tuple(arg for arg in args if arg is not NoneType)
                    if len(members) != 1:
                        break
                    annotation = members[0]  # X | None is like X
                else:
                    break
                annotation = unwrap_quoted(annotation, self.scope)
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
        checked = [
            _Checked(member, self.sizes, self.scope)
            for member in self._without_unions(members)
        ]
        self.union: tuple[Checked, ...] | None = tuple(
            member for member in checked if member.is_checkable
        )
        others = [member.plain for member in checked if not member.is_checkable]
        self.others = tuple(tp for tp in others if not _is_about_items(tp))
        self.others_of_items = tuple(tp for tp in others if _is_about_items(tp))

    def _without_unions(self, members: Iterable[Any]) -> Iterable[Any]:
        """``members``, with those of the unions that aliases and TypeVars stand for."""
        todo, seen = deque(members), list[Any]()
        while todo:
            member = todo.popleft()
            if member is NoneType or any(member is other for other in seen):
                continue
            seen.append(member)
            tp = unwrap_quoted(member, self.scope)
            if isinstance(tp, TypeVar) and tp not in self.sizes:
                tp = unwrap_quoted(resolved_bound(tp, self.scope), self.scope)
            if is_union_origin(get_origin(tp)):
                todo.extendleft(reversed(get_args(tp)))
            else:
                yield member

    def _read_type(self, annotation: Any) -> None:
        args = get_args(annotation)
        if self.origin is tuple:
            if any(is_unpacked(arg) for arg in args):
                return  # Of varying length, such as tuple[int, *tuple[str, ...]]
            self.is_homogeneous: bool = not is_fixed_tuple(args)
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
        # The latter for what can be seen as one, such as a dict for a SizedFrozenDict
        return super().accepts(value) or (
            self.parsed is not None and DEFAULT_MATCHER.fits(value, self.plain)
        )

    @override
    def member_for(self, value: Any) -> Checked | None:
        """
        What to check ``value`` against: the one type in a union that can be meant.

        None if it fits several, or one without sizes. If it fits none, one that it was
        likely meant for, to say what is wrong.
        """
        if not self.is_read:
            self._read()
        if self.union is None:
            return self
        fitting: list[Any] = [member for member in self.union if member.accepts(value)]
        if not fitting:
            return None
        others = self.others
        if any(member.is_array for member in fitting):
            # It can be iterated over too, but its own type says more about its shape
            fitting = [member for member in fitting if not member.inside]
        else:
            others += self.others_of_items
        if any(DEFAULT_MATCHER.fits(value, other) for other in others):
            return None
        if len(fitting) == 1:
            return cast(Checked, fitting[0])
        able = [member for member in fitting if member.may_fit(value)]
        if able:
            return cast(Checked, able[0]) if len(able) == 1 else None
        return cast(Checked, max(fitting, key=lambda member: member.parsed is not None))

    @property
    def is_array(self) -> bool:
        return self.parsed is not None and not isinstance(
            self.parsed, (_Container, _Size)
        )

    def may_fit(self, value: Any) -> bool:
        """
        Whether ``value`` fits by itself, whatever the sizes of other values. True if
        that can't be told.
        """
        if not self.is_checkable or value is None:
            return DEFAULT_MATCHER.fits(value, self.plain)
        if not self.is_read:
            self._read()
        if self.union is not None:
            others = self.others + self.others_of_items
            return any(cast(Any, m).may_fit(value) for m in self.union) or any(
                DEFAULT_MATCHER.fits(value, other) for other in others
            )
        if self.parsed is not None:
            if not self.accepts(value):
                return False
            try:
                deque(self.parsed.check(value), 0)  # It may check while giving sizes
            except Exception:  # Any that says what is wrong
                return False
            return True
        items: tuple[Any, ...] = self.items
        if items:
            if not isinstance(value, tuple):
                return False
            values: tuple[Any, ...] = cast(Any, value)
            if self.is_homogeneous:
                return all(map(items[0].may_fit, values))
            return len(values) == len(items) and all(
                item.may_fit(each) for item, each in zip(items, values)
            )
        inside: Any = self.inside
        if inside and isinstance(value, _BUILTIN_CONTAINERS):
            if not isinstance(value, self.origin):
                return False
            contents: Any = cast(Any, value)
            if self.origin not in _MAPPING_TYPES:
                return all(map(inside[0].may_fit, contents))
            keys, items_of_keys = inside
            return all(map(keys.may_fit, contents)) and all(
                map(items_of_keys.may_fit, contents.values())
            )
        return DEFAULT_MATCHER.fits(value, self.plain)


# Others may be lazy, or used up by iterating
_BUILTIN_CONTAINERS = (list, tuple, set, frozenset, deque, dict)


def _is_about_items(tp: Any) -> bool:
    """Whether ``tp`` says of what type the items of a collection are."""
    tp = unwrap_annotation(tp)
    return (
        get_origin(tp) in _COLLECTION_TYPES or get_origin(tp) in _MAPPING_TYPES
    ) and any(arg is not Any and arg is not object for arg in get_args(tp))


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
        scope = Scope(
            getattr(defined, "__globals__", {}),
            by_name(getattr(defined, "__type_params__", ())),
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
                    hint = packed(hint)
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


def _find_sizes(found: Iterable[_Checked], scope: Scope) -> _Sizes:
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
        if typevar in in_signature
        or unwrap_quoted(resolved_bound(typevar, scope), scope) is int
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

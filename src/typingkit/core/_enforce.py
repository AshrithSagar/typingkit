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
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from numbers import Integral
from operator import index
from types import NoneType
from typing import (
    Any,
    ClassVar,
    NamedTuple,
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
from typingkit.checkers._backends import Known
from typingkit.checkers._rules import Checker, Rules
from typingkit.checkers._settings import (
    UNSET,
    backend_for,
    check_arguments,
    defined_function,
)
from typingkit.core._binding import (
    Call,
    Checked,
    Function,
    Parsed,
    _Container,
    _parse,
    with_checks,
)
from typingkit.core._dimexpr import computed_constraint, is_computed
from typingkit.core._matching import (
    _COLLECTION_TYPES,
    _MAPPING_TYPES,
    DEFAULT_MATCHER,
)
from typingkit.core._names import NamesAround
from typingkit.core._plain import (
    PlainTypes,
    Scope,
    by_name,
    is_fixed_tuple,
    packed,
    resolved_bound,
    unwrap_quoted,
)
from typingkit.core._validators import SizeError, is_length_allowed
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


class _Annotations:
    """
    The annotations of a function. Equal ones share a ``_Checked``, also those inside of
    others, so a type alias that contains itself leads back to the same few.
    """

    def __init__(self, scope: Scope) -> None:
        self.scope: Scope = scope
        # Filled once every annotation is known
        self.sizes: _Sizes = {}
        self._known: dict[tuple[Any, bool], _Checked] = {}

    def checked(self, annotation: Any, is_single: bool) -> "_Checked":
        """
        ``is_single`` says that it is for one value. Any number of them, as in a list,
        are just numbers, so they have no sizes.
        """
        key = annotation, is_single
        try:
            known = self._known.get(key)
        except TypeError:  # Not hashable
            return _Checked(annotation, self, is_single)
        if known is None:
            # Another thread may have added it meanwhile
            known = self._known.setdefault(key, _Checked(annotation, self, is_single))
        return known


class _Checked(Checked):
    """
    Also looks into containers that aren't typingkit's, and compares numbers to sizes.

    Read when there is a value to check, as type aliases may contain themselves.
    """

    __slots__: tuple[str, ...] = (
        "plain",
        "annotations",
        "is_single",
        "sizes",
        "scope",
        "reads",
        "needed",
        "is_read",
        "inside",
        "others",
        "others_of_items",
    )

    def __init__(
        self, annotation: Any, annotations: _Annotations, is_single: bool
    ) -> None:
        super().__init__(Any)
        self.annotation: Any = annotation
        self.annotations: _Annotations = annotations
        self.is_single: bool = is_single
        self.sizes: _Sizes = annotations.sizes if is_single else {}
        self.scope: Scope = annotations.scope
        self.reads: PlainTypes = PlainTypes(self.scope)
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

    def read(self) -> None:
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
        checked = dict.fromkeys(  # Each once, as aliases may stand for the same type
            self.annotations.checked(member, self.is_single)
            for member in self._without_unions(members)
        )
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
                yield tp

    def _read_type(self, annotation: Any) -> None:
        args = get_args(annotation)
        if self.origin is tuple:
            if any(is_unpacked(arg) for arg in args):
                return  # Of varying length, such as tuple[int, *tuple[str, ...]]
            self.is_homogeneous: bool = not is_fixed_tuple(args)
            # Any number of them are just numbers, as in a list
            is_single = self.is_single and not self.is_homogeneous
            args = args[:1] if self.is_homogeneous else args
            self.items: tuple[Checked, ...] = tuple(
                self.annotations.checked(arg, is_single) for arg in args
            )
        elif self.origin in _COLLECTION_TYPES or self.origin in _MAPPING_TYPES:
            self.inside = tuple(self.annotations.checked(arg, False) for arg in args)
        else:
            self.parsed = _parse(annotation)

    @override
    def accepts(self, value: Any) -> bool:
        if not self.is_read:
            self.read()
        # The latter for what can be seen as one, such as a dict for a SizedFrozenDict
        return super().accepts(value) or (
            self.parsed is not None and DEFAULT_MATCHER.fits(value, self.plain)
        )

    @property
    def is_array(self) -> bool:
        return self.parsed is not None and not isinstance(
            self.parsed, (_Container, _Size)
        )

    def members_of(self, value: Any) -> list[Any]:
        """The types with sizes in a union that ``value`` is of, whatever is in it."""
        members: list[Any] = [m for m in self.union or () if m.accepts(value)]
        if any(member.is_array for member in members):
            # It can be iterated over too, but its own type says more about its shape
            return [member for member in members if not member.inside]
        return members

    def fits_another(self, value: Any, members: list[Any]) -> bool:
        """Whether ``value``, which is of ``members``, fits a type without sizes."""
        others = self.others
        if not any(member.is_array for member in members):
            others += self.others_of_items
        return any(DEFAULT_MATCHER.fits(value, other) for other in others)

    def is_of_other_length(self, value: Any) -> bool:
        """Whether this is a ``tuple`` with another number of items than ``value``."""
        items = self.items
        return bool(items) and not self.is_homogeneous and len(value) != len(items)

    def contents(self, value: Any) -> "list[tuple[Any, _Checked]] | None":
        """What is in ``value``, with the types for it. None if that isn't looked at."""
        items: Any = self.items
        if items:
            if not isinstance(value, tuple):
                return None
            values: tuple[Any, ...] = cast(Any, value)
            if self.is_homogeneous:
                return [(item, items[0]) for item in values]
            return list(zip(values, items))
        inside: Any = self.inside
        if not (
            inside
            and isinstance(value, _BUILTIN_CONTAINERS)
            and isinstance(value, self.origin)
        ):
            return None
        contents: Any = cast(Any, value)
        if self.origin not in _MAPPING_TYPES:
            return [(item, inside[0]) for item in contents]
        keys, values_of_keys = inside
        return [
            *((key, keys) for key in contents),
            *((item, values_of_keys) for item in contents.values()),
        ]


# Others may be lazy, or used up by iterating
_BUILTIN_CONTAINERS = (list, tuple, set, frozenset, deque, dict)


def _is_about_items(tp: Any) -> bool:
    """Whether ``tp`` says of what type the items of a collection are."""
    tp = unwrap_annotation(tp)
    return (
        get_origin(tp) in _COLLECTION_TYPES or get_origin(tp) in _MAPPING_TYPES
    ) and any(arg is not Any and arg is not object for arg in get_args(tp))


class _Look(NamedTuple):
    """What a value is for a type, by itself. There is none if checking it raises."""

    fits: bool
    """False if something is of another type, which checking it ignores."""
    sizes: dict[TypeVar, int] = {}
    computed: tuple[tuple[Any, int], ...] = ()
    """The sizes that depend on TypeVars without one in ``sizes``."""


_FITS, _IGNORED = _Look(True), _Look(False)


def _look_at_parsed(value: Any, checked: _Checked, parsed: Parsed) -> _Look | None:
    try:
        found = list(parsed.check(value))  # It may check while giving sizes
    except RecursionError:
        raise
    except Exception:  # Any that says what is wrong
        return None
    if not checked.accepts(value):
        return _IGNORED
    if isinstance(parsed, _Size) and not parsed.in_signature:
        return _FITS
    sizes, computed = dict[TypeVar, int](), list[tuple[Any, int]]()
    for dim, size, _ in found:
        if isinstance(dim, TypeVar):
            if sizes.setdefault(dim, size) != size:
                return None
        elif is_computed(dim):
            computed.append((dim, size))
    look = _Look(True, sizes, tuple(computed))
    return _joined([look]) if computed else look


def _joined(looks: Iterable[_Look | None]) -> _Look | None:
    """What a value is, given what is in it. None if the sizes don't fit together."""
    fits, sizes, computed = True, dict[TypeVar, int](), dict[tuple[Any, int], None]()
    for look in looks:
        if look is None:
            return None
        fits = fits and look.fits
        for typevar, size in look.sizes.items():
            if sizes.setdefault(typevar, size) != size:
                return None
        computed.update(dict.fromkeys(look.computed))
    unknown: list[tuple[Any, int]] = []
    for dim, size in computed:
        if not sizes.keys() >= set(dim.__parameters__):
            unknown.append((dim, size))
            continue
        constraint = computed_constraint(dim, sizes)
        if constraint is not None and not is_length_allowed(size, constraint):
            return None
    return _Look(fits, sizes, tuple(unknown))


class _TypesCall(Call):
    """
    A call of a function under ``enforce_types``.

    Numbers never set the size of an instance, as an array or container of that size may
    not be there. They last for the call, in ``method_context``.
    """

    __slots__: tuple[str, ...] = ("numbers", "looks")

    def __init__(self, func_name: str, owner: Any, defined_in: tuple[str, str]) -> None:
        super().__init__(func_name, owner, defined_in)
        # Those for TypeVars of the class, while the instance has no such size
        self.numbers: dict[TypeVar, int] = {}
        # What values are for types, by the id of the value, which is kept with it so
        # that no other gets the same. Else types that contain themselves would look at
        # the same contents again and again
        self.looks: dict[tuple[_Checked, int], tuple[Any, _Look | None]] = {}

    def look(self, value: Any, checked: Any) -> _Look | None:
        """
        What ``value`` is for ``checked`` by itself, whatever the sizes of other values.
        None if ``check`` raises for it. Has to go the same ways as that.
        """
        key = checked, id(value)
        known = self.looks.get(key)
        if known is not None:
            return known[1]
        if not checked.is_read:
            checked.read()
        look: _Look | None
        if value is None or not checked.is_checkable:
            look = _FITS if DEFAULT_MATCHER.fits(value, checked.plain) else _IGNORED
        elif checked.union is not None:
            look = self._look_at_union(value, checked)
        elif checked.parsed is not None:
            look = _look_at_parsed(value, checked, checked.parsed)
        else:
            contents = checked.contents(value)
            if contents is None:
                look = _FITS if DEFAULT_MATCHER.fits(value, checked.plain) else _IGNORED
            elif checked.is_of_other_length(value):
                look = None
            else:
                look = _joined([self.look(item, tp) for item, tp in contents])
        self.looks[key] = value, look
        return look

    def _look_at_union(self, value: Any, checked: _Checked) -> _Look | None:
        members = checked.members_of(value)
        if checked.fits_another(value, members):
            return _FITS
        looks = [self.look(value, member) for member in members]
        fitting = [look for look in looks if look is not None and look.fits]
        if fitting:
            return fitting[0] if len(fitting) == 1 else _FITS
        if None in looks:
            return None
        return looks[0] if len(looks) == 1 else _IGNORED

    def _member_for(self, value: Any, checked: _Checked) -> _Checked | None:
        """
        What to check ``value`` against: the one type in a union that can be meant.

        None if it fits several, or one without sizes. If it fits none, one that raises,
        or None if that is up to the checker.
        """
        members = checked.members_of(value)
        if not members or checked.fits_another(value, members):
            return None
        if len(members) == 1:
            return cast(_Checked, members[0])
        looks = [(member, self.look(value, member)) for member in members]
        fitting = [member for member, look in looks if look is not None and look.fits]
        if fitting:
            return cast(_Checked, fitting[0]) if len(fitting) == 1 else None
        refusing: list[Any] = [member for member, look in looks if look is None]
        # An array or container says more about what is wrong
        return max(refusing, key=lambda m: m.parsed is not None) if refusing else None

    @override
    def check(self, value: Any, checked: Any, where: str) -> None:
        if not checked.is_read:
            checked.read()
        member: Any = checked
        if checked.union is not None:
            member = self._member_for(value, checked)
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
        if self.limits and typevar in self.class_typevars and size.accepts(value):
            self.check_limits(typevar, index(value), where, SizeError)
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
                    + f"expected {expected} ({self.own_level}-level binding), got {number}"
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
        "names",
        "own_signature",
        "expected",
        "var_args",
        "var_kwargs",
        "packed",
        "packed_args",
        "check",
        "refusals",
        "by_position",
    )

    def __init__(
        self,
        func: Callable[..., Any],
        checker: Checker | str | None,
        rules: Rules | None,
        names: dict[str, Any] | None = None,
    ) -> None:
        self.func: Callable[..., Any] = func
        # Those around it, for annotations that are strings
        self.names: dict[str, Any] = names or {}
        # What the checker gets, and what to call it in errors, by name
        self.expected: dict[str, tuple[Any, str, Known]] = {}
        # The names of *args and **kwargs, if annotated, and which of those annotations
        # are for all of them together, as in *args: *tuple[int, str]
        self.var_args: str | None = None
        self.var_kwargs: str | None = None
        self.packed: set[str] = set()
        self.packed_args: Checked | None = None
        super().__init__(func)
        # After that, which says more if a name in an annotation is missing
        self.own_signature: inspect.Signature | None = _own_signature(func)
        backend = backend_for(func, checker, rules)
        self.check: Checker | None = None
        self.refusals: tuple[type[Exception], ...] = ()
        if backend is not None:
            self.check, self.refusals = backend
        # For calls without anything about sizes, see ``check_simple``
        self.is_simple: bool = (
            not self.parameters
            and self.extra_args is None
            and self.extra_kwargs is None
            and self.packed_args is None
            and (self.result is None or not self.result.is_checkable)
        )
        self.by_position: tuple[tuple[Any, str, Known] | None, ...] = tuple(
            map(self.expected.get, self.positional)
        )

    @override
    def _read(self, func: Callable[..., Any]) -> tuple[str, dict[str, Checked]]:
        # The same function that the settings are for
        defined = defined_function(func)
        name: str = getattr(func, "__name__", None) or defined.__name__
        try:
            with _outside_constructors():
                return name, self._read_hints(func, defined)
        except NameError as error:
            error.add_note(f"In the annotations of {name}(...)")
            if error.name:
                error.add_note(_how_to_define(error.name))
            raise

    def _read_hints(self, func: Any, defined: Any) -> dict[str, Checked]:
        # Its own type parameters hide other names, which the first ones of 3.12 forget
        type_params = by_name(getattr(defined, "__type_params__", ()))
        names = {**self.names, **type_params}
        hints = read_annotations(defined, include_extras=True, names=names)
        if any(is_kind(func) != is_kind(defined) for is_kind in _KINDS):
            # Says what is awaited or yielded, which a wrapper such as contextmanager
            # returns in another way
            hints.pop("return", None)

        annotations = _Annotations(
            Scope(
                {**getattr(defined, "__globals__", {}), **self.names},
                type_params,
            )
        )
        checked: dict[str, _Checked] = {}
        parameters = inspect.signature(func).parameters
        for name, hint in hints.items():
            kind = parameters[name].kind if name in parameters else None
            where = f"parameter `{name}`" if name in parameters else "return value"
            is_single = True
            if kind is inspect.Parameter.VAR_POSITIONAL:
                where, self.var_args = f"parameter `*{name}`", name
            elif kind is inspect.Parameter.VAR_KEYWORD:
                where, self.var_kwargs = f"parameter `**{name}`", name
            if name in (self.var_args, self.var_kwargs):
                if is_unpacked(hint):
                    self.packed.add(name)
                    hint = packed(hint)
                else:
                    is_single = False
            checked[name] = annotations.checked(hint, is_single)
            plain = checked[name].plain
            if not (plain is Any or plain is object or isinstance(plain, TypeVarTuple)):
                self.expected[name] = plain, where, Known(plain)
        annotations.sizes.update(_find_sizes(checked.values(), annotations.scope))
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
            cast(_TypesCall, call).looks.clear()  # The function may change the values
            return
        except Exception as error:
            refusal = error
        try:
            self._raise(refusal, args, kwargs)
        finally:
            # Its traceback leads back here, which would keep the arguments alive
            del refusal

    @override
    def check_simple(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        check = self.check
        if check is None or not self.expected:
            return
        try:
            if kwargs or self.packed or len(args) > len(self.by_position):
                self._check_types(check, args, kwargs)
                return
            for value, expected in zip(args, self.by_position):
                if expected is not None and value not in expected[2]:
                    self._check_type(check, value, *expected)
            return
        except Exception as error:
            refusal = error
        try:
            self._raise(refusal, args, kwargs)
        finally:
            del refusal

    @override
    def check_simple_result(self, result: Any) -> None:
        expected = self.expected.get("return")
        if self.check is not None and expected is not None:
            if result not in expected[2]:
                self._check_type(self.check, result, *expected)

    def _raise(
        self, refusal: Exception, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Raise ``refusal``, or Python's own error if the arguments don't match."""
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
            plain, where, known = expected[self.var_args]
            rest = args[len(self.positional) :]
            if self.var_args in self.packed:
                self._check_type(check, rest, plain, where, known)
            else:
                for position, value in enumerate(rest):
                    self._check_type(
                        check, value, plain, f"{where} item {position}", known
                    )
        for name, value in kwargs.items():
            if name in self.keywords:
                if name in expected:
                    self._check_type(check, value, *expected[name])
            elif self.var_kwargs in expected and self.var_kwargs not in self.packed:
                plain, _, known = expected[self.var_kwargs]
                self._check_type(check, value, plain, f"parameter `{name}`", known)
        if self.var_kwargs in self.packed and self.var_kwargs in expected:
            named = {k: v for k, v in kwargs.items() if k not in self.keywords}
            self._check_type(check, named, *expected[self.var_kwargs])

    @override
    def check_result(self, call: Call, result: Any, checked: Checked) -> None:
        if checked.is_checkable:
            super().check_result(call, result, checked)
        self.check_simple_result(result)

    def _check_type(
        self, check: Checker, value: Any, plain: Any, where: str, known: Known
    ) -> None:
        if value in known:
            return
        try:
            check(value, plain)
        except self.refusals as error:
            reason = str(error) or repr(error)
            raise AnnotationError(f"In {self.name}(...), {where}: {reason}") from error
        known.add(check, value, plain)


def _how_to_define(name: str, when: str = "the function is first called") -> str:
    """What to do about a name in an annotation that isn't defined."""
    lazily = ", or with a lazy import" if sys.version_info >= (3, 15) else ""
    return (
        f"{name!r} has to exist when {when}. If it is imported"
        + f" under `if TYPE_CHECKING`, import it outside of that{lazily}"
    )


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
    func: Callable[..., Any] = UNSET,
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
    from ``typingkit.checkers.configure``, ``typingkit.toml`` or ``pyproject.toml``.
    """

    def decorate(func: Callable[P, R], /) -> Callable[P, R]:
        if isinstance(func, type):
            raise TypeError(
                f"enforce_types can't check a class, got {func.__name__!r}."
                + " Decorate its methods instead"
            )
        target: Any = func  # Type checkers only expect what is allowed
        if isinstance(target, (property, staticmethod, classmethod)):
            name = type(cast(Any, target)).__name__
            raise TypeError(f"Put enforce_types below @{name}, not above it")
        if not callable(target):
            raise TypeError(
                f"enforce_types takes a function, got {target!r}."
                + " Did you mean enforce_types(checker=...)?"
            )
        check_arguments(checker, rules)
        names = NamesAround(defined_function(func))

        def read(func: Callable[..., Any], args: tuple[Any, ...]) -> _Types:
            return _Types(func, checker, rules, names.get(args))

        return with_checks(func, read, _TypesCall)

    return decorate if func is UNSET else decorate(func)

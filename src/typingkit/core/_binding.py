"""
Binding of sizes
=======
Reads the annotations of a function, and binds the sizes in them when it is called.

What has sizes is a ``Parsed``. The containers are read here, and other modules register
a reader for their own types, such as ``typingkit.numpy`` for arrays.
"""
# src/typingkit/core/_binding.py

# pyright: reportPrivateUsage = false

import importlib
import inspect
import sys
import weakref
from abc import ABC, abstractmethod
from collections.abc import (
    Callable,
    Container,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextvars import Token
from dataclasses import fields
from functools import lru_cache, wraps
from threading import RLock
from typing import Any, ClassVar, ParamSpec, cast, get_args, get_origin, override

from typing_extensions import NoDefault, TypeVar

from typingkit._compat import is_union_origin
from typingkit.core._dimexpr import computed_constraint, is_computed
from typingkit.core._matching import _LOOKED_INTO, check_is_type
from typingkit.core._options import RuntimeOptions
from typingkit.core._sizes import (
    SizesOfBase,
    class_sizes,
    default_sizes,
    method_sizes,
    sizes_given_by,
    sizes_of_class,
)
from typingkit.core._validators import (
    LengthConstraint,
    LengthError,
    SizeError,
    describe_lengths,
    is_length_allowed,
)
from typingkit.core.dataclass import CheckedDataclass, _checked_fields, _hints_of
from typingkit.core.generics import (
    RuntimeGeneric,
    _substitute,
    describes,
    get_runtime_args,
    is_being_made,
    is_specialised,
    is_unpacked,
    made_with_alias,
    mapping_from_alias,
    read_annotations,
    typevar_bound,
    union_members,
    unwrap_annotation,
)

# Class-level bindings by ``id`` of the instance, since instances may be unhashable
_instance_bindings: "dict[int, _InstanceSizes]" = {}

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


_BASE_OPTIONS = RuntimeOptions()


## ── Annotations with sizes ───────────────────────────────────────────────────


class Parsed(ABC):
    """An annotation that typingkit checks itself, such as an array or a container."""

    size_error: ClassVar[type[Exception]]
    """What to raise if a size isn't the one that its TypeVar is bound to."""

    is_certain: bool = True
    """Whether ``dims`` are sizes for sure, rather than for what looks like a shape."""

    def __init__(self, annotation: Any) -> None:
        self.annotation: Any = annotation
        self.origin: Any = get_origin(annotation)

    typevars: Sequence[tuple[int, TypeVar]] = ()
    """The dimensions that are a TypeVar, for ``shape_if_right``."""

    def shape_if_right(self, value: Any) -> tuple[int, ...] | None:
        """
        The shape of ``value``, if ``check`` accepts it and only gives the sizes of
        ``typevars``. None if that isn't known quickly.
        """
        return None

    @property
    @abstractmethod
    def dims(self) -> tuple[Any, ...]:
        """The sizes in the annotation, evaluated as far as they can be without a value."""

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is of this type, whatever its sizes. To pick from a union."""
        return describes(self.origin, value)

    @abstractmethod
    def check(self, value: Any) -> Iterable[tuple[Any, int, int | None]]:
        """
        Raise if ``value`` is wrong by itself. Else give its sizes, to compare with those
        of other values: what the annotation says, the actual size, and the index of the
        dimension if it has several.

        There are none for something else than this type, which is up to type checkers.
        """


type Reader = Callable[[Any], Parsed | None]

# By name, so that reloading a module replaces its reader
_readers: dict[tuple[str, str], Reader] = {}


def register_reader(reader: Reader) -> None:
    """
    Have ``reader`` called with each annotation that isn't a container. It returns None
    for those that it doesn't know.
    """
    function: Any = reader
    _readers[function.__module__, function.__qualname__] = reader


def _parse(annotation: Any) -> Parsed | None:
    if _is_container(annotation):
        return _Container(annotation)
    parsed = _ask_readers(annotation)
    if parsed is None and _is_numpy_array(annotation):
        # Nothing has imported this yet, which registers the reader for arrays
        importlib.import_module("typingkit.numpy")
        parsed = _ask_readers(annotation)
    return parsed


def _ask_readers(annotation: Any) -> Parsed | None:
    # A list, as another thread may register one meanwhile, also without the GIL
    for reader in list(_readers.values()):
        if (parsed := reader(annotation)) is not None:
            return parsed
    return None


def _is_numpy_array(annotation: Any) -> bool:
    """Whether ``annotation`` is ``np.ndarray[...]``, without importing NumPy."""
    ndarray = getattr(sys.modules.get("numpy"), "ndarray", None)
    return ndarray is not None and is_specialised(annotation, ndarray)


def _is_container(annotation: Any) -> bool:
    """Whether ``annotation`` is a ``Sized`` container or dataclass."""
    origin = get_origin(annotation)
    return (
        isinstance(origin, type)
        and issubclass(origin, RuntimeGeneric)
        and (
            origin._runtime_view_of_ is not None or issubclass(origin, CheckedDataclass)
        )
    )


class _Container(Parsed):
    """A ``Sized`` container or dataclass."""

    size_error: ClassVar[type[Exception]] = SizeError

    # Not made when reading the annotation either, see ``dims``
    annotation_without_defaults: Any = None

    @property
    @override
    def dims(self) -> tuple[Any, ...]:
        # Not when reading the annotation, as the fields of a dataclass may refer to
        # names defined later
        return _container_dims(self.annotation)

    @override
    def check(self, value: Any) -> Iterable[tuple[Any, int, int | None]]:
        try:
            view = self.origin.__runtime_generic_view__(value)
        except TypeError:
            return ()
        options = view.__runtime_generic_options__()
        if not options.validate:
            return ()
        if self.annotation_without_defaults is None:
            self.annotation_without_defaults = _without_defaults(self.annotation)
        view.__runtime_generic_validate__(self.annotation_without_defaults)
        if not getattr(options, "validate_length", True):
            return ()
        sizes = view.__runtime_generic_sizes__(self.annotation)
        return ((dim, size, None) for dim, size in sizes)


def _without_defaults(annotation: Any) -> Any:
    """
    ``annotation`` with what its TypeVars can be, in place of those with a default. That
    is for a type without type arguments, but in a function they can be anything.
    """
    limits: dict[Any, Any] = {}
    for typevar in getattr(annotation, "__parameters__", ()):
        default = getattr(typevar, "__default__", NoDefault)
        if not isinstance(typevar, TypeVar) or default is NoDefault or default is Any:
            continue
        try:
            limits[typevar] = typevar_bound(typevar)
            check_is_type(limits[typevar])
        except (TypeError, NameError):  # In quotes, or defined later
            limits[typevar] = Any
    return _substitute(annotation, limits) if limits else annotation


def _container_dims(annotation: Any) -> tuple[Any, ...]:
    """The type arguments of a container or dataclass that are sizes."""
    if not is_specialised(annotation, CheckedDataclass):
        return (unwrap_annotation(get_runtime_args(annotation)[0]),)
    origin: Any = get_origin(annotation)
    return _arguments_for(annotation, _size_typevars(origin))


def _arguments_for(annotation: Any, typevars: set[TypeVar]) -> tuple[Any, ...]:
    """The type arguments that ``annotation`` has for those ``typevars`` of its class."""
    arguments = mapping_from_alias(annotation, get_origin(annotation))
    return tuple(unwrap_annotation(a) for t, a in arguments.items() if t in typevars)


def _size_typevars(cls: Any) -> set[TypeVar]:
    """The TypeVars of a dataclass that are a size in one of its fields."""
    # Dataclasses may contain each other, or themselves with other type arguments. So
    # go over all of them until nothing is added.
    found: dict[Any, set[TypeVar]] = {cls: set()}
    before, count = 0, 1
    while count != before:
        before = count
        for owner, sizes in tuple(found.items()):
            for member in _field_members(owner):
                if is_specialised(member, CheckedDataclass):
                    inner = found.setdefault(get_origin(member), set())
                    dims = _arguments_for(member, inner)
                else:
                    parsed = _parse(member)
                    dims = parsed.dims if parsed is not None else ()
                sizes.update(dim for dim in dims if isinstance(dim, TypeVar))
        count = sum(1 + len(sizes) for sizes in found.values())
    return found[cls]


def _field_members(cls: Any) -> Iterable[Any]:
    """The annotations of the fields that may have sizes, each type in a union apart."""
    if cls._checks_every_field_:
        yield from _types_with_sizes(_hints_of(cls)[f.name] for f in fields(cls))
        return
    for _, field in _checked_fields(cls):
        field = unwrap_annotation(field)
        if is_union_origin(get_origin(field)):
            yield from union_members(field)
        else:
            yield field


def _types_with_sizes(annotations: Iterable[Any]) -> Iterable[Any]:
    """The types in ``annotations`` that may have sizes, also those inside of others."""
    todo, seen = list(annotations), list[Any]()
    while todo:
        tp = todo.pop()
        if any(tp is other for other in seen):  # Aliases may contain themselves
            continue
        seen.append(tp)
        tp = unwrap_annotation(tp)
        origin = get_origin(tp)
        if is_union_origin(origin) or origin in _LOOKED_INTO:
            todo.extend(get_args(tp))
        elif origin is not None:
            yield tp


@lru_cache(maxsize=1024)
def has_sizes(cls: type) -> bool:
    """Whether a dataclass has TypeVars that are the size of something in it."""
    return bool(_size_typevars(cls))


## ── Functions ────────────────────────────────────────────────────────────────


class Checked:
    """A parameter or return value to check, with what its annotation says."""

    __slots__: tuple[str, ...] = (
        "annotation",
        "union",
        "origin",
        "parsed",
        "items",
        "is_homogeneous",
    )

    def __init__(self, annotation: Any) -> None:
        annotation = unwrap_annotation(annotation)
        members: list[Any] = []
        if is_union_origin(get_origin(annotation)):
            members = union_members(annotation)
            if len(members) == 1:  # X | None is like X, as None is never checked
                annotation = members[0]
        self.annotation: Any = annotation
        self.origin: Any = get_origin(annotation)
        # If it is an array or container
        self.parsed: Parsed | None = None
        # Those of a tuple, if any can be checked. One for all of them if homogeneous
        self.items: tuple[Checked, ...] = ()
        self.is_homogeneous: bool = False
        if not is_unpacked(annotation):
            if self.origin is tuple:
                self._set_items(get_args(annotation))
            else:
                self.parsed = _parse(annotation)
        # The types in a union that can be checked
        self.union: tuple[Checked, ...] | None = None
        if len(members) > 1:
            checked = [Checked(member) for member in members]
            self.union = tuple(member for member in checked if member.is_checkable)

    def _set_items(self, args: tuple[Any, ...]) -> None:
        if any(is_unpacked(arg) for arg in args):
            return  # Of varying length, such as tuple[int, *tuple[str, ...]]
        self.is_homogeneous = len(args) == 2 and args[1] is Ellipsis
        items = tuple(
            Checked(arg) for arg in (args[:1] if self.is_homogeneous else args)
        )
        if any(item.is_checkable for item in items):
            self.items = items

    @property
    def is_checkable(self) -> bool:
        return self.parsed is not None or bool(self.items) or bool(self.union)

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is of this type, whatever its sizes."""
        if self.parsed is not None:
            return self.parsed.accepts(value)
        return describes(self.origin, value)

    def member_for(self, value: Any) -> "Checked | None":
        """What to check ``value`` against: the one type in a union that it is of."""
        if self.union is None:
            return self
        fitting = [member for member in self.union if member.accepts(value)]
        return fitting[0] if len(fitting) == 1 else None


class Function:
    """What to check in the calls of a function, read from its annotations once."""

    __slots__: tuple[str, ...] = (
        "name",
        "defined_in",
        "is_method",
        "positional",
        "keywords",
        "parameters",
        "extra_args",
        "extra_kwargs",
        "result",
        "is_simple",
    )

    is_simple: bool
    """Whether nothing in the signature is about sizes."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self.is_simple = False
        self.name: str
        hints: dict[str, Checked]
        self.name, hints = self._read(func)
        # The module, and the name of the class there, if it is a method
        path: str = getattr(func, "__qualname__", "")
        self.defined_in: tuple[str, str] = (
            # With exec, functions may have none, but classes say this
            getattr(func, "__module__", None) or "builtins",
            path.rpartition(".")[0],
        )
        parameters = inspect.signature(func).parameters.values()
        self.positional: tuple[str, ...] = tuple(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        # The first argument is the instance if it isn't annotated
        first = self.positional[0] if self.positional else None
        self.is_method: bool = first == "self" or (
            first is not None and first not in hints
        )
        self.keywords: frozenset[str] = frozenset(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
        # By name, with the default, and what to call it in errors. The default of a
        # required one is None: the call itself raises the usual error if it is missing.
        self.parameters: dict[str, tuple[Checked, Any, str]] = {}
        # Those of *args and **kwargs describe each of them
        self.extra_args: tuple[str, Checked] | None = None
        self.extra_kwargs: Checked | None = None
        for p in parameters:
            if p.name not in hints:
                continue
            checked = hints[p.name]
            if not checked.is_checkable:
                continue
            if p.kind is p.VAR_POSITIONAL:
                self.extra_args = p.name, checked
            elif p.kind is p.VAR_KEYWORD:
                self.extra_kwargs = checked
            else:
                default = None if p.default is p.empty else p.default
                self.parameters[p.name] = checked, default, f"parameter `{p.name}`"
        self.result: Checked | None = hints.get("return")

    def _read(self, func: Callable[..., Any]) -> tuple[str, dict[str, Checked]]:
        """The name of ``func``, and what its annotations say."""
        hints = read_annotations(func, include_extras=True)
        name: str = cast(Any, func).__name__
        return name, {key: Checked(hint) for key, hint in hints.items()}

    def check_arguments(
        self, call: "Call", args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Check the sizes of the arguments. Extend this to check more after those."""
        arguments = dict(zip(self.positional, args))
        extra_kwargs = kwargs.keys() - self.keywords if kwargs else ()
        for name, value in kwargs.items():
            if name not in extra_kwargs:
                arguments[name] = value
        for name, (checked, default, where) in self.parameters.items():
            call.check(arguments.get(name, default), checked, where)
        if self.extra_args is not None:
            name, checked = self.extra_args
            for index, value in enumerate(args[len(self.positional) :]):
                call.check(value, checked, f"parameter `*{name}` item {index}")
        if self.extra_kwargs is not None:
            for name, value in kwargs.items():
                if name in extra_kwargs:
                    call.check(value, self.extra_kwargs, f"parameter `{name}`")
        call.check_computed()

    def check_simple(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        """Check the arguments if nothing is about sizes, for which no ``Call`` is needed."""

    def check_simple_result(self, result: Any) -> None:
        """The same for the result."""

    def check_result(self, call: "Call", result: Any, checked: Checked) -> None:
        """Check the sizes of the result. Extend this to check more after those."""
        call.check(result, checked, "return value")
        call.check_computed()


class Call:
    """One call of a checked function, and the sizes bound in it."""

    __slots__: tuple[str, ...] = (
        "func_name",
        "own_level",
        "class_typevars",
        "class_context",
        "instance_sizes",
        "keys",
        "limits",
        "lock",
        "method_context",
        "computed",
        "tokens",
    )

    def __init__(self, func_name: str, owner: Any, defined_in: tuple[str, str]) -> None:
        self.func_name: str = func_name
        # What sizes that aren't of an instance are for, in errors
        self.own_level: str = "method"
        cls = cast(Any, type(owner))
        # Those of the class that the method is from, which ``owner`` may only extend
        keys = _keys_of_class(cls, defined_in)
        self.class_typevars: Container[Any] = keys
        # What the instance keeps, and the same by those TypeVars
        self.instance_sizes: dict[Any, int] = {}
        # What it may be, for sizes that aren't known yet
        self.keys: Mapping[TypeVar, Any] = keys
        self.limits: Mapping[Any, LengthConstraint] = {}
        self.lock: RLock | None = None
        if keys:
            known = _sizes_of_instance(owner)
            self.instance_sizes, self.lock = known.sizes, known.lock
            self.limits = known.limits
        self.class_context: MutableMapping[TypeVar, int] = (
            self.instance_sizes
            if keys is sizes_of_class(cls).keys[cls]
            else SizesOfBase(self.instance_sizes, keys)
        )
        self.method_context: dict[TypeVar, int] = {}
        # Sizes to check when every TypeVar is bound: where they are, the index of the
        # dimension, the annotated size, the actual one, and the error to raise
        self.computed: list[tuple[str, int | None, Any, int, type[Exception]]] = []
        self.tokens: tuple[Token[Any], Token[Any]] | None = None

    def __enter__(self) -> None:
        """Put the sizes into effect, for arrays made while the function runs."""
        self.tokens = (
            method_sizes.set(self.method_context),
            class_sizes.set(self.class_context),
        )

    def __exit__(self, *_: object) -> None:
        if self.tokens is not None:
            method_sizes.reset(self.tokens[0])
            class_sizes.reset(self.tokens[1])

    def run(self, check: Callable[..., None], *args: Any) -> None:
        """Run ``check``. If it fails, undo what it bound to the instance."""
        if self.lock is None:
            check(*args)
            return
        # Another thread that uses the instance must not see sizes that are undone, nor
        # lose its own by that
        with self.lock:
            before = self.instance_sizes.copy()
            try:
                check(*args)
            except BaseException:
                self.instance_sizes.clear()
                self.instance_sizes.update(before)
                raise

    def check(self, value: Any, checked: Checked, where: str) -> None:
        """Check ``value`` against its annotation, and bind the TypeVars in that."""
        member = checked if checked.union is None else checked.member_for(value)
        if member is None:
            return
        if member.parsed is not None:
            self._check_parsed(value, member.parsed, where)
        elif member.items and isinstance(value, tuple):
            items: tuple[Any, ...] = cast(Any, value)
            self._check_tuple(items, member, where)

    def _check_tuple(
        self, value: tuple[Any, ...], checked: Checked, where: str
    ) -> None:
        if checked.is_homogeneous:
            for index, item in enumerate(value):
                self.check(item, checked.items[0], f"{where} item {index}")
            return
        if len(value) != len(checked.items):
            raise LengthError(
                f"In {self.func_name}(...), {where}: "
                + f"expected {len(checked.items)} items, got {len(value)}"
            )
        for index, (item, checked_item) in enumerate(zip(value, checked.items)):
            if checked_item.is_checkable:
                self.check(item, checked_item, f"{where} item {index}")

    def _check_parsed(self, value: Any, parsed: Parsed, where: str) -> None:
        """Check ``value`` by itself, then its sizes against those of the call."""
        shape = parsed.shape_if_right(value)
        if shape is not None and not self.limits:
            for position, dim in parsed.typevars:
                context = (
                    self.class_context
                    if dim in self.class_typevars
                    else self.method_context
                )
                size = shape[position]
                if context.setdefault(dim, size) != size:
                    break  # Goes on below, which says what is wrong
            else:
                return
        try:
            sizes = parsed.check(value)
        except Exception as error:
            error.add_note(f"In {self.func_name}(...), {where}")
            raise
        for dim, size, index in sizes:
            if isinstance(dim, TypeVar):
                # Bind it to the size, or compare that to the size it has already
                is_class_level = dim in self.class_typevars
                if is_class_level and self.limits:
                    where_in_value = _describe(where, index)
                    self.check_limits(dim, size, where_in_value, parsed.size_error)
                context = self.class_context if is_class_level else self.method_context
                expected = context.setdefault(dim, size)
                if size != expected:
                    level = "class" if is_class_level else self.own_level
                    raise parsed.size_error(
                        f"In {self.func_name}(...), {_describe(where, index)} [{dim}] "
                        + f"expected {expected} ({level}-level binding), got {size}"
                    )
            elif is_computed(dim):
                self.computed.append((where, index, dim, size, parsed.size_error))

    def check_limits(
        self, typevar: Any, size: int, where: str, error: type[Exception]
    ) -> None:
        """Compare ``size`` to those that the instance may have, if it has none yet."""
        allowed = self.limits.get(self.keys[typevar])
        if (
            allowed is not None
            and typevar not in self.class_context
            and not is_length_allowed(size, allowed)
        ):
            raise error(
                f"In {self.func_name}(...), {where} [{typevar}] "
                + f"expected {describe_lengths(allowed)}, got {size}"
            )

    def check_computed(self) -> None:
        """Check the sizes that are computed from others, once those are bound."""
        for where, index, dim, actual, size_error in self.computed:
            sizes = {**self.class_context, **self.method_context}
            constraint = computed_constraint(dim, sizes)
            if constraint is not None and not is_length_allowed(actual, constraint):
                raise size_error(
                    f"In {self.func_name}(...), {_describe(where, index)} "
                    + f"expected {describe_lengths(constraint)}, got {actual}"
                )
        self.computed.clear()


def _describe(where: str, index: int | None) -> str:
    return where if index is None else f"{where} dimension {index}"


@lru_cache(maxsize=1024)
def _keys_of_class(cls: type, defined_in: tuple[str, str]) -> Mapping[TypeVar, Any]:
    """
    The TypeVars of the class that a method is defined in, with their keys in the sizes of
    an instance of ``cls``. Those of ``cls`` if it isn't known, as for a function that was
    made into a method later.
    """
    keys = sizes_of_class(cls).keys
    for base in cls.__mro__:
        if (base.__module__, base.__qualname__) == defined_in:
            return keys.get(base, {})
    return keys[cls]


class _InstanceSizes:
    """The sizes of an instance by the keys of ``sizes_of_class``."""

    __slots__: tuple[str, ...] = (
        "ref",
        "sizes",
        "limits",
        "lock",
        "source",
        "may_have_defaults",
        "_given",
    )

    def __init__(self) -> None:
        self.ref: weakref.ref[Any] | None = None
        self.sizes: dict[Any, int] = {}
        # Those that aren't known yet, but can't be anything
        self.limits: dict[Any, LengthConstraint] = {}
        self.lock: RLock | None = None
        # What the instance was made with, and what that says
        self.source: Any = None
        self.may_have_defaults: bool = False
        self._given: Mapping[Any, LengthConstraint] = {}

    def read(self, instance: Any) -> None:
        """
        Find out what sizes the instance was made with. Python only says so once its
        ``__init__`` is done, which may have called methods before.
        """
        cls = cast(Any, type(instance))
        source = _alias_of(instance)
        # Without type arguments, only this may still be found out
        self.may_have_defaults = source is None and bool(default_sizes(cls))
        if source is None:
            source = cls if _has_defaults(cls) else _UNKNOWN
        if source is self.source:
            return
        given = dict(sizes_of_class(cls).given)
        if source is cls:
            given.update(default_sizes(cls))
        elif source is not _UNKNOWN:
            given.update(sizes_given_by(source, cls))
        for key in self._given.keys() - given.keys():
            self.sizes.pop(key, None)  # From a default that doesn't count after all
        self.limits = given
        for key, allowed in given.items():
            low, high = allowed[0] if allowed else (0, None)
            if low == high and allowed is not None and len(allowed) == 1:
                self.sizes[key] = low
            elif not is_length_allowed(self.sizes.get(key, low), allowed):
                del self.sizes[key]
        self.source, self._given = source, given


_UNKNOWN: Any = object()


def _has_defaults(cls: Any) -> bool:
    """Whether an instance that says no type arguments has the defaults, for sure."""
    return (
        bool(default_sizes(cls))
        and not is_being_made(cls)
        and issubclass(cls, RuntimeGeneric)  # Last, as type checkers narrow it
    )


def _alias_of(instance: Any) -> Any:
    """The alias that made ``instance``, such as ``Model[int]``. None if there is none."""
    try:
        # Not with getattr, as the class may have a ``__getattr__`` of its own
        attributes = object.__getattribute__(instance, "__dict__")
    except AttributeError:
        return None
    return attributes.get("__orig_class__")


def _sizes_of_instance(instance: Any) -> _InstanceSizes:
    """
    Get or create the class-level TypeVar bindings of an instance, and their lock.

    They are dropped when the instance is, so a new object that reuses its ``id``
    starts afresh. Without weak reference support (``__slots__`` classes that don't
    list ``__weakref__``), bindings can't be tracked and last for one call only. That
    needs no lock.
    """
    key = id(instance)
    known = _instance_bindings.get(key)
    if known is None:

        def release(ref: weakref.ref[Any]) -> None:
            entry = _instance_bindings.get(key)
            if entry is not None and entry.ref is ref:
                _instance_bindings.pop(key)

        known = _InstanceSizes()
        try:
            known.ref = weakref.ref(instance, release)
        except TypeError:
            known.read(instance)
            return known
        known.lock = RLock()
        known = _instance_bindings.setdefault(key, known)
    source = _alias_of(instance) or _UNKNOWN
    if known.source is source and not known.may_have_defaults:
        return known  # Nothing new, as in most calls
    if known.lock is not None:
        with known.lock:
            known.read(instance)
    return known


def _check_made(instance: Any, alias: Any) -> None:
    """Compare the sizes that ``__init__`` has set to those that ``alias`` says."""
    known = _instance_bindings.get(id(instance))
    if known is None or known.ref is None or known.ref() is not instance:
        return
    for key, allowed in sizes_given_by(alias, cast(Any, type(instance))).items():
        size = known.sizes.get(key)
        if size is not None and not is_length_allowed(size, allowed):
            typevar = key if isinstance(key, TypeVar) else key[1]
            assert allowed is not None
            raise SizeError(
                f"In {alias}(...), [{typevar}] "
                + f"expected {describe_lengths(allowed)}, got {size}"
            )


made_with_alias.append(_check_made)


def with_checks(
    func: Callable[P, R],
    read: Callable[[Callable[..., Any], tuple[Any, ...]], Function] | None = None,
    call_type: type[Call] = Call,
) -> Callable[P, R]:
    """
    Wrap ``func``, so that calls are checked by what ``read`` makes of it and the
    arguments of the first call, each with a ``call_type``. Nothing is checked while ``RuntimeOptions`` has ``validate=False``.
    """

    checks: Function | None = None

    def start(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Call, Function]:
        """Check the arguments of a call."""
        # Read on the first call, as annotations may refer to names defined later
        nonlocal checks
        if checks is None:
            checks = Function(func) if read is None else read(func, args)
        owner = args[0] if checks.is_method and args else None
        call = call_type(checks.name, owner, checks.defined_in)
        call.run(checks.check_arguments, call, args, kwargs)
        return call, checks

    if inspect.iscoroutinefunction(func):
        # Its body runs, and returns, only when awaited. So check it all then.
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if not RuntimeOptions.resolve(_BASE_OPTIONS).validate:
                return await func(*args, **kwargs)
            call, checks = start(args, kwargs)
            with call:
                result = await func(*args, **kwargs)
            if checks.result is not None:
                call.run(checks.check_result, call, result, checks.result)
            return result

        return cast(Callable[P, R], async_wrapper)

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        if not RuntimeOptions.resolve(_BASE_OPTIONS).validate:
            return func(*args, **kwargs)
        if (
            checks is not None
            and checks.is_simple
            # The function may make arrays, to which sizes around it must not apply, but
            # those of the instance do
            and not method_sizes.get()
            and not class_sizes.get()
            and not (
                checks.is_method
                and args
                and _keys_of_class(cast(Any, type(args[0])), checks.defined_in)
            )
        ):
            checks.check_simple(args, kwargs)
            result = func(*args, **kwargs)
            checks.check_simple_result(result)
            return result
        call, known_checks = start(args, kwargs)
        with call:
            result = func(*args, **kwargs)
        if known_checks.result is not None:
            call.run(known_checks.check_result, call, result, known_checks.result)
        return result

    return wrapper

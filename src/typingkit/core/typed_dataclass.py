"""
TypedDataclass
=======
Dataclasses that check the type of each field.
"""
# src/typingkit/core/typed_dataclass.py

# pyright: reportPrivateUsage = false

import inspect
import sys
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import MISSING, Field, FrozenInstanceError, fields, is_dataclass
from functools import lru_cache, update_wrapper
from types import GenericAlias
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
    override,
)

from typing_extensions import TypeVar, TypeVarTuple

from typingkit._compat import is_union_origin
from typingkit._environment import IS_DISABLED
from typingkit.checkers._backends import Known
from typingkit.checkers._rules import Checker, Rules
from typingkit.checkers._settings import UNSET, backend_for, check_arguments
from typingkit.core._binding import (
    AnnotationError,
    Annotations,
    Call,
    Checked,
    find_sizes,
    outside_constructors,
)
from typingkit.core._dims import Size, sizes_by_argument
from typingkit.core._enforce import _how_to_define
from typingkit.core._parsed import has_sizes
from typingkit.core._plain import Scope, by_name
from typingkit.core._quick import (
    Init,
    QuickFields,
    quick_fields,
    quick_init,
    quick_value,
)
from typingkit.core.dataclass import (
    CheckedDataclass,
    _checked_fields,
    _hashed_or_not,
    _hints_of,
    final_fields,
)
from typingkit.core.generics import (
    _runtime_typevar_ctx,
    alias_info,
    made_with_alias,
    mapping_from_alias,
    remember_alias,
    remember_checked,
    union_members,
    unwrap_annotation,
)

__all__ = [
    "TypedDataclass",
]

# So that a class without type parameters can extend it without any
Ts = TypeVarTuple("Ts", default=Unpack[tuple[()]])

# Whether the fields of an instance are being checked, so others are inside of it
_is_inside: ContextVar[bool] = ContextVar("_is_inside", default=False)


class TypedDataclass(CheckedDataclass[Unpack[Ts]]):
    """
    Base for dataclasses that check each field against its annotation:

        @dataclass(frozen=True)
        class Pair(TypedDataclass[T]):
            left: T
            right: T

        Pair[int](1, 2)    # Passes
        Pair[int](1, "a")  # AnnotationError: `right` should be an int

    - Fields are checked as ``enforce_types`` checks arguments. So sizes with the same
      TypeVar have to be equal, also inside of a ``list`` or ``dict``, and defaults may
      have another type
    - Without type arguments, as in ``Pair(1, "a")``, a TypeVar can be anything within its
      bound
    - A field that is set later is checked too, but its sizes aren't compared to those of
      other fields. Changes inside of a value, such as ``pair.left.append``, aren't seen
    - A ``__post_init__`` has to call ``super().__post_init__()``

    ``class Pair(TypedDataclass[T], checker="beartype", rules=Rules(...))`` chooses what
    checks the types that aren't typingkit's, as for ``enforce_types``. Classes that extend
    it have the same, unless they choose again.
    """

    _checker_: Any = UNSET
    _rules_: Rules | None = None

    def __init_subclass__(
        cls,
        checker: Checker | str | None = UNSET,
        rules: Rules | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        check_arguments(checker, rules)
        if checker is not UNSET:
            # A function would become a method
            cls._checker_ = staticmethod(checker) if callable(checker) else checker
        if rules is not None:
            cls._rules_ = rules

    @override
    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        if _is_inside.get() and self._is_checked_for(alias):
            return  # Else each new part of a chain would check all of it
        read = _hashed_or_not(_read_fields, type(self), alias)
        if self._check_fields(read):
            _make_alias_quick(type(self), alias, read)

    def _is_checked_for(self, alias: Any) -> bool:
        """Whether creating this has checked all that ``alias`` says."""
        return vars(self).get("__orig_class__") == alias or all(
            arg is Any or isinstance(arg, TypeVar) for arg in get_args(alias)
        )

    @override
    def __post_init__(self, *args: Any) -> None:
        if IS_DISABLED:
            return
        accept = _read_fields(cast(Any, type(self))).quick.accept
        if accept is None or not accept(self):
            super().__post_init__(*args)

    @override
    def _check_own(self) -> None:
        cls = cast(Any, type(self))
        read = _read_fields(cls)
        if self._check_fields(read):
            _make_init_quick(cls, read)

    def _check_fields(self, read: "_Read") -> bool:
        """Returns whether code was written for them by this."""
        accept = read.quick.accept
        if accept is not None and accept(self):
            return False
        self._check_slowly(read)
        return read.quick.count()

    def _check_slowly(self, read: "_Read") -> None:
        if read.check is not None:
            self._check_types(read, read.check)
        if not (read.with_sizes or read.has_more_sizes):
            return
        token = _is_inside.set(True)
        try:
            super()._check(read.with_sizes, read.has_more_sizes)
            if read.has_more_sizes:
                self._bind(read)
            if read.quick.accept is not None:
                for name, checked, *_ in read.fields:
                    if checked.parsed is not None:
                        checked.parsed.learn(getattr(self, name, None))
        finally:
            _is_inside.reset(token)

    def _bind(self, read: "_Read") -> Mapping[Any, Size]:
        """Check the sizes in all fields, also those inside of others. Returns them."""
        call = self._new_call()
        for name, checked, _, _, _ in read.fields:
            value = getattr(self, name, MISSING)
            if value is not MISSING and checked.is_checkable:
                call.check(value, checked, f"field `{name}`")
        call.check_computed()
        return call.method_context

    def _check_types(self, read: "_Read", check: Checker) -> None:
        for name, _, plain, default, known in read.fields:
            value = getattr(self, name, MISSING)
            if value is not MISSING:  # As it isn't in __init__, and not set yet
                self._check_type(read, check, name, value, plain, default, known)

    def _check_type(
        self,
        read: "_Read",
        check: Checker,
        name: str,
        value: Any,
        plain: Any,
        default: Any,
        known: Known,
    ) -> None:
        if value is default or _is_anything(plain) or value in known:
            return
        try:
            check(value, plain)
        except read.refusals as error:
            reason = str(error) or repr(error)
            raise AnnotationError(
                f"In {type(self).__name__}(...), field `{name}`: {reason}"
            ) from error
        known.add(check, value, plain)

    # Type checkers would allow any attribute to be set
    if not TYPE_CHECKING:
        if not IS_DISABLED:

            def __setattr__(self, name: str, value: Any) -> None:
                is_set = _setters(type(self)).get(name)
                # While __init__ runs, __post_init__ is still to come, which checks all
                if is_set is not None and is_set(self, name):
                    self._check_change(name, value)
                super().__setattr__(name, value)

    def _check_change(self, name: str, value: Any) -> None:
        """
        Check a new value for a field by itself. Sizes aren't compared to other fields, as
        those may be about to change too.
        """
        alias = vars(self).get("__orig_class__")
        read: _Read = (
            _read_fields(cast(Any, type(self)))
            if alias is None
            else _hashed_or_not(_read_fields, type(self), alias)
        )
        if name in read.finals:
            self._check_final(name)
        quick = read.changes[name]
        if quick.accept is not None and quick.accept(value):
            return
        options = self.__runtime_generic_options__()
        if not (options.validate and getattr(options, "validate_mutation", True)):
            return
        for field_name, checked, plain, default, known in read.fields:
            if field_name == name:
                if read.check is not None:
                    self._check_type(
                        read, read.check, name, value, plain, default, known
                    )
                if checked.is_checkable:
                    call = self._new_call()
                    call.check(value, checked, f"field `{name}`")
                    call.check_computed()
        quick.count()

    def _check_final(self, name: str) -> None:
        """Refuse to set a field again."""
        options = self.__runtime_generic_options__()
        if not (options.validate and getattr(options, "validate_mutation", True)):
            return
        is_slot = inspect.ismemberdescriptor(getattr(type(self), name, None))
        if (_has_slot_value if is_slot else _has_value)(self, name):
            raise FrozenInstanceError(
                f"Can't set field `{name}` of {type(self).__name__} again, as it is Final"
            )

    def _new_call(self) -> Call:
        call = Call(type(self).__name__, None, ("", ""))
        call.own_level = "field"
        return call

    @override
    def __runtime_generic_sizes__(
        self, alias: GenericAlias
    ) -> Iterable[tuple[Any, Size]]:
        cls = cast(Any, type(self))
        if not has_sizes(cls):
            return
        sizes = self._bind(_read_fields(cls))
        for typevar, annotation in mapping_from_alias(alias, cls).items():
            if typevar in sizes:
                yield from sizes_by_argument(annotation, sizes[typevar])


type _IsSet = Callable[[Any, str], bool]


@lru_cache(maxsize=1024)
def _setters(cls: Any) -> dict[str, _IsSet]:
    """
    How to know that a new value for a field is not the one that ``__init__`` sets: if it
    has one already, or isn't set there at all.
    """
    if not is_dataclass(cls):
        return {}
    return {
        field.name: _always
        if not field.init
        else _has_slot_value
        if inspect.ismemberdescriptor(getattr(cls, field.name, None))
        else _has_value
        for field in fields(cls)
    }


def _always(_: Any, __: str) -> bool:
    return True


def _has_value(instance: Any, name: str) -> bool:
    return name in vars(instance)


def _has_slot_value(instance: Any, name: str) -> bool:
    return hasattr(instance, name)


class _Read(NamedTuple):
    """What to check in the fields of a class."""

    with_sizes: tuple[tuple[str, Any], ...]
    """The fields that ``CheckedDataclass`` checks."""
    has_more_sizes: bool
    """Whether others have sizes too, such as numbers, or arrays in a list."""
    fields: tuple[tuple[str, Checked, Any, Any, Known], ...]
    """The name of each field, its annotation, what the checker gets, and the default,
    and what the checker has accepted."""
    check: Checker | None
    refusals: tuple[type[Exception], ...]
    quick: QuickFields
    changes: dict[str, QuickFields]
    """For a new value of each field."""
    finals: frozenset[str]


@lru_cache(maxsize=256)
def _read_fields(cls: Any, alias: Any = None) -> _Read:
    """
    Read the annotations of ``cls``. TypeVars are replaced by what ``alias`` binds them to,
    as for ``_checked_fields``.
    """
    try:
        with_sizes = _hashed_or_not(_checked_fields, cls, alias)
        hints = _hints_of(cls, alias, include_extras=True)
        scope = Scope(
            getattr(sys.modules.get(cls.__module__), "__dict__", {}),
            by_name(getattr(cls, "__type_params__", ())),
        )
        with outside_constructors():
            annotations = Annotations(scope)
            read = tuple(
                (
                    field.name,
                    checked := annotations.checked(hints[field.name], True),
                    checked.plain,
                    field.default,
                    Known(checked.plain),
                )
                for field in fields(cls)
            )
            annotations.sizes.update(find_sizes([c for _, c, *_ in read], scope))
    except NameError as error:
        error.add_note(f"In the fields of {cls.__name__}")
        if error.name:
            error.add_note(_how_to_define(error.name, "an instance is first made"))
        raise
    # The settings are for the module of the function
    attributes: dict[str, Any] = dict(cast(Any, vars(cls)))
    init = attributes.get("__init__", cls)
    backend = backend_for(init, cls._checker_, cls._rules_)
    check, refusals = (None, ()) if backend is None else backend
    direct = {name for name, hint in with_sizes if not _is_choice(hint)}
    has_more_sizes = any(c.is_checkable and name not in direct for name, c, *_ in read)
    is_known = check is None or hasattr(check, "fits_by_type")
    fits = getattr(check, "fits_by_type", None)
    to_check = tuple(
        (name, checked, None if check is None or _is_anything(plain) else known)
        for name, checked, plain, _, known in read
        if check is not None or checked.is_checkable
    )
    quick = QuickFields(to_check if is_known else (), fits, quick_fields)
    changes = {
        name: QuickFields(
            tuple(field for field in to_check if field[0] == name),
            fits,
            quick_value if is_known else _write_nothing,
        )
        for name, *_ in read
    }
    finals = final_fields(cls)
    return _Read(
        with_sizes, has_more_sizes, read, check, refusals, quick, changes, finals
    )


def _write_nothing(*_: object) -> None:
    """For a checker that doesn't say which types it accepts."""


def _is_anything(plain: Any) -> bool:
    return plain is Any or plain is object


def _is_choice(annotation: Any) -> bool:
    """Whether it has several types, apart from None."""
    annotation = unwrap_annotation(annotation)
    return (
        is_union_origin(get_origin(annotation)) and len(union_members(annotation)) > 1
    )


# ── __init__ ──────────────────────────────────────────────────────────────────


def _make_init_quick(cls: Any, read: _Read) -> None:
    """
    Replace the ``__init__`` that ``@dataclass`` has made by one that does the same, but
    faster. It still calls that one if anything isn't right, or isn't as usual.
    """
    init = _read_init(cls)
    if init is None:
        return
    quick: Any = None
    if (
        read.quick.accept is not None
        and init.post_init is TypedDataclass.__post_init__
        and all(field.init for field in fields(cls))
    ):
        quick = quick_init(init, read.quick.fields, read.quick.fits)
    if quick is None:
        quick = quick_init(init, None, None)
    elif not init.factories:  # These may need the type arguments
        vars(quick)[_CHECKS_ALL] = True
    type.__setattr__(cls, "__init__", update_wrapper(quick, init.function))


_CHECKS_ALL = "_checks_all_fields_"


def _make_alias_quick(cls: Any, alias: Any, read: _Read) -> None:
    """
    Let ``alias``, such as ``Pair[int]``, make instances with less around it, if nothing in
    the class could tell the difference.
    """
    info = alias_info(alias)
    base = cast(Any, CheckedDataclass)
    accept = read.quick.accept
    if (
        accept is None
        or info.origin is not cls
        or _CHECKS_ALL not in vars(cls.__init__)
        or cls.__new__ is not object.__new__
        or cls.__runtime_generic_post_init__ is not base.__runtime_generic_post_init__
        or _checked_fields(cls)  # They get their type arguments from the alias
    ):
        return

    def make(alias: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        instance = cls(*args, **kwargs)
        if accept(instance):
            remember_checked(instance, alias)
            for hook in made_with_alias:
                hook(instance, alias)
        else:
            remember_alias(instance, alias)
            token = _runtime_typevar_ctx.set(info.mapping)
            try:
                instance.__runtime_generic_post_init__(alias)
            finally:
                _runtime_typevar_ctx.reset(token)
        return instance

    info.quick_make = make


def _read_init(cls: Any) -> Init | None:
    """None if it isn't from ``@dataclass``, or if setting the fields does more."""
    attributes: dict[str, Any] = dict(cast(Any, vars(cls)))
    function = attributes.get("__init__")
    code = getattr(function, "__code__", None)
    if code is None or not code.co_qualname.startswith("__create_fn__."):
        return None  # Written by hand, or changed by another decorator
    count = code.co_argcount + code.co_kwonlyargcount
    own, *names = code.co_varnames[:count]
    members: dict[str, Field[Any]] = cls.__dataclass_fields__
    real = {field.name: field for field in fields(cls)}
    if (
        own != "self"
        or not all(name in members and name.isascii() for name in names)
        or cls.__getattribute__ is not object.__getattribute__
        or not (cls.__dataclass_params__.frozen or _sets_as_usual(cls))
    ):
        return None
    slots: set[bool] = set()
    for name, field in real.items():
        attribute = inspect.getattr_static(cls, name, None)
        is_slot = inspect.ismemberdescriptor(attribute)
        if not is_slot and hasattr(cast(Any, type(attribute)), "__set__"):
            return None  # Such as a property
        if not field.init:
            if field.default_factory is not MISSING or field.default is not MISSING:
                return None  # Which may be set too
            continue
        slots.add(is_slot)
    signature = inspect.signature(cast(Any, function)).parameters
    return Init(
        cls,
        function,
        tuple(names),
        code.co_argcount - 1,
        {
            name: (signature[name].default, cast(Any, members[name].default_factory))
            for name in names
            if members[name].default_factory is not MISSING
        },
        real.keys() & set(names),
        True not in slots,
        cls.__post_init__,
        tuple(name for name in members if name in names and name not in real),
    )


def _sets_as_usual(cls: Any) -> bool:
    """Whether nothing else has a say when an attribute is set."""
    having = [base for base in cls.__mro__ if "__setattr__" in vars(base)]
    return having == [TypedDataclass, object]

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
from dataclasses import MISSING, fields, is_dataclass
from functools import lru_cache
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
from typingkit.core._quick import QuickFields
from typingkit.core.dataclass import (
    CheckedDataclass,
    _checked_fields,
    _hashed_or_not,
    _hints_of,
)
from typingkit.core.generics import (
    mapping_from_alias,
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
        self._check_fields(_hashed_or_not(_read_fields, type(self), alias))

    def _is_checked_for(self, alias: Any) -> bool:
        """Whether creating this has checked all that ``alias`` says."""
        return vars(self).get("__orig_class__") == alias or all(
            arg is Any or isinstance(arg, TypeVar) for arg in get_args(alias)
        )

    @override
    def _check_own(self) -> None:
        self._check_fields(_read_fields(cast(Any, type(self))))

    def _check_fields(self, read: "_Read") -> None:
        accept = read.quick.accept
        if accept is not None and accept(self):
            return
        self._check_slowly(read)
        read.quick.count()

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

    if not TYPE_CHECKING:  # Else type checkers would allow any attribute to be set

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
        options = self.__runtime_generic_options__()
        if not (options.validate and getattr(options, "validate_mutation", True)):
            return
        alias = vars(self).get("__orig_class__")
        read: _Read = _hashed_or_not(_read_fields, type(self), alias)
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


@lru_cache(maxsize=256)
def _read_fields(cls: Any, alias: Any = None) -> _Read:
    """
    Read the annotations of ``cls``. TypeVars are replaced by what ``alias`` binds them to,
    as for ``_checked_fields``.
    """
    try:
        with_sizes = _hashed_or_not(_checked_fields, cls, alias)
        hints = _hints_of(cls, alias)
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
    quick = QuickFields(
        tuple(
            (name, checked, None if check is None or _is_anything(plain) else known)
            for name, checked, plain, _, known in read
            if check is not None or checked.is_checkable
        )
        if is_known
        else (),
        getattr(check, "fits_by_type", None),
    )
    return _Read(with_sizes, has_more_sizes, read, check, refusals, quick)


def _is_anything(plain: Any) -> bool:
    return plain is Any or plain is object


def _is_choice(annotation: Any) -> bool:
    """Whether it has several types, apart from None."""
    annotation = unwrap_annotation(annotation)
    return (
        is_union_origin(get_origin(annotation)) and len(union_members(annotation)) > 1
    )

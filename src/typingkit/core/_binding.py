"""
Binding of sizes
=======
What the annotations of a function say, and the sizes in them that are bound in a call.
``typingkit.core._parsed`` reads typingkit's own types.
"""
# src/typingkit/core/_binding.py

# pyright: reportPrivateUsage = false

from collections import deque
from collections.abc import (
    Callable,
    Container,
    Generator,
    Iterable,
    Mapping,
    MutableMapping,
)
from contextlib import contextmanager
from contextvars import Token
from numbers import Integral
from operator import index as as_int
from threading import RLock
from types import NoneType
from typing import Any, ClassVar, NamedTuple, cast, get_args, get_origin, override

from typing_extensions import TypeVar

from typingkit._compat import is_union_origin
from typingkit.checkers._backends import Backend, Known, make_backend
from typingkit.checkers._rules import Rules
from typingkit.core._dimexpr import computed_constraint, is_computed
from typingkit.core._dims import (
    Broadcasting,
    CantBroadcast,
    Found,
    Size,
    broadcast_all,
    is_variable,
    variables_in,
)
from typingkit.core._instances import keys_of_class, sizes_of_instance
from typingkit.core._matching import (
    _COLLECTION_TYPES,
    _MAPPING_TYPES,
    DEFAULT_MATCHER,
)
from typingkit.core._parsed import Parsed, _Container, _parse
from typingkit.core._plain import (
    PlainTypes,
    Scope,
    is_fixed_tuple,
    resolved_bound,
    unwrap_quoted,
)
from typingkit.core._running import Running, running
from typingkit.core._sizes import (
    SizeConstraint,
    SizesOfBase,
    class_sizes,
    describe_sizes,
    is_size_allowed,
    method_sizes,
    sizes_of_class,
)
from typingkit.core._tree import Part, Structure, Tree, flatten
from typingkit.core._validators import (
    LengthError,
    SizeError,
    StructureError,
    describe_lengths,
    is_length_allowed,
)
from typingkit.core.generics import (
    _runtime_typevar_ctx,
    describes,
    is_unpacked,
    unwrap_annotation,
)

## ── Annotations ──────────────────────────────────────────────────────────────


@contextmanager
def outside_constructors() -> Generator[None]:
    """
    For reading annotations while an object is made. Else ``X[N]`` in an alias would get
    the type argument of that object for ``N``.
    """
    token = _runtime_typevar_ctx.set({})
    try:
        yield
    finally:
        _runtime_typevar_ctx.reset(token)


class AnnotationError(TypeError):
    """
    Raised when a value doesn't fit the annotation of a parameter or result. The error of
    the checker that refused it is the ``__cause__``.
    """


_BUILTIN: Backend | None = make_backend("builtin", Rules())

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
    def check(self, value: Any) -> Iterable[Found]:
        return ((self.annotation, as_int(value), None),) if _is_number(value) else ()


# The TypeVars that may be a size, and whether the signature says so, or only an instance
type Sizes = dict[TypeVar, bool]


class Annotations:
    """
    The annotations of a function. Equal ones share a ``Checked``, also those inside of
    others, so a type alias that contains itself leads back to the same few.
    """

    def __init__(self, scope: Scope) -> None:
        self.scope: Scope = scope
        # Filled once every annotation is known
        self.sizes: Sizes = {}
        self._known: dict[tuple[Any, bool], Checked] = {}

    def checked(self, annotation: Any, is_single: bool) -> "Checked":
        """
        ``is_single`` says that it is for one value. Any number of them, as in a list,
        are just numbers, so they have no sizes.
        """
        key = annotation, is_single
        try:
            known = self._known.get(key)
        except TypeError:  # Not hashable
            return Checked(annotation, self, is_single)
        if known is None:
            # Another thread may have added it meanwhile
            known = self._known.setdefault(key, Checked(annotation, self, is_single))
        return known


class Checked:
    """
    A parameter or return value to check, or a type inside of one, with what its annotation
    says.

    Read when there is a value to check, as type aliases may contain themselves.
    """

    __slots__: tuple[str, ...] = (
        "annotation",
        "plain",
        "annotations",
        "is_single",
        "sizes",
        "scope",
        "reads",
        "needed",
        "is_read",
        "is_optional",
        "origin",
        "union",
        "parsed",
        "items",
        "is_homogeneous",
        "inside",
        "others",
        "others_of_items",
    )

    def __init__(
        self, annotation: Any, annotations: Annotations, is_single: bool
    ) -> None:
        self.annotation: Any = annotation
        self.annotations: Annotations = annotations
        self.is_single: bool = is_single
        self.sizes: Sizes = annotations.sizes if is_single else {}
        self.scope: Scope = annotations.scope
        self.reads: PlainTypes = PlainTypes(self.scope)
        self.plain: Any = self.reads.replace(annotation, is_single=True)
        # Not known until the sizes are
        self.needed: bool | None = None
        self.is_read: bool = False
        # Whether it is X | None, which is read like X
        self.is_optional: bool = False
        self.origin: Any = None
        # The types in a union that can be checked
        self.union: tuple[Checked, ...] | None = None
        # If it is an array or container
        self.parsed: Parsed | None = None
        # Those of a tuple. One for all of them if homogeneous
        self.items: tuple[Checked, ...] = ()
        self.is_homogeneous: bool = False
        # The items of a container, or its keys and values
        self.inside: tuple[Checked, ...] = ()
        # The types in a union that aren't checked here, for the checker. Apart are those
        # about the items of something, such as Iterable[float]
        self.others: tuple[Any, ...] = ()
        self.others_of_items: tuple[Any, ...] = ()

    @property
    def is_checkable(self) -> bool:
        if self.needed is None:
            numbers = self.reads.numbers
            self.needed = bool(self.reads.parsed) or not numbers.isdisjoint(self.sizes)
        return self.needed

    def read(self) -> None:
        if not self.is_checkable:
            self.is_read = True
            return
        with outside_constructors():
            annotation = unwrap_quoted(self.annotation, self.scope)
            while True:
                members: tuple[Any, ...] = ()
                if isinstance(annotation, TypeVar) and annotation not in self.sizes:
                    annotation = resolved_bound(annotation, self.scope)
                elif is_union_origin(get_origin(annotation)):
                    args = get_args(annotation)
                    members = tuple(arg for arg in args if arg is not NoneType)
                    self.is_optional = self.is_optional or len(members) != len(args)
                    if len(members) != 1:
                        break
                    annotation = members[0]  # X | None is like X
                else:
                    break
                annotation = unwrap_quoted(annotation, self.scope)
            self.annotation = annotation
            self.origin = get_origin(annotation)
            if members:
                self._read_union(members)
            elif isinstance(annotation, TypeVar):
                self.parsed = _Size(annotation, self.sizes[annotation])
            elif not is_unpacked(annotation):
                self._read_type(annotation)
        self.is_read = True

    def _read_union(self, members: tuple[Any, ...]) -> None:
        checked = dict.fromkeys(  # Each once, as aliases may stand for the same type
            self.annotations.checked(member, self.is_single)
            for member in self._without_unions(members)
        )
        self.union = tuple(member for member in checked if member.is_checkable)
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
            self.is_homogeneous = not is_fixed_tuple(args)
            # Any number of them are just numbers, as in a list
            is_single = self.is_single and not self.is_homogeneous
            args = args[:1] if self.is_homogeneous else args
            self.items = tuple(self.annotations.checked(arg, is_single) for arg in args)
        elif self.origin in _COLLECTION_TYPES or self.origin in _MAPPING_TYPES:
            self.inside = tuple(self.annotations.checked(arg, False) for arg in args)
        else:
            self.parsed = _parse(annotation)

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is of this type, whatever its sizes."""
        if not self.is_read:
            self.read()
        if self.parsed is None:
            return describes(self.origin, value)
        # The latter for what can be seen as one, such as a dict for a SizedFrozenDict
        return self.parsed.accepts(value) or DEFAULT_MATCHER.fits(value, self.plain)

    @property
    def is_array(self) -> bool:
        return self.parsed is not None and not isinstance(
            self.parsed, (_Container, _Size, Tree)
        )

    def members_of(self, value: Any) -> "list[Checked]":
        """The types with sizes in a union that ``value`` is of, whatever is in it."""
        members = [m for m in self.union or () if m.accepts(value)]
        if any(member.is_array for member in members):
            # It can be iterated over too, but its own type says more about its shape
            return [member for member in members if not member.inside]
        return members

    def fits_another(self, value: Any, members: "list[Checked]") -> bool:
        """Whether ``value``, which is of ``members``, fits a type without sizes."""
        others = self.others
        if not any(member.is_array for member in members):
            others += self.others_of_items
        return any(DEFAULT_MATCHER.fits(value, other) for other in others)

    def is_of_other_length(self, value: Any) -> bool:
        """Whether this is a ``tuple`` with another number of items than ``value``."""
        items = self.items
        return bool(items) and not self.is_homogeneous and len(value) != len(items)

    def contents(self, value: Any) -> "list[tuple[Any, Checked]] | None":
        """What is in ``value``, with the types for it. None if that isn't looked at."""
        items = self.items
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


def find_sizes(found: Iterable[Checked], scope: Scope) -> Sizes:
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
                    in_signature.update(variables_in((dim,)))
                    if is_computed(dim):
                        in_signature.update(dim.__parameters__)
    return {
        typevar: typevar in in_signature
        for typevar in numbers
        if typevar in in_signature
        or unwrap_quoted(resolved_bound(typevar, scope), scope) is int
    }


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
    sizes: dict[Any, Size] = {}
    computed: tuple[tuple[Any, int], ...] = ()
    """The sizes that depend on TypeVars without one in ``sizes``."""


_FITS, _IGNORED = _Look(True), _Look(False)


def _look_at_parsed(value: Any, checked: Checked, parsed: Parsed) -> _Look | None:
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
    sizes, computed = dict[Any, Size](), list[tuple[Any, int]]()
    for dim, size, _ in found:
        if is_variable(dim):
            if sizes.setdefault(dim, size) != size:
                return None
        elif is_computed(dim):
            computed.append((dim, cast(int, size)))
    look = _Look(True, sizes, tuple(computed))
    return _joined([look]) if computed else look


def _joined(looks: Iterable[_Look | None]) -> _Look | None:
    """What a value is, given what is in it. None if the sizes don't fit together."""
    fits, sizes, computed = True, dict[Any, Size](), dict[tuple[Any, int], None]()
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


## ── Calls ────────────────────────────────────────────────────────────────────


class Call:
    """
    One call of a checked function, and the sizes bound in it.

    Numbers never set the size of an instance, as an array or container of that size may
    not be there. They last for the call, in ``method_context``.
    """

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
        "broadcast",
        "tokens",
        "numbers",
        "looks",
        "trees",
        "checker",
        "running",
        "running_token",
    )

    def __init__(self, func_name: str, owner: Any, defined_in: tuple[str, str]) -> None:
        self.func_name: str = func_name
        # What sizes that aren't of an instance are for, in errors
        self.own_level: str = "method"
        cls = cast(Any, type(owner))
        # Those of the class that the method is from, which ``owner`` may only extend
        keys = keys_of_class(cls, defined_in)
        self.class_typevars: Container[Any] = keys
        # What the instance keeps, and the same by those TypeVars
        self.instance_sizes: dict[Any, Size] = {}
        # What it may be, for sizes that aren't known yet
        self.keys: Mapping[Any, Any] = keys
        self.limits: Mapping[Any, SizeConstraint] = {}
        self.lock: RLock | None = None
        if keys:
            known = sizes_of_instance(owner)
            self.instance_sizes, self.lock = known.sizes, known.lock
            self.limits = known.limits
        self.class_context: MutableMapping[Any, Size] = (
            self.instance_sizes
            if keys is sizes_of_class(cls).keys[cls]
            else SizesOfBase(self.instance_sizes, keys)
        )
        self.method_context: dict[Any, Size] = {}
        # Sizes to check when every TypeVar is bound: where they are, the index of the
        # dimension, the annotated size, the actual one, and the error to raise
        self.computed: list[tuple[str, int | None, Any, int, type[Exception]]] = []
        # The same for sizes that are broadcast, by TypeVar
        self.broadcast: dict[Any, list[_Broadcast]] = {}
        self.tokens: tuple[Token[Any], Token[Any]] | None = None
        # Those for TypeVars of the class, while the instance has no such size
        self.numbers: dict[TypeVar, int] = {}
        # What values are for types, by the id of the value, which is kept with it so
        # that no other gets the same. Else types that contain themselves would look at
        # the same contents again and again
        self.looks: dict[tuple[Checked, int], tuple[Any, _Look | None]] = {}
        # Trees with the structure of others below or above something: where they are,
        # what the annotation says, and the actual structure
        self.trees: list[tuple[str, tuple[Part, ...], Structure]] = []
        # What checks the leaves of a tree. The builtin one if it isn't set
        self.checker: Backend | None = _BUILTIN
        # If the function uses ``check_type``
        self.running: Running | None = None
        self.running_token: Token[Running | None] | None = None

    def start_with(self, sizes: Mapping[Any, Any]) -> None:
        """Have those ``sizes``, as in the call that this goes on for. None is no size."""
        for typevar, size in sizes.items():
            if size is None:
                continue
            self.method_context[typevar] = size
            if typevar in self.class_typevars and typevar not in self.class_context:
                self.numbers[typevar] = size  # Which isn't a size of the instance

    def __enter__(self) -> None:
        """Put the sizes into effect, for arrays made while the function runs."""
        self.tokens = (
            method_sizes.set(self.method_context),
            class_sizes.set(self.class_context),
        )
        if self.running is not None:
            self.running_token = running.set(self.running)

    def __exit__(self, *_: object) -> None:
        if self.tokens is not None:
            method_sizes.reset(self.tokens[0])
            class_sizes.reset(self.tokens[1])
        if self.running_token is not None:
            running.reset(self.running_token)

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
        if not checked.is_read:
            checked.read()
        member = checked if checked.union is None else self._member_for(value, checked)
        if member is None:
            return
        parsed = member.parsed
        if parsed is not None:
            if isinstance(parsed, _Size):
                self._check_number(value, parsed, where)
            elif isinstance(parsed, Tree):
                self._check_tree(value, member, parsed, where)
            elif self.numbers:
                self._check_after_numbers(value, parsed, where)
            else:
                self._check_parsed(value, parsed, where)
        elif member.items:
            if isinstance(value, tuple):
                self._check_tuple(cast(Any, value), member, where)
        elif member.inside and isinstance(value, member.origin):
            self._check_inside(value, member, where)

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

    def _check_tree(self, value: Any, checked: Checked, tree: Tree, where: str) -> None:
        """Check the leaves of a tree, and bind its structure."""
        if value is None and checked.is_optional:
            return  # Rather than an empty tree
        leaf_type, _ = _leaf_of(checked, tree, "")

        def is_leaf(value: Any) -> bool:
            """Whether a container is a leaf itself, so isn't looked into."""
            if not DEFAULT_MATCHER.fits(value, leaf_type.plain):
                return False
            if not leaf_type.is_checkable:
                return True
            look = self.look(value, leaf_type)
            return look is not None and look.fits

        is_any = leaf_type.plain is Any or leaf_type.plain is object
        leaves, structure = flatten(value, None if is_any else is_leaf)
        for path, leaf in leaves:
            tp, known = _leaf_of(checked, tree, path)
            where_it_is = f"{where} at {path}" if path else where
            if tp.is_checkable:
                self.check(leaf, tp, where_it_is)
            if self.checker is None or leaf in known:
                continue
            try:
                self.checker.check(leaf, tp.plain)
            except self.checker.refusals as error:
                reason = str(error) or repr(error)
                raise AnnotationError(
                    f"In {self.func_name}(...), {where_it_is}: {reason}"
                ) from error
            known.add(self.checker.check, leaf, tp.plain)
        parts = tree.parts
        if len(parts) == 1 and isinstance(parts[0], TypeVar):
            self._match(structure, parts, "", where)
        elif parts:
            self.trees.append((where, parts, structure))

    def _match(
        self, actual: Structure, parts: tuple[Part, ...], path: str, where: str
    ) -> None:
        """
        Compare a structure to ``parts``, each of which is at every leaf of the one before.
        Binds the last one if that isn't known.
        """
        if not parts:
            if actual.kind is not None:
                self._refuse_structure(where, path, "a leaf", actual)
            return
        part, rest = parts[0], parts[1:]
        if not isinstance(part, TypeVar):
            if not rest:
                return
            try:
                self._match(actual, rest, path, where)
                return
            except StructureError:
                if actual.kind is None:
                    raise
            # An empty container has no leaves, so nothing has to be there
            for label, child in zip(actual.labels, actual.children):
                self._match(child, parts, path + label, where)
            return
        context = self._structures_with(part)
        expected = context.setdefault(part, actual)
        self._match_known(expected, actual, rest, path, where, part)

    def _structures_with(self, part: Any) -> Any:
        is_class_level = part in self.class_typevars
        return self.class_context if is_class_level else self.method_context

    def _match_known(
        self,
        expected: Structure,
        actual: Structure,
        rest: tuple[Part, ...],
        path: str,
        where: str,
        part: Any,
    ) -> None:
        if expected == actual and not rest:
            return
        if expected.kind is None and rest:
            self._match(actual, rest, path, where)
            return
        if (expected.kind, expected.data, len(expected.children)) != (
            actual.kind,
            actual.data,
            len(actual.children),
        ):
            text = "a leaf" if expected.kind is None else str(expected)
            self._refuse_structure(where, path, f"{text} as in {part}", actual)
        for label, own, other in zip(
            expected.labels, expected.children, actual.children
        ):
            self._match_known(own, other, rest, path + label, where, part)

    def _refuse_structure(
        self, where: str, path: str, expected: str, actual: Structure
    ) -> None:
        place = f"{where} at {path}" if path else where
        raise StructureError(
            f"In {self.func_name}(...), the structure of {place} "
            + f"has to be {expected}, got {actual}"
        )

    def _check_number(self, value: Any, size: _Size, where: str) -> None:
        typevar = size.annotation
        if self.limits and typevar in self.class_typevars and size.accepts(value):
            self.check_limits(typevar, as_int(value), where, SizeError)
        if typevar in self.class_context or (
            size.in_signature and typevar not in self.class_typevars
        ):
            self._check_parsed(value, size, where)
        elif size.in_signature and size.accepts(value):
            number = as_int(value)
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

    def _check_inside(self, value: Any, checked: Checked, where: str) -> None:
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

    def _check_parsed(self, value: Any, parsed: Parsed, where: str) -> None:
        """Check ``value`` by itself, then its sizes against those of the call."""
        shape: Any = parsed.shape_if_right(value)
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
            if is_variable(dim):
                # Bind it to the size, or compare that to the size it has already
                is_class_level = dim in self.class_typevars
                if is_class_level and self.limits:
                    where_in_value = _describe(where, index)
                    self.check_limits(dim, size, where_in_value, parsed.size_error)
                context = self.class_context if is_class_level else self.method_context
                expected = context.setdefault(dim, size)
                if size != expected:
                    level = "class" if is_class_level else self.own_level
                    raise parsed.error_for(dim)(
                        f"In {self.func_name}(...), {_describe(where, index)} [{dim}] "
                        + f"expected {_name_of(expected)} ({level}-level binding),"
                        + f" got {_name_of(size)}"
                    )
            elif isinstance(dim, Broadcasting):
                where_it_is = _describe(where, index)
                self.broadcast.setdefault(dim.variable, []).append(
                    (where_it_is, size, parsed.size_error)
                )
            elif is_computed(dim):
                self.computed.append(
                    (where, index, dim, cast(int, size), parsed.size_error)
                )

    def look(self, value: Any, checked: Checked) -> _Look | None:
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

    def _look_at_union(self, value: Any, checked: Checked) -> _Look | None:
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

    def _member_for(self, value: Any, checked: Checked) -> Checked | None:
        """
        What to check ``value`` against: the one type in a union that can be meant.

        None if it fits several, or one without sizes. If it fits none, one that raises,
        or None if that is up to the checker.
        """
        members = checked.members_of(value)
        if not members or checked.fits_another(value, members):
            return None
        if len(members) == 1:
            return members[0]
        looks = [(member, self.look(value, member)) for member in members]
        fitting = [member for member, look in looks if look is not None and look.fits]
        if fitting:
            return fitting[0] if len(fitting) == 1 else None
        refusing = [member for member, look in looks if look is None]
        # An array or container says more about what is wrong
        return max(refusing, key=lambda m: m.parsed is not None) if refusing else None

    def _check_broadcast(self, variable: Any, found: "list[_Broadcast]") -> None:
        """Bind ``variable`` to what the sizes are broadcast to, or compare them to it."""
        is_class_level = variable in self.class_typevars
        context = self.class_context if is_class_level else self.method_context
        # The latter for a number, which isn't a size of the instance
        known = context.get(variable, self.method_context.get(variable))
        try:
            total = broadcast_all([size for _, size, _ in found], known)
        except CantBroadcast as error:
            where, size, size_error = found[error.index]
            raise size_error(
                f"In {self.func_name}(...), {where} [{variable}]: {size} {error}"
            ) from None
        if is_class_level and self.limits:
            where, _, size_error = found[0]
            self.check_limits(variable, total, where, size_error)
        context.setdefault(variable, total)

    def check_limits(
        self, typevar: Any, size: Size, where: str, error: type[Exception]
    ) -> None:
        """Compare ``size`` to those that the instance may have, if it has none yet."""
        allowed = self.limits.get(self.keys[typevar])
        if (
            allowed is not None
            and typevar not in self.class_context
            and not is_size_allowed(size, allowed)
        ):
            raise error(
                f"In {self.func_name}(...), {where} [{typevar}] "
                + f"expected {describe_sizes(allowed)}, got {size}"
            )

    def check_computed(self) -> None:
        """
        Check the sizes that depend on others, once those are bound: what they are computed
        from, or have to be broadcast to.
        """
        if self.broadcast:
            for variable, found in self.broadcast.items():
                self._check_broadcast(variable, found)
            self.broadcast.clear()
        for where, index, dim, actual, size_error in self.computed:
            sizes = {**self.class_context, **self.method_context}
            constraint = computed_constraint(dim, sizes)
            if constraint is not None and not is_length_allowed(actual, constraint):
                raise size_error(
                    f"In {self.func_name}(...), {_describe(where, index)} "
                    + f"expected {describe_lengths(constraint)}, got {actual}"
                )
        self.computed.clear()
        for where, parts, structure in self.trees:
            # What is below others can be found out, but not where one ends
            certain = parts if Ellipsis in parts else parts[:-1]
            for part in certain:
                if part is not Ellipsis and part not in self._structures_with(part):
                    raise StructureError(
                        f"In {self.func_name}(...), {where}: the structure {part} isn't"
                        + f" known. Another PyTree has to have it, as in PyTree[..., {part}]"
                    )
            self._match(structure, parts, "", where)
        self.trees.clear()


def _leaf_of(checked: Checked, tree: Tree, path: str) -> tuple[Checked, Known]:
    """What to check a leaf of ``tree`` against, and what is known to fit that."""
    if not tree.is_per_leaf:
        path = ""
    leaf = tree.leaves.get(path)
    if leaf is None:
        if len(tree.leaves) >= _MOST_LEAVES:
            tree.leaves.clear()
        tp = checked.annotations.checked(tree.leaf_type(path), False)
        leaf = tree.leaves[path] = tp, Known(tp.plain)
    found: tuple[Checked, Known] = leaf
    return found


_MOST_LEAVES = 10_000  # In case the paths are others each time


type _Broadcast = tuple[str, Size, type[Exception]]
"""Where a size is, the size, and the error to raise if it doesn't fit."""


def _name_of(size: Any) -> Any:
    """A size, or the name of a dtype, for an error message."""
    return size.__name__ if isinstance(size, type) else size


def _describe(where: str, index: int | None) -> str:
    return where if index is None else f"{where} dimension {index}"

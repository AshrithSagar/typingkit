"""
Containers
=======
What the ``Sized`` containers share: their options, and how the mutable ones keep to
their type after they are created.
"""
# src/typingkit/core/_container.py

# pyright: reportPrivateUsage = false

import copy
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import lru_cache
from types import GenericAlias
from typing import Any, NamedTuple, Self, cast, override

from typingkit.core._matching import DEFAULT_MATCHER, _type_of, check_is_type
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    LengthConstraint,
    check_length,
    is_length_allowed,
    length_constraint,
    validate_items,
    validate_mapping,
)
from typingkit.core.generics import (
    AliasInfo,
    _get_class_options,
    alias_info,
    describes_generic,
    propagate_runtime,
    remember_alias,
    remember_checked,
)

__all__ = [
    "SizedOptions",
    "MutableSizedOptions",
    "SizedContainer",
    "PairsContainer",
    "MutableContainer",
]


@dataclass(frozen=True)
class SizedOptions(RuntimeOptions):
    """
    Options of every ``Sized`` container.

    Attributes
    ----------
    validate_length : bool
        Whether to check the length.
    validate_item_type : bool
        Whether to check the items.
    """

    validate_length: bool = True
    validate_item_type: bool = True


@dataclass(frozen=True)
class MutableSizedOptions(SizedOptions):
    """
    Options of the mutable containers.

    Attributes
    ----------
    validate_mutation : bool
        Whether changes are checked too, or only the initial contents.
    """

    validate_mutation: bool = True


class KnownItems:
    """
    The types of items that were accepted before, if all items of such a type are. Looking
    them up is faster than checking the items, and still goes over each of them.
    """

    __slots__: tuple[str, ...] = ("item_types", "types", "tries")
    _MOST: int = 16  # Few are common, and each is kept alive

    def __init__(self, item_types: tuple[Any, ...]) -> None:
        self.item_types: tuple[Any, ...] = item_types
        # For the items, or the keys and the values. None until some are known
        self.types: tuple[set[type], ...] | None = None
        self.tries: int = 0

    def learn(self, columns: tuple[Iterable[Any], ...]) -> None:
        """Remember what can be of items that were accepted, by column."""
        if self.tries >= self._MOST:
            return  # Has seen most, or depends on more than the type
        self.tries += 1
        types = self.types
        if types is None:
            if any(map(describes_generic, self.item_types)):
                self.tries = self._MOST  # What is in the items has to be checked too
                return
            types = tuple(set[type]() for _ in self.item_types)
        for known, item_type, column in zip(types, self.item_types, columns):
            for tp in set(map(_type_of, column)) - known:
                if DEFAULT_MATCHER.fits_by_type(tp, item_type):
                    known.add(tp)
        self.types = types


class Binding(NamedTuple):
    """What a container was specialised with."""

    length: LengthConstraint
    item_types: tuple[Any, ...]
    known: KnownItems


def _binding(alias: GenericAlias) -> Binding:
    info = alias_info(alias)
    binding = info.prepared.get("binding")
    if binding is None:
        length, *item_types = info.args
        types = tuple(item_types)
        binding = Binding(length_constraint(length), types, KnownItems(types))
        info.prepared["binding"] = binding
    return binding


@lru_cache(maxsize=256)
def checks_everything(cls: Any) -> bool:
    """Whether the options of a container have every check turned on."""
    options = _get_class_options(cls)
    return options.validate and all(
        getattr(options, name, True)
        for name in ("validate_length", "validate_item_type", "validate_mutation")
    )


def quick_container(alias: Any, info: AliasInfo, value: Any) -> Any:
    """What calling ``alias`` with only ``value`` does, if nothing else is going on."""
    origin = info.origin
    if not checks_everything(origin):
        return None
    container = origin(value)
    binding: Binding = info.prepared.get("binding") or _binding(alias)
    types = binding.known.types
    if (
        types is not None
        and is_length_allowed(len(container), binding.length)
        and container._has_only(types)
    ):
        remember_checked(container, alias)
        container._bind(binding)
    else:
        remember_alias(container, alias)
        container.__runtime_generic_post_init__(alias)
        binding.known.learn(container._columns())
    return container


class SizedContainer:
    """
    Mixin for a ``RuntimeGeneric`` with a length and items, given in that order by its
    type arguments. Checks both, by its ``SizedOptions``.
    """

    # The TypeVars of the items: one, or those of the keys and the values
    _item_typevars_: tuple[Any, ...] = ()

    def _options(self) -> RuntimeOptions:
        options: RuntimeOptions = cast(Any, self).__runtime_generic_options__()
        return options

    def _contents(self) -> Collection[Any]:
        """The items, or the pairs of keys and values."""
        contents: Collection[Any] = cast(Any, self)
        return contents

    def _columns(self) -> tuple[Iterable[Any], ...]:
        """The items, or the keys and the values."""
        return (cast(Any, self),)

    def _has_only(self, types: tuple[set[type], ...]) -> bool:
        """Whether all items are of those types."""
        return types[0].issuperset(map(_type_of, cast(Any, self)))

    def _columns_of(self, items: Collection[Any]) -> tuple[Iterable[Any], ...]:
        """``_columns`` for new items, or pairs of keys and values."""
        return (items,)

    def _are_only(self, items: Iterable[Any], types: tuple[set[type], ...]) -> bool:
        """The same for new items, or pairs of keys and values."""
        return types[0].issuperset(map(_type_of, items))

    def _bind(self, binding: Binding) -> None:
        """Remember what this was specialised with, if it can change."""

    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        item_type = mapping.get(self._item_typevars_[0], Any)
        if not describes_generic(item_type):
            return  # No items to check further, so don't go through them
        for item in self._contents():
            yield item, item_type

    def __runtime_generic_validate__(self, alias: GenericAlias) -> None:
        opts = self._options()
        # A subclass may use a plain RuntimeOptions, without the specific flags
        if getattr(opts, "validate_length", True):
            check_length(len(cast(Any, self)), _binding(alias).length)
        if getattr(opts, "validate_item_type", True):
            info = alias_info(alias)
            item_types = info.args[1:]
            if "has_item_types" not in info.prepared:
                # A list, so that each of them is checked
                if all([check_is_type(item_type) for item_type in item_types]):
                    info.prepared["has_item_types"] = True
            self._check_items(self._contents(), item_types)

    def _check_items(
        self, items: Collection[Any], item_types: tuple[Any, ...], start: int = 0
    ) -> None:
        validate_items(items, item_types[0], start)


class PairsContainer(SizedContainer):
    """A ``SizedContainer`` of keys and values."""

    @override
    def _columns(self) -> tuple[Iterable[Any], ...]:
        contents: Any = self
        return contents, contents.values()

    @override
    def _has_only(self, types: tuple[set[type], ...]) -> bool:
        keys, values = self._columns()
        return types[0].issuperset(map(_type_of, keys)) and types[1].issuperset(
            map(_type_of, values)
        )

    @override
    def _columns_of(self, items: Collection[Any]) -> tuple[Iterable[Any], ...]:
        return tuple(zip(*items))

    @override
    def _are_only(self, items: Iterable[Any], types: tuple[set[type], ...]) -> bool:
        keys, values = types
        return all(type(key) in keys and type(value) in values for key, value in items)

    @override
    def __runtime_generic_iter_children__(
        self, mapping: dict[Any, Any]
    ) -> Iterable[tuple[Any, Any]]:
        key_type, value_type = (mapping.get(t, Any) for t in self._item_typevars_)
        if not (describes_generic(key_type) or describes_generic(value_type)):
            return
        for key, value in self._contents():
            yield key, key_type
            yield value, value_type

    @override
    def _check_items(
        self, items: Collection[Any], item_types: tuple[Any, ...], start: int = 0
    ) -> None:
        validate_mapping(items, *item_types)


class MutableContainer(SizedContainer):
    """
    A ``SizedContainer`` that remembers what a container was specialised with, so that changes can be
    checked. Each change is checked before it is made, so a rejected one has no effect.

    A container that wasn't specialised, such as ``SizedList([1, 2])``, isn't bound, and
    changes like the builtin it extends.
    """

    _binding: Binding | None = None

    def __runtime_generic_post_init__(self, alias: GenericAlias) -> None:
        validated = cast(Any, self)._runtime_validated
        cast(Any, super()).__runtime_generic_post_init__(alias)
        if not validated and self._options().validate:
            self._bind(_binding(alias))

    @override
    def _bind(self, binding: Binding) -> None:
        self._binding = binding

    # ── Checking changes ──────────────────────────────────────────────────────

    def _check_change(
        self,
        length: int | None = None,
        items: Collection[Any] = (),
        start: int = 0,
        *,
        call: tuple[Any, ...] | None = None,
    ) -> None:
        """
        Check a change that results in ``length`` items, None if it stays the same, and
        adds ``items``, the first of them at index ``start``.

        ``call`` is the name of the method and its arguments, if the builtin may not
        allow it either, such as ``pop`` with an index that is out of range. Its usual
        error is raised then.
        """
        binding = self._binding
        if binding is None:
            return
        types = binding.known.types
        if (
            types is not None
            and (length is None or is_length_allowed(length, binding.length))
            and self._are_only(items, types)
            and not RuntimeOptions.is_overridden()
            and checks_everything(cast(Any, type(self)))
        ):
            return
        try:
            self._check_binding(binding, length, items, start)
            if items:
                binding.known.learn(self._columns_of(items))
            return
        except Exception as error:
            refusal = error
        if call is not None:
            name, *args = call
            getattr(self._dump(), name)(*args)
        raise refusal

    def _check_binding(
        self, binding: Binding, length: int | None, items: Collection[Any], start: int
    ) -> None:
        opts = self._options()
        if not (opts.validate and getattr(opts, "validate_mutation", True)):
            return
        if length is not None and getattr(opts, "validate_length", True):
            check_length(length, binding.length)
        if items:
            if getattr(opts, "validate_item_type", True):
                self._check_items(items, binding.item_types, start)
            if opts.propagate:
                self._propagate_items(items, binding.item_types)

    def _propagate_items(
        self, items: Iterable[Any], item_types: tuple[Any, ...]
    ) -> None:
        if describes_generic(item_types[0]):
            for item in items:
                propagate_runtime(item, item_types[0])

    # ── Copying ───────────────────────────────────────────────────────────────

    # The defaults restore the binding first, then add items to the empty container

    def _dump(self) -> Any:
        """The contents, as a builtin."""
        raise NotImplementedError

    def _load(self, contents: Any) -> None:
        """Set the contents of a new container, without checks."""
        raise NotImplementedError

    def __copy__(self) -> Self:
        new = type(self).__new__(type(self))
        new.__dict__.update(self.__dict__)
        new._load(self._dump())
        return new

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        new = type(self).__new__(type(self))
        memo[id(self)] = new
        for name, value in self.__dict__.items():
            new.__dict__[name] = (
                value if name == "_binding" else copy.deepcopy(value, memo)
            )
        new._load(copy.deepcopy(self._dump(), memo))
        return new

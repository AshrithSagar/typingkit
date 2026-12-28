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
from types import GenericAlias
from typing import Any, NamedTuple, Self, cast, override

from typingkit.core._matching import check_is_type
from typingkit.core._options import RuntimeOptions
from typingkit.core._validators import (
    LengthConstraint,
    check_length,
    length_constraint,
    validate_items,
    validate_mapping,
)
from typingkit.core.generics import (
    alias_info,
    describes_generic,
    propagate_runtime,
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


class Binding(NamedTuple):
    """What a container was specialised with."""

    length: LengthConstraint
    item_types: tuple[Any, ...]


def _binding(alias: GenericAlias) -> Binding:
    info = alias_info(alias)
    binding = info.prepared.get("binding")
    if binding is None:
        length, *item_types = info.args
        binding = Binding(length_constraint(length), tuple(item_types))
        info.prepared["binding"] = binding
    return binding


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
        try:
            self._check_binding(length, items, start)
            return
        except Exception as error:
            refusal = error
        if call is not None:
            name, *args = call
            getattr(self._dump(), name)(*args)
        raise refusal

    def _check_binding(
        self, length: int | None, items: Collection[Any], start: int
    ) -> None:
        binding = self._binding
        if binding is None:
            return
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

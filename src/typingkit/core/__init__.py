"""
TypingKit core
=======
"""
# src/typingkit/core/__init__.py

from typingkit.core._check_type import check_type, fits_type
from typingkit.core._container import MutableSizedOptions, SizedOptions
from typingkit.core._enforce import AnnotationError, enforce_types
from typingkit.core._options import (
    RuntimeOptions,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.core._sizes import current_sizes
from typingkit.core._tree import PerLeaf, PyTree, register_pytree_node
from typingkit.core._validators import (
    ItemError,
    LengthError,
    SizeError,
    StructureError,
)
from typingkit.core.deque import SizedDeque, SizedDequeOptions
from typingkit.core.dict import SizedDict, SizedDictOptions
from typingkit.core.frozendict import SizedFrozenDict, SizedFrozenDictOptions
from typingkit.core.generics import (
    RuntimeGeneric,
    get_runtime_args,
    get_runtime_mapping,
    is_runtime_specialised,
    resolve_runtime_annotation,
)
from typingkit.core.list import SizedList, SizedListOptions
from typingkit.core.mapping import SizedMapping
from typingkit.core.sequence import SizedSequence
from typingkit.core.set import (
    SizedFrozenSet,
    SizedFrozenSetOptions,
    SizedSet,
    SizedSetOptions,
)
from typingkit.core.sizes import AtLeast, AtMost, Between
from typingkit.core.tuple import SizedTuple, SizedTupleOptions
from typingkit.core.typed_dataclass import TypedDataclass

__all__ = [
    "RuntimeGeneric",
    "get_runtime_args",
    "get_runtime_mapping",
    "is_runtime_specialised",
    "resolve_runtime_annotation",
    "RuntimeOptions",
    "SizedOptions",
    "MutableSizedOptions",
    "set_global_default_runtime_options",
    "reset_global_default_runtime_options",
    "SizedList",
    "SizedListOptions",
    "SizedTuple",
    "SizedTupleOptions",
    "SizedDict",
    "SizedDictOptions",
    "SizedDeque",
    "SizedDequeOptions",
    "SizedFrozenSet",
    "SizedFrozenSetOptions",
    "SizedSet",
    "SizedSetOptions",
    "SizedFrozenDict",
    "SizedFrozenDictOptions",
    "SizedMapping",
    "SizedSequence",
    "TypedDataclass",
    "enforce_types",
    "check_type",
    "fits_type",
    "current_sizes",
    "PyTree",
    "PerLeaf",
    "register_pytree_node",
    "AtLeast",
    "AtMost",
    "Between",
    "ItemError",
    "LengthError",
    "SizeError",
    "StructureError",
    "AnnotationError",
]

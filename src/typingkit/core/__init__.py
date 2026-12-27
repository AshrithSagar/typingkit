"""
TypingKit core
=======
"""
# src/typingkit/core/__init__.py

from typing import TYPE_CHECKING

from typingkit._deprecated import deprecated_names
from typingkit.core._container import MutableSizedOptions, SizedOptions
from typingkit.core._options import (
    RuntimeOptions,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.core._validators import ItemError, LengthError, SizeError
from typingkit.core.dataclass import SizedDataclass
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
    "SizedDataclass",
    "AtLeast",
    "AtMost",
    "Between",
    "ItemError",
    "LengthError",
    "SizeError",
]

# Old names, to be removed in 0.3.0
if TYPE_CHECKING:
    TypedList = SizedList
    TypedDict = SizedDict
    TypedSequence = SizedSequence
    TypedMapping = SizedMapping
else:
    __getattr__ = deprecated_names(
        __name__,
        globals(),
        {
            "TypedList": "SizedList",
            "TypedDict": "SizedDict",
            "TypedSequence": "SizedSequence",
            "TypedMapping": "SizedMapping",
        },
    )

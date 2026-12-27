"""
TypingKit core
=======
"""
# src/typingkit/core/__init__.py

from typing import TYPE_CHECKING

from typingkit._deprecated import deprecated_names
from typingkit.core._options import (
    RuntimeOptions,
    reset_global_default_runtime_options,
    set_global_default_runtime_options,
)
from typingkit.core.dict import SizedDict
from typingkit.core.generics import RuntimeGeneric
from typingkit.core.list import SizedList
from typingkit.core.mapping import SizedMapping
from typingkit.core.sequence import SizedSequence

__all__ = [
    "RuntimeGeneric",
    "RuntimeOptions",
    "set_global_default_runtime_options",
    "reset_global_default_runtime_options",
    "SizedList",
    "SizedDict",
    "SizedMapping",
    "SizedSequence",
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

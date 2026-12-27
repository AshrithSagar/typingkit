"""
SizedMapping
=======
A Protocol for length-tracked mappings.
"""
# src/typingkit/core/mapping.py

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Protocol

from typing_extensions import TypeVar

from typingkit._deprecated import deprecated_names

__all__ = [
    "SizedMapping",
]

Length = TypeVar("Length", bound=int, covariant=True, default=int)
Key = TypeVar("Key", default=Any)
Value = TypeVar("Value", covariant=True, default=Any)


class SizedMapping(Protocol[Length, Key, Value]):
    """
    Read-only `Mapping` protocol with a tracked `Length` type parameter.
    """

    def __getitem__(self, key: Key, /) -> Value: ...
    def __iter__(self) -> Iterator[Key]: ...
    def __len__(self) -> Length: ...

    @property
    def length(self) -> Length: ...


# Old names, to be removed in 0.3.0
if TYPE_CHECKING:
    TypedMapping = SizedMapping
else:
    __getattr__ = deprecated_names(
        __name__,
        globals(),
        {"TypedMapping": "SizedMapping"},
    )

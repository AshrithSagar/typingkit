"""
SizedSequence
=======
A Protocol for length-tracked sequences.
"""
# src/typingkit/core/sequence.py

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Protocol

from typing_extensions import TypeVar

from typingkit._deprecated import deprecated_names

__all__ = [
    "SizedSequence",
]

Length = TypeVar("Length", bound=int, covariant=True, default=int)
Item = TypeVar("Item", covariant=True, default=Any)


class SizedSequence(Protocol[Length, Item]):
    """
    `Sequence` protocol with a tracked `Length` type parameter.
    """

    def __getitem__(self, index: int, /) -> Item: ...
    def __len__(self) -> Length: ...
    def __iter__(self) -> Iterator[Item]: ...
    def __contains__(self, value: object, /) -> bool: ...
    def __reversed__(self) -> Iterator[Item]: ...
    def index(self, value: Any, /) -> int: ...
    def count(self, value: Any, /) -> int: ...

    @property
    def length(self) -> Length: ...


# Old names, to be removed in 0.3.0
if TYPE_CHECKING:
    TypedSequence = SizedSequence
else:
    __getattr__ = deprecated_names(
        __name__,
        globals(),
        {"TypedSequence": "SizedSequence"},
    )

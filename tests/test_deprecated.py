"""
Deprecated names
=======
The old names keep working until 0.3.0, but warn.
"""
# tests/test_deprecated.py

import importlib
import pickle
from typing import Any, Literal

import pytest

import typingkit.core
from typingkit.core import SizedList


@pytest.mark.parametrize(
    ("module", "old", "new"),
    [
        ("typingkit.core", "TypedList", "SizedList"),
        ("typingkit.core", "TypedDict", "SizedDict"),
        ("typingkit.core", "TypedSequence", "SizedSequence"),
        ("typingkit.core", "TypedMapping", "SizedMapping"),
        ("typingkit.core.list", "TypedList", "SizedList"),
        ("typingkit.core.list", "TypedListOptions", "SizedListOptions"),
        ("typingkit.core.dict", "TypedDict", "SizedDict"),
        ("typingkit.core.dict", "TypedDictOptions", "SizedDictOptions"),
        ("typingkit.core.sequence", "TypedSequence", "SizedSequence"),
        ("typingkit.core.mapping", "TypedMapping", "SizedMapping"),
    ],
)
def test_old_name_warns_and_works(module: str, old: str, new: str) -> None:
    mod = importlib.import_module(module)
    with pytest.warns(
        DeprecationWarning, match=f"{old} is deprecated.*{new}"
    ) as record:
        obj = getattr(mod, old)
    assert obj is getattr(mod, new)
    assert record[0].filename == __file__  # Points at the caller


def test_old_name_can_be_imported_and_subscripted() -> None:
    with pytest.warns(DeprecationWarning):
        from typingkit.core import TypedList
    old: Any = TypedList
    assert old[Literal[2], int]([1, 2]) == [1, 2]


def test_old_pickles_still_load() -> None:
    data = pickle.dumps(SizedList([1, 2]), protocol=0)
    with pytest.warns(DeprecationWarning):
        loaded = pickle.loads(data.replace(b"SizedList", b"TypedList"))
    assert type(loaded) is SizedList


def test_new_names_do_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    for name in typingkit.core.__all__:
        getattr(typingkit.core, name)
    assert not recwarn.list


def test_unknown_name_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute 'Nope'"):
        getattr(typingkit.core, "Nope")

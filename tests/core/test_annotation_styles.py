"""
Annotation style tests
=======
Annotations mean the same however they are written, and in every version of Python.

Python evaluates them right away before 3.14, and when they are first needed since then.
Those in quotes, or all of them with ``from __future__ import annotations``, are text.
"""
# tests/core/test_annotation_styles.py

import gc
import re
import sys
import weakref
from collections.abc import Callable
from typing import Any

import pytest

from typingkit.core import AnnotationError, SizeError, enforce_types

STYLES = ["plain", "quoted", "future"]

HEADER = """
from typing import *
from typing_extensions import TypeVar
from typingkit.core import SizedList, enforce_types
"""


def run(style: str, source: str) -> dict[str, Any]:
    """Run ``source`` with each annotation, which is between < and >, in this style."""
    quote = '"' if style == "quoted" else ""
    source = re.sub("<(.+?)>", rf"{quote}\1{quote}", source)
    future = "from __future__ import annotations" if style == "future" else ""
    names: dict[str, Any] = {"__name__": "annotation_styles"}
    # Else it would have the future import of this file, if there was one
    exec(compile(future + HEADER + source, "styles", "exec", dont_inherit=True), names)
    return names


# Each defines `check`, a function that takes a `Good`, and that class as `Value`, as the
# name must not be known in the module by accident
DEFINED_BEFORE = {
    "module": """
class Good: ...
@enforce_types
def check(x: <Good>): ...
Value = Good
""",
    "function": """
def make():
    class Good: ...
    @enforce_types
    def check(x: <Good>): ...
    return check, Good
check, Value = make()
""",
    "part of an annotation": """
def make():
    class Good: ...
    @enforce_types
    def check(*x: Union[list[<Good>], <Good>]): ...
    return check, Good
check, Value = make()
""",
    "function around the function": """
def make():
    class Good: ...
    def inner():
        @enforce_types
        def check(x: <Good>): ...
        return check
    return inner(), Good
check, Value = make()
""",
    "around a class": """
def make():
    class Good: ...
    class Model:
        @enforce_types
        def check(self, x: <Good>): ...
    return Model().check, Good
check, Value = make()
""",
    "class body": """
class Model:
    class Good: ...
    @enforce_types
    def check(self, x: <Good>): ...
check, Value = Model().check, Model.Good
""",
    "static method": """
class Model:
    class Good: ...
    @staticmethod
    @enforce_types
    def check(x: <Good>): ...
check, Value = Model.check, Model.Good
""",
    "other decorator": """
def decorate(func):
    Good = int
    return enforce_types(func)
def make():
    class Good: ...
    @decorate
    def check(x: <Good>): ...
    return check, Good
check, Value = make()
""",
    "callable object": """
def make():
    class Good: ...
    class Model:
        def __call__(self, x: <Good>): ...
    return enforce_types(Model()), Good
check, Value = make()
""",
    "method decorated later": """
def make():
    class Good: ...
    class Model[T]:
        def check(self, x: <Good>): ...
    Model.check = enforce_types(Model.check)
    return Model().check, Good
check, Value = make()
""",
    "quotes in an alias": """
def make():
    class Good: ...
    Alias = Union["Good", List["Good"]]
    @enforce_types
    def check(x: <Alias>): ...
    return check, Good
check, Value = make()
""",
    "generic function": """
def make():
    class Good: ...
    @enforce_types
    def check[T](x: <Good>, y: <T> = None): ...
    return check, Good
check, Value = make()
""",
    "hides a name of the module": """
class Good: ...
def make():
    class Good: ...
    @enforce_types
    def check(x: <Good>): ...
    return check, Good
check, Value = make()
""",
}

DEFINED_LATER = {
    "module": """
@enforce_types
def check(x: <Good>): ...
class Good: ...
Value = Good
""",
    "own class": """
class Good:
    @enforce_types
    def check(self, x: <Good>): ...
check, Value = Good().check, Good
""",
    "own class in a function": """
def make():
    class Good:
        @enforce_types
        def check(self, x: <Good>): ...
    return Good
Value = make()
check = Value().check
""",
    "own class in a class method": """
def make():
    class Good:
        @classmethod
        @enforce_types
        def check(cls, x: <Good>): ...
    return Good
Value = make()
check = Value.check
""",
    "function that still runs": """
def make():
    @enforce_types
    def check(x: <Good>): ...
    class Good: ...
    check(Good())
    return check, Good
check, Value = make()
""",
}


def assert_checked(names: dict[str, Any]) -> None:
    for _ in range(2):  # The annotations are read once
        names["check"](names["Value"]())
        with pytest.raises(AnnotationError):
            names["check"](1)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("where", DEFINED_BEFORE)
def test_defined_before(style: str, where: str) -> None:
    assert_checked(run(style, DEFINED_BEFORE[where]))


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("where", DEFINED_LATER)
def test_defined_later(style: str, where: str) -> None:
    if style == "plain" and sys.version_info < (3, 14):
        with pytest.raises(NameError, match="Good"):
            run(style, DEFINED_LATER[where])
    else:
        assert_checked(run(style, DEFINED_LATER[where]))


MODEL = """
class Model[T: int]:
    @enforce_types
    def fit(self, x: <SizedList[T, str]>): ...
    @enforce_types
    def predict(self, x: <Any>) -> <SizedList[T, str]>:
        return x
"""


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("is_local", [False, True])
def test_type_parameters_of_a_class(style: str, is_local: bool) -> None:
    source = MODEL
    if is_local:
        body = MODEL.replace("\n", "\n    ")
        source = f"def make():{body}\n    return Model\nModel = make()"
    cls = run(style, source)["Model"]
    model = cls()
    model.fit(["a", "b"])
    # The size of T is kept for the instance
    with pytest.raises(SizeError, match="expected 2"):
        model.fit(["a"])
    with pytest.raises(SizeError, match="expected 2"):
        model.predict(["a"])
    cls().fit(["a"])


@pytest.mark.parametrize("style", STYLES)
def test_own_type_parameters_come_first(style: str) -> None:
    names = run(
        style,
        """
class Model[T: str]:
    @enforce_types
    def check[T: int](self, x: <T>): ...
check = Model().check
""",
    )
    names["check"](1)
    with pytest.raises(AnnotationError):
        names["check"]("a")


@pytest.mark.parametrize("style", ["quoted", "future"])
def test_other_things_of_the_same_name(style: str) -> None:
    """A method or a value isn't what an annotation means."""
    names = run(
        style,
        """
class Model:
    def list(self): ...
    @property
    def int(self): ...
    str = "a"
    @enforce_types
    def check(self, x: <list[int]>, y: <str> = ""): ...
""",
    )
    names["Model"]().check([1])
    with pytest.raises(AnnotationError):
        names["Model"]().check(["a"])


@pytest.mark.parametrize("style", ["quoted", "future"])
def test_each_call_has_its_own_names(style: str) -> None:
    names = run(
        style,
        """
def make(Good):
    @enforce_types
    def check(x: <Good>): ...
    return check
""",
    )
    checks: list[Callable[[Any], None]] = [names["make"](cls) for cls in (int, str)]
    checks[0](1)
    checks[1]("a")
    for check, wrong in zip(checks, ("a", 1)):
        with pytest.raises(AnnotationError):
            check(wrong)


def test_own_class_without_a_module() -> None:
    names: dict[str, Any] = {"enforce_types": enforce_types}
    source = """
def make():
    class Good:
        @enforce_types
        def check(self, x: "Good"): ...
    return Good
"""
    exec(source, names)
    good = names["make"]()()
    good.check(good)
    with pytest.raises(AnnotationError):
        good.check(1)


@pytest.mark.parametrize("style", STYLES)
def test_missing_name(style: str) -> None:
    source = """
if TYPE_CHECKING:
    from nowhere import Missing
@enforce_types
def func(x: <Missing>): ...
"""
    if style == "plain" and sys.version_info < (3, 14):
        with pytest.raises(NameError):
            run(style, source)
        return
    names = run(style, source)
    for _ in range(2):
        with pytest.raises(NameError, match="Missing") as info:
            names["func"](1)
        where, hint = info.value.__notes__
        assert where == "In the annotations of func(...)"
        assert "'Missing' has to exist" in hint and "TYPE_CHECKING" in hint
        assert ("lazy" in hint) is (sys.version_info >= (3, 15))
    names["Missing"] = int  # Can be fixed in a notebook
    names["func"](1)


@pytest.mark.skipif(sys.version_info < (3, 15), reason="Needs lazy imports")
@pytest.mark.parametrize("style", STYLES)
def test_lazy_import(style: str) -> None:
    source = "lazy from fractions import Fraction as Good\n@enforce_types\ndef check(x: <Good>): ...\nValue = Good\n"
    assert_checked(run(style, source))


@pytest.mark.parametrize("style", STYLES)
def test_other_variables_are_not_kept(style: str) -> None:
    names = run(
        style,
        """
class Large: ...
def make(keep):
    class Good: ...
    large = Large()
    keep(large)
    @enforce_types
    def check(x: <Good>, y: <Missing> = None): ...
    return check
Missing = int
""",
    )
    kept: list[weakref.ref[Any]] = []
    check = names["make"](lambda value: kept.append(weakref.ref(value)))
    gc.collect()
    assert check is not None and kept[0]() is None


def test_only_looks_around_the_function_itself() -> None:
    names = run("quoted", "def func(x: <Good>): ...")

    def decorate(Good: Any) -> Any:
        return enforce_types(names["func"])

    with pytest.raises(NameError, match="Good"):
        decorate(int)(1)


def test_code_around_that_can_not_be_hashed() -> None:
    # As that from torch.compile
    def outer() -> None:
        @enforce_types
        def func(x: "Later") -> None: ...

        def call() -> None:
            func(Later())

        code = call.__code__
        call.__code__ = code.replace(co_consts=(*code.co_consts, {}))

        class Later: ...

        call()

    outer()

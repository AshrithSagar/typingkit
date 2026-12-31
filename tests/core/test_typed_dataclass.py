"""
TypedDataclass tests
=======
Dataclasses that check each of their fields.
"""
# tests/core/test_typed_dataclass.py

import copy
import gc
import pickle
import sys
import weakref
from collections.abc import Callable
from dataclasses import (
    KW_ONLY,
    FrozenInstanceError,
    InitVar,
    dataclass,
    field,
    fields,
    replace,
)
from types import ModuleType
from typing import Annotated, Any, ClassVar, Final, Literal, TypedDict

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.checkers import ConfigError, Rules
from typingkit.core import (
    AnnotationError,
    RuntimeOptions,
    SizeError,
    TypedDataclass,
    enforce_types,
)
from typingkit.numpy import DimensionError, DTypeError, TypedNDArray

N = TypeVar("N", bound=int, default=int)
T = TypeVar("T", default=Any)
F = TypeVar("F", bound=float, default=float)

Vector = TypedNDArray[tuple[N]]


@dataclass(frozen=True)
class Pair(TypedDataclass[T]):
    left: T
    right: T


@dataclass
class Config(TypedDataclass):
    rate: float
    name: str = "a"
    layers: list[int] = field(default_factory=list[int])


@dataclass(frozen=True)
class Batch(TypedDataclass[N]):
    obs: TypedNDArray[tuple[N, Literal[2]]]
    act: Vector[N]
    names: list[str]
    size: N
    extra: "list[Vector[N]] | None" = None


# Type checkers refuse most of the wrong values too
pair: Any = Pair
config: Any = Config
batch: Any = Batch


def make_batch(**changes: Any) -> Any:
    values: dict[str, Any] = {
        "obs": np.zeros((4, 2)),
        "act": np.zeros(4),
        "names": ["a"],
        "size": 4,
    }
    return batch(**values | changes)


class TestFields:
    def test_without_type_parameters(self) -> None:
        assert config(1).rate == 1  # An int is fine for a float
        assert config(0.5, "b", [1, 2]).layers == [1, 2]
        for wrong in ({"rate": "a"}, {"name": 1}, {"layers": [1, "a"]}, {"layers": 1}):
            with pytest.raises(AnnotationError, match=f"field `{next(iter(wrong))}`"):
                config(**{"rate": 1.0} | wrong)

    def test_message(self) -> None:
        with pytest.raises(AnnotationError) as info:
            config(1.0, name=2)
        assert (
            str(info.value) == "In Config(...), field `name`: expected 'str', got 'int'"
        )

    def test_type_argument(self) -> None:
        pair[int](1, 2)
        pair[list[int]]([1], [])
        for item_type, wrong in ((int, "a"), (str, 1), (list[int], ["a"]), (None, 1)):
            with pytest.raises(AnnotationError, match="field `left`"):
                pair[item_type](wrong, wrong)

    def test_without_type_arguments(self) -> None:
        """Type checkers find one for both, such as ``int | str``."""
        pair(1, "a")

        @dataclass
        class Bounded(TypedDataclass[F]):
            value: F

        cls: Any = Bounded
        cls(1.5)
        with pytest.raises(AnnotationError):
            cls("a")

    def test_sizes(self) -> None:
        make_batch()
        make_batch(extra=[np.zeros(4), np.zeros(4)])
        with pytest.raises(SizeError, match="4 in 'obs', but 5 in 'act'"):
            make_batch(act=np.zeros(5))
        with pytest.raises(SizeError, match="field `size`.*expected 4 .*got 5"):
            make_batch(size=5)
        with pytest.raises(DimensionError, match="field `extra` item 1.*expected 4"):
            make_batch(extra=[np.zeros(4), np.zeros(5)])
        with pytest.raises(DimensionError):
            make_batch(obs=np.zeros((4, 3)))
        with pytest.raises(AnnotationError, match="field `names`"):
            make_batch(names=[1])
        with pytest.raises(TypeError, match="obs"):
            make_batch(obs="a")

    def test_sizes_that_are_given(self) -> None:
        arguments = np.zeros((4, 2)), np.zeros(4), ["a"], 4
        batch[Literal[4]](*arguments)
        for size in (Literal[3], Literal[3, 5]):
            with pytest.raises(Exception, match="expected"):
                batch[size](*arguments)

    def test_dtype(self) -> None:
        @dataclass
        class Mask(TypedDataclass):
            mask: TypedNDArray[tuple[int], np.dtype[np.bool_]]

        cls: Any = Mask
        cls(np.zeros(2, bool))
        with pytest.raises(DTypeError):
            cls(np.zeros(2))

    def test_default_is_not_checked(self) -> None:
        """As in ``enforce_types``."""

        @dataclass
        class Optional(TypedDataclass):
            value: int = None  # type: ignore[assignment]  # pyright: ignore

        cls: Any = Optional
        cls()
        cls(1)
        with pytest.raises(AnnotationError):
            cls("a")

    def test_default_factory_is_checked(self) -> None:
        @dataclass
        class Wrong(TypedDataclass):
            value: list[int] = field(default_factory=lambda: ["a"])  # type: ignore[list-item]  # pyright: ignore

        with pytest.raises(AnnotationError):
            Wrong()

    def test_values_are_kept_as_they_are(self) -> None:
        obs, names = np.zeros((4, 2)), ["a"]
        made = make_batch(obs=obs, names=names)
        assert made.obs is obs and made.names is names

    def test_several_kinds_of_types(self) -> None:
        class Movie(TypedDict):
            year: int

        @dataclass
        class Many(TypedDataclass):
            movie: Movie
            mode: Literal["a", "b"]
            func: Callable[[int], str]
            kind: type[int]
            either: int | list[str]
            anything: Any

        right: dict[str, Any] = {
            "movie": {"year": 1},
            "mode": "a",
            "func": str,
            "kind": bool,
            "either": ["a"],
            "anything": object(),
        }
        cls: Any = Many
        cls(**right)
        wrong = {"movie": {"year": "a"}, "mode": "c", "func": 1, "kind": str}
        for name, value in (wrong | {"either": [1]}).items():
            with pytest.raises(AnnotationError, match=f"`{name}`"):
                cls(**right | {name: value})


class TestDataclassFeatures:
    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"frozen": True},
            {"slots": True},
            {"frozen": True, "slots": True},
            {"kw_only": True},
            {"order": True, "unsafe_hash": True},
            {"weakref_slot": True, "slots": True},
        ],
        ids=str,
    )
    def test_options(self, options: dict[str, Any]) -> None:
        def declare() -> Any:
            class Point(TypedDataclass[T]):
                x: T
                next: "Point[T] | None" = None

            return dataclass(**options)(Point)

        cls = declare()
        cls[int](x=1, next=cls[int](x=2))
        assert cls(x=1) == cls(x=1)
        with pytest.raises(AnnotationError, match="`x`"):
            cls[int](x="a")
        with pytest.raises(AnnotationError, match="`next`"):
            cls[int](x=1, next=2)

    def test_fields_that_are_not_in_init(self) -> None:
        @dataclass
        class Computed(TypedDataclass):
            CONSTANT: ClassVar[int] = "a"  # type: ignore[assignment]  # pyright: ignore
            x: int
            _: KW_ONLY
            scale: InitVar[int] = 1
            y: int = field(init=False)
            later: int = field(init=False)

            def __post_init__(self, scale: Any) -> None:
                self.y = self.x * scale
                super().__post_init__()

        cls: Any = Computed
        assert cls(2, scale=3).y == 6
        with pytest.raises(AnnotationError, match="`y`"):
            cls(2, scale=0.5)

    def test_replace(self) -> None:
        made = make_batch()
        assert replace(made, names=["b"]).names == ["b"]
        with pytest.raises(AnnotationError):
            replace(made, names=[1])

    def test_own_init(self) -> None:
        @dataclass(init=False)
        class Own(TypedDataclass):
            x: int

            def __init__(self, x: Any) -> None:
                self.x = x
                self.__post_init__()

        Own(1)
        with pytest.raises(AnnotationError):
            Own("a")

    def test_must_be_a_dataclass(self) -> None:
        class Plain(TypedDataclass[T]):
            x: int

        plain: Any = Plain
        with pytest.raises(TypeError, match="Plain is a TypedDataclass.*@dataclass"):
            plain[int]()

    def test_copy_and_pickle(self) -> None:
        for made in (pair[int](1, 2), config(1.0)):
            assert copy.deepcopy(made) == made
            assert copy.copy(made) == made
            assert pickle.loads(pickle.dumps(made)) == made
        assert [f.name for f in fields(Pair)] == ["left", "right"]


class TestInheritance:
    def test_type_argument_for_the_parent(self) -> None:
        @dataclass(frozen=True)
        class Ints(Pair[int]):
            third: str = ""

        @dataclass(frozen=True)
        class Lists(Pair[list[T]]):
            pass

        ints: Any = Ints
        lists: Any = Lists
        ints(1, 2, "a")
        lists[int]([1], [2])
        for wrong in ((1, "a"), (1, 2, 3)):
            with pytest.raises(AnnotationError):
                ints(*wrong)
        with pytest.raises(AnnotationError):
            lists[int]([1], ["a"])

    def test_field_with_another_type(self) -> None:
        @dataclass
        class Child(Config):
            name: int = 0  # type: ignore[assignment]  # pyright: ignore

        cls: Any = Child
        cls(1.0, 1)
        with pytest.raises(AnnotationError):
            cls(1.0, "a")

    def test_sizes_of_methods(self) -> None:
        @dataclass
        class Model(TypedDataclass[N]):
            weights: Vector[N]

            @enforce_types
            def predict(self, x: Vector[N]) -> float:
                return float(self.weights @ x)

        model: Any = Model
        model[Literal[2]](np.ones(2)).predict(np.ones(2))
        with pytest.raises(DimensionError):
            model[Literal[2]](np.ones(2)).predict(np.ones(3))


class TestInsideOthers:
    def test_nested(self) -> None:
        @dataclass
        class Outer(TypedDataclass[T]):
            inner: Pair[T]
            many: list[Pair[T]] = field(default_factory=list[Any])
            settings: Config | None = None

        cls: Any = Outer
        cls[int](pair(1, 2), [pair(3, 4)], config(1.0))
        cases: list[tuple[Any, ...]] = [
            (pair("a", "b"),),
            (pair(1, 2), [pair("a", 1)]),
            (pair(1, 2), [], pair(1, 2)),
            (1,),
        ]
        for wrong in cases:
            with pytest.raises(TypeError):
                cls[int](*wrong)

    def test_sizes_are_shared_with_the_outer_one(self) -> None:
        @dataclass
        class Outer(TypedDataclass[N]):
            batch: Batch[N]
            weights: Vector[N]

        cls: Any = Outer
        cls(make_batch(), np.zeros(4))
        with pytest.raises(SizeError):
            cls(make_batch(), np.zeros(5))

    def test_in_a_function(self) -> None:
        @enforce_types
        def func(x: Pair[int], b: Batch[N], v: Vector[N] | None = None) -> None: ...

        call: Any = func
        call(pair(1, 2), make_batch(), np.zeros(4))
        with pytest.raises(AnnotationError):
            call(pair(1, "a"), make_batch())
        with pytest.raises((SizeError, DimensionError)):
            call(pair(1, 2), make_batch(), np.zeros(5))

    def test_size_from_a_list_or_number(self) -> None:
        """Any field may say it, also one with sizes inside."""

        @dataclass
        class Rows(TypedDataclass[N]):
            rows: list[Vector[N]]

        @enforce_types
        def func(rows: Rows[N], v: Vector[N]) -> None: ...

        rows: Any = Rows
        call: Any = func
        call(rows([np.zeros(3)]), np.zeros(3))
        with pytest.raises(DimensionError):
            call(rows([np.zeros(3)]), np.zeros(4))

    def test_checked_again_for_another_type(self) -> None:
        @dataclass
        class Tree(TypedDataclass[T]):
            value: T
            children: "list[Tree[T]]" = field(default_factory=list[Any])

        tree: Any = Tree
        tree[int](1, [tree(2, [tree(3)]), tree[int](4)])
        for wrong in (tree(2, [tree("a")]), tree[str]("a"), tree[Any]("a")):
            with pytest.raises(AnnotationError):
                tree[int](1, [wrong])

    def test_long_chain(self) -> None:
        @dataclass
        class Link(TypedDataclass[T]):
            value: T
            next: "Link[T] | None" = None

        cls: Any = Link
        chain = None
        for value in range(2000):
            chain = cls(value, chain)
        typed = None
        for value in range(2000):
            typed = cls[int](value, typed)
        for wrong in (cls, cls[int]):
            with pytest.raises(AnnotationError):
                wrong(1, 2)


class TestCheckers:
    @pytest.mark.parametrize("checker", ["builtin", "beartype", "typeguard"])
    def test_choice(self, checker: str) -> None:
        @dataclass
        class Point(TypedDataclass[T, N], checker=checker):
            x: T
            y: int
            v: Vector[N]

        cls: Any = Point
        cls[int, int](1, 2, np.zeros(3))
        for wrong in ((1, "a", np.zeros(3)), ("a", 1, np.zeros(3))):
            with pytest.raises(AnnotationError):
                cls[int, int](*wrong)
        with pytest.raises(DimensionError):
            cls[int, Literal[2]](1, 2, np.zeros(3))

    def test_rules_and_subclasses(self) -> None:
        @dataclass
        class Strict(TypedDataclass, rules=Rules(bool_as_int=False)):
            x: int

        @dataclass(slots=True)
        class Child(Strict):
            y: int = 0

        @dataclass
        class Loose(Strict, rules=Rules()):
            pass

        for cls in (Strict, Child):
            cls(1)
            with pytest.raises(AnnotationError):
                cls(True)
        Loose(True)

    def test_no_checker(self) -> None:
        @dataclass
        class Sizes(TypedDataclass[N], checker=None):
            x: Vector[N]
            y: str

        cls: Any = Sizes
        cls(np.zeros(2), 1)
        with pytest.raises(DimensionError):
            cls[Literal[3]](np.zeros(2), 1)

    def test_wrong_checker(self) -> None:
        with pytest.raises(ConfigError, match="beartype"):

            class Wrong(TypedDataclass, checker="beartyp"): ...

    def test_turned_off(self) -> None:
        with RuntimeOptions.scoped(validate=False):
            config("a")
            pair[int]("a", "b")


class TestSettingFields:
    """The type is checked, and sizes only against those that the type arguments give."""

    def test_type(self) -> None:
        made = config(1.0)
        made.rate = 2
        made.layers = [1]
        for name, wrong in (("rate", "a"), ("layers", ["a"]), ("name", None)):
            before = getattr(made, name)
            with pytest.raises(AnnotationError, match=f"field `{name}`"):
                setattr(made, name, wrong)
            assert getattr(made, name) is before

    def test_type_argument(self) -> None:
        @dataclass
        class Box(TypedDataclass[T]):
            value: T

        box: Any = Box
        made = box[int](1)
        made.value = 2
        with pytest.raises(AnnotationError):
            made.value = "a"
        box(1).value = "a"  # Can be anything

        @dataclass
        class Ints(Box[int]): ...

        ints: Any = Ints(1)
        with pytest.raises(AnnotationError):
            ints.value = "a"

    def test_sizes(self) -> None:
        @dataclass
        class Rows(TypedDataclass[N]):
            x: TypedNDArray[tuple[N, Literal[2]], np.dtype[np.float64]]
            y: Vector[N]
            more: "list[Vector[N]] | None" = None

        rows: Any = Rows
        made = rows(np.zeros((4, 2)), np.zeros(4))
        made.x = np.zeros((5, 2))  # One after the other
        made.y = np.zeros(5)
        with pytest.raises(DimensionError):
            made.x = np.zeros((5, 3))
        with pytest.raises(DTypeError):
            made.x = np.zeros((5, 2), int)
        with pytest.raises(DimensionError):
            made.more = [np.zeros(1), np.zeros(2)]

        given = rows[Literal[4]](np.zeros((4, 2)), np.zeros(4))
        given.y = np.ones(4)
        with pytest.raises(DimensionError):
            given.y = np.zeros(5)

    @pytest.mark.parametrize("slots", [False, True])
    def test_own_post_init(self, slots: bool) -> None:
        class Computed(TypedDataclass):
            x: list[int]
            y: int = field(init=False)
            z: int = field(init=False)

            def __post_init__(self) -> None:
                self.x = list(self.x)  # May have been a tuple
                self.y = len(self.x)
                TypedDataclass.__post_init__(self)

        decorate: Any = dataclass
        cls = decorate(slots=slots)(Computed)
        made = cls((1, 2))
        assert (made.x, made.y) == ([1, 2], 2)
        for name in ("x", "y", "z"):  # The last one has no value yet
            with pytest.raises(AnnotationError):
                setattr(made, name, "a")
        made.z = 1

    @pytest.mark.parametrize("slots", [False, True])
    def test_copies(self, slots: bool) -> None:
        cls: Any = dataclass(slots=slots)(type("Point", (TypedDataclass,), {
            "__annotations__": {"x": int}, "__module__": __name__,
        }))  # fmt: skip
        for made in (copy.copy(cls(1)), copy.deepcopy(cls(1))):
            with pytest.raises(AnnotationError):
                made.x = "a"

    def test_nothing_is_added_to_the_object(self) -> None:
        """So ``Config(**vars(config))`` works."""
        made = config(1.0)
        made.rate = 2.0
        assert vars(made) == {"rate": 2.0, "name": "a", "layers": []}

    def test_other_attributes(self) -> None:
        made = config(1.0)
        made.other = "a"
        assert made.other == "a"

    def test_default(self) -> None:
        @dataclass
        class Optional(TypedDataclass):
            value: int = None  # type: ignore[assignment]  # pyright: ignore

        made: Any = Optional(1)
        made.value = None

    def test_frozen(self) -> None:
        made = pair[int](1, 2)
        with pytest.raises(FrozenInstanceError):
            made.left = 3

    def test_rules_and_checker(self) -> None:
        @dataclass
        class Strict(TypedDataclass, rules=Rules(bool_as_int=False)):
            x: int

        @dataclass
        class Nothing(TypedDataclass, checker=None):
            x: int

        made: Any = Strict(1)
        with pytest.raises(AnnotationError):
            made.x = True
        made = Nothing(1)
        made.x = "a"

    def test_turned_off(self) -> None:
        made = config(1.0)
        with RuntimeOptions.scoped(validate=False):
            made.rate = "a"


HEADER = """
from dataclasses import dataclass
from typing import *
from typingkit.core import *
"""
STYLES = ["plain", "quoted", "future"]


def new_module(monkeypatch: pytest.MonkeyPatch, name: str) -> dict[str, Any]:
    """The names of a module to run code in. ``dataclass`` looks for it by its name."""
    module = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    return vars(module)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("slots", [True, False])
def test_local_names_in_annotations(
    style: str, slots: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    quote = '"' if style == "quoted" else ""
    future = "from __future__ import annotations" if style == "future" else ""
    source = f"""{future}{HEADER}
def make():
    class Good: ...
    @dataclass(slots={slots})
    class Parent[T: int](TypedDataclass[T]):
        x: {quote}SizedList[T, Good]{quote}
        next: "Parent[T] | None" = None
    return Good, Parent
Item, Parent = make()
class Good: ...
@dataclass
class Child[S: int](Parent[S]):
    y: {quote}SizedList[S, Good]{quote} = None
Other = Good
"""
    names = new_module(monkeypatch, "local_names")
    exec(compile(source, "local_names", "exec", dont_inherit=True), names)
    good, other = names["Item"], names["Other"]
    parent, child = names["Parent"], names["Child"]
    parent([good()], parent([good()]))
    child([good()], None, [other()])
    for wrong in ([1], [other()]):
        with pytest.raises(Exception, match="expected 'Good'"):
            parent(wrong)
    with pytest.raises(Exception, match="expected 'Good'"):
        child([good()], None, [good()])
    with pytest.raises(SizeError):
        child([good()], None, [other(), other()])


@pytest.mark.parametrize("style", STYLES)
def test_missing_name(style: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if style == "plain" and sys.version_info < (3, 14):
        return
    quote = '"' if style == "quoted" else ""
    future = "from __future__ import annotations" if style == "future" else ""
    names = new_module(monkeypatch, "missing_name")
    source = f"{future}{HEADER}\n@dataclass\nclass A(TypedDataclass):\n    x: {quote}Missing{quote}\n"
    exec(compile(source, "missing_name", "exec", dont_inherit=True), names)
    for _ in range(2):
        with pytest.raises(NameError, match="Missing") as info:
            names["A"](1)
        assert "In the fields of A" in info.value.__notes__
        assert "TYPE_CHECKING" in info.value.__notes__[-1]
    names["Missing"] = int
    names["A"](1)
    with pytest.raises(AnnotationError):
        names["A"]("a")


def test_field_named_like_its_type(monkeypatch: pytest.MonkeyPatch) -> None:
    source = """
from datetime import date
@dataclass
class Event(TypedDataclass):
    date: "date | None" = None
    int: "int" = 0
"""
    names = new_module(monkeypatch, "same_name")
    exec(HEADER + source, names)
    names["Event"](names["date"](2026, 1, 1), 1)
    with pytest.raises(AnnotationError):
        names["Event"](1)


def test_arguments_are_not_kept_alive() -> None:
    class Value: ...

    value = Value()
    ref = weakref.ref(value)
    with pytest.raises(AnnotationError):
        config(1.0, name=value)
    pair[Value](value, value)
    del value
    gc.collect()
    assert ref() is None


# ── Final ─────────────────────────────────────────────────────────────────────


@dataclass
class Fixed(TypedDataclass[T]):
    size: Final[int]
    items: Final[list[T]] = field(default_factory=list)  # type: ignore[misc]
    total: Final[int] = field(init=False)
    anything: Final = 3
    noted: Annotated[Final[str], "a note"] = ""  # type: ignore[valid-type]
    free: int = 0

    def __post_init__(self) -> None:
        self.total = 2  # type: ignore[misc]
        super().__post_init__()


@dataclass(slots=True)
class FixedSlots(TypedDataclass):
    size: Final[int]


@pytest.mark.parametrize("make", [Fixed, Fixed[int], FixedSlots])
def test_final_is_set_once(make: Any) -> None:
    for _ in range(20):
        fixed = make(1)
        for name in (
            fixed.__slots__ if make is FixedSlots else ("size", "items", "total")
        ):
            with pytest.raises(FrozenInstanceError, match=f"field `{name}`.* is Final"):
                setattr(fixed, name, getattr(fixed, name))
        assert fixed.size == 1


def test_type_in_final_is_checked() -> None:
    wrong: Any = "a"
    for _ in range(20):
        fixed = Fixed[int](1, [2], 5, "b")
        fixed.free = 3
        with pytest.raises(AnnotationError, match="field `free`"):
            fixed.free = wrong
        with pytest.raises(AnnotationError, match="field `size`"):
            Fixed(wrong)
        with pytest.raises(AnnotationError, match="field `items`"):
            Fixed[int](1, ["a"])  # type: ignore[list-item]
        with pytest.raises(AnnotationError, match="field `noted`"):
            Fixed(1, noted=1)  # type: ignore[arg-type]


def test_final_that_is_not_checked() -> None:
    fixed = Fixed[int](1)
    with RuntimeOptions.scoped(validate=False):
        fixed.size = 2  # type: ignore[misc]
    assert fixed.size == 2
    copied = pickle.loads(pickle.dumps(copy.deepcopy(fixed)))
    assert copied == replace(fixed) == fixed


def test_final_array() -> None:
    @dataclass
    class Fit(TypedDataclass[N]):
        x: Final[TypedNDArray[tuple[N]]]  # type: ignore[misc]
        y: Final[TypedNDArray[tuple[N]]]  # type: ignore[misc]

    x: Any = np.ones(2)
    for _ in range(20):
        fit: Any = Fit(x, x)
        with pytest.raises(SizeError):
            Fit(x, TypedNDArray(np.ones(3)))
        with pytest.raises(FrozenInstanceError):
            fit.x = x

"""
PyTrees
=======
Nested containers with something at the end of each branch, such as the parameters of a
model. ``typingkit.core._binding`` checks them, with what is read here.
"""
# src/typingkit/core/_tree.py

# pyright: reportPrivateUsage = false

import sys
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Hashable, Iterable, Iterator
from functools import lru_cache
from types import EllipsisType, NoneType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    TypeVarTuple,
    Unpack,
    cast,
    get_args,
    get_origin,
    override,
)

from typing_extensions import TypeAliasType, TypeVar

from typingkit.core._dims import Found
from typingkit.core._parsed import Parsed, _parse, register_reader
from typingkit.core._validators import StructureError
from typingkit.core.generics import (
    _substitute,
    _with_args,
    is_unpacked,
    packed,
    typevar_bound,
    unwrap_annotation,
)

T = TypeVar("T")
_LeafT = TypeVar("_LeafT", default=Any)
_StructureT = TypeVar("_StructureT", default=Any)

# ── Types ─────────────────────────────────────────────────────────────────────

if TYPE_CHECKING:
    # They can't say what is a tree, as other libraries register classes for them
    PyTree = TypeAliasType("PyTree", Any, type_params=(_LeafT, _StructureT))
else:

    class PyTree(Generic[_LeafT, _StructureT]):
        """
        Nested containers in which everything at the end of a branch is of one type:

            PyTree[float]  # Such as {"a": 1.0, "b": [2.0, 3.0]}
            PyTree[TypedNDArray[tuple[N]], S]  # Others with S have the same structure

        - ``list``, ``tuple``, ``dict``, ``deque``, their variants in ``collections`` and
          named tuples are looked into, and also what is registered with JAX, with
          PyTorch, or with ``register_pytree_node``. Not other subclasses of those
        - ``None`` is an empty tree, as for JAX
        - The structure may be that of ``S``, with something below: ``tuple[S, T]`` has
          that of ``T`` at each leaf of ``S``, and ``tuple[S, Any]`` anything.
          ``tuple[Any, S]`` ends in ``S`` everywhere
        - Type checkers see ``Any``
        """

        def __new__(cls, *_: Any, **__: Any) -> Any:
            raise TypeError("PyTree is only for annotations. Any value can be one")


type PerLeaf[*Ts] = tuple[*Ts]
"""
Sizes that each leaf of a ``PyTree`` has for itself, as in ``tuple[*PerLeaf[*Shape]]``. The
leaves at the same place in other trees have to have the same:

    type Params[S] = PyTree[TypedNDArray[tuple[*PerLeaf[*Shape]]], S]

    @enforce_types
    def step(params: Params[S], gradients: Params[S]) -> Params[S]: ...
"""


# ── Structure ─────────────────────────────────────────────────────────────────


class Structure(NamedTuple):
    """What a tree is made of, without its leaves. Equal for the same structure."""

    kind: type | None
    """The class of a container. None for a leaf."""
    data: Hashable = ()
    """What else says how it is made, such as the keys of a ``dict``."""
    labels: tuple[str, ...] = ()
    """Where each of the children is, as in Python."""
    children: "tuple[Structure, ...]" = ()

    @override
    def __repr__(self) -> str:
        if self.kind is None:
            return "*"
        if self.kind is NoneType:
            return "None"
        if self.kind in _DICTS:
            pairs = zip(self.labels, self.children)
            inside = ", ".join(f"{label[1:-1]}: {child}" for label, child in pairs)
            text = f"{{{inside}}}"
            return text if self.kind is dict else f"{self.kind.__name__}({text})"
        inside = ", ".join(map(str, self.children))
        if self.kind is list:
            return f"[{inside}]"
        if self.kind is tuple:
            return f"({inside},)" if len(self.children) == 1 else f"({inside})"
        return f"{self.kind.__name__}({inside})"


_LEAF = Structure(None)

_DICTS = (dict, OrderedDict, defaultdict)
_SEQUENCES = (list, tuple, deque)

type _Node = tuple[Hashable, Iterable[str], Iterable[Any]]
"""What a container has as ``data``, ``labels`` and ``children``."""

_registered: dict[type, Callable[[Any], tuple[Iterable[Any], Hashable]]] = {}


def register_pytree_node(
    cls: type[T], flatten: Callable[[T], tuple[Iterable[Any], Hashable]], /
) -> None:
    """
    Have ``PyTree`` look into objects of ``cls``. ``flatten`` gives what is in one, and
    something that is equal for those with the same structure:

        register_pytree_node(Layer, lambda layer: ((layer.weights, layer.bias), None))

    Isn't needed for what is registered with JAX or PyTorch.
    """
    if not isinstance(cast(Any, cls), type) or not callable(flatten):
        raise TypeError(
            f"register_pytree_node takes a class and a function, got {cls!r}, {flatten!r}"
        )
    _registered[cls] = flatten


def _by_index(children: Iterable[Any]) -> tuple[Iterable[str], Iterable[Any]]:
    children = tuple(children)
    return [f"[{index}]" for index in range(len(children))], children


def _node_of(value: Any) -> _Node | None:
    """What is in ``value``, or None if it is a leaf."""
    tp: Any = cast(Any, type)(value)
    if tp in _registered:
        children, data = _registered[tp](value)
        return data, *_by_index(children)
    if tp in _SEQUENCES:
        return len(value), *_by_index(value)
    if tp in _DICTS:
        keys: Iterable[Any] = value
        try:
            keys = sorted(keys)  # The order says nothing about the structure
        except TypeError:
            pass
        keys = tuple(keys)
        return keys, [f"[{key!r}]" for key in keys], [value[key] for key in keys]
    if tp is NoneType:
        return (), (), ()
    names: Iterable[str] | None = getattr(tp, "_fields", None)
    if names is not None and issubclass(tp, tuple):
        return tuple(names), [f".{name}" for name in names], value
    return _node_of_torch(value, tp) or _node_of_jax(value, tp)


def _node_of_torch(value: Any, tp: Any) -> _Node | None:
    # Not public, but there is nothing else that tells what is registered
    module: Any = sys.modules.get("torch.utils._pytree")
    node = getattr(module, "SUPPORTED_NODES", {}).get(tp)
    if node is None:
        return None
    children, context = node.flatten_fn(value)
    return context, *_by_index(children)


_NO_NODES = {
    "builtins",
    "numpy",
    "torch",
    "jaxlib",
}  # None of the classes in these is one


def _node_of_jax(value: Any, tp: Any) -> _Node | None:
    jax: Any = sys.modules.get("jax.tree_util")
    if jax is None or tp.__module__.partition(".")[0] in _NO_NODES:
        return None

    def is_inside(other: Any) -> bool:
        return other is not value

    found, structure = jax.tree_flatten_with_path(value, is_leaf=is_inside)
    if len(found) == 1 and not found[0][0]:
        return None
    return structure, [jax.keystr(path) for path, _ in found], [c for _, c in found]


def flatten(
    value: Any, is_leaf: Callable[[Any], bool] | None
) -> tuple[list[tuple[str, Any]], Structure]:
    """
    The leaves of ``value`` with their paths, and its structure. Doesn't look into
    containers that ``is_leaf`` says are leaves themselves.
    """
    leaves: list[tuple[str, Any]] = []

    def visit(value: Any, path: str) -> Structure:
        node = _node_of(value)
        if node is None or (is_leaf is not None and is_leaf(value)):
            leaves.append((path, value))
            return _LEAF
        data, labels, children = node
        labels = tuple(labels)
        inside = [visit(c, path + label) for c, label in zip(children, labels)]
        return Structure(type(value), data, labels, tuple(inside))

    return leaves, visit(value, "")


# ── Reading annotations ───────────────────────────────────────────────────────

type Part = TypeVar | EllipsisType
"""A TypeVar for a structure, or ``...`` for any."""


class Tree(Parsed):
    """``PyTree[...]``. The ``Call`` checks its leaves, as those may be anything."""

    size_error: ClassVar[type[Exception]] = StructureError

    def __init__(self, annotation: Any) -> None:
        super().__init__(annotation)
        leaf, structure = (*get_args(annotation), Any)[:2]
        self.leaf: Any = leaf
        self.parts: tuple[Part, ...] = _read_structure(structure)
        self.is_per_leaf: bool = _has_per_leaf(self.leaf)
        # What the ``Call`` needs for a leaf, by its path if each has sizes of its own
        self.leaves: dict[str, Any] = {}

    @property
    @override
    def dims(self) -> tuple[Any, ...]:
        dims: list[Any] = [part for part in self.parts if part is not Ellipsis]
        todo, seen = [self.leaf], list[Any]()
        while todo:
            tp = unwrap_annotation(todo.pop())
            if any(tp is other for other in seen):  # Aliases may contain themselves
                continue
            seen.append(tp)
            parsed = None if get_origin(tp) is None else _parse(tp)
            if parsed is not None:
                dims.extend(parsed.dims)
            else:
                todo.extend(get_args(tp))
        return tuple(dims)

    @override
    def accepts(self, value: Any) -> bool:
        return True

    @override
    def check(self, value: Any) -> Iterable[Found]:
        return ()

    def leaf_type(self, path: str) -> Any:
        """The type of the leaf at ``path``."""
        return _for_leaf(self.leaf, path) if self.is_per_leaf else self.leaf


def _read_structure(structure: Any) -> tuple[Part, ...]:
    structure = unwrap_annotation(structure)
    if structure is Any:
        return ()
    is_several = get_origin(structure) is tuple
    parts = tuple(
        Ellipsis if part is Any or part is Ellipsis else part
        for part in map(
            unwrap_annotation, get_args(structure) if is_several else (structure,)
        )
    )
    if not parts or not all(p is Ellipsis or isinstance(p, TypeVar) for p in parts):
        raise TypeError(
            "The structure of a PyTree has to be a TypeVar such as S, or a tuple of"
            + f" those and Any, such as tuple[S, T] or tuple[S, Any]. Got {structure!r}"
        )
    return () if set(parts) == {Ellipsis} else parts


def _read_tree(annotation: Any) -> Tree | None:
    return Tree(annotation) if get_origin(annotation) is PyTree else None


register_reader(_read_tree)


def _has_per_leaf(tp: Any) -> bool:
    todo, seen = [tp], list[Any]()
    while todo:
        tp = todo.pop()
        if get_origin(tp) is PerLeaf:
            return True
        tp = unwrap_annotation(tp)
        if any(tp is other for other in seen):
            continue
        seen.append(tp)
        todo.extend(_arguments_of(tp))
    return False


def _arguments_of(tp: Any) -> tuple[Any, ...]:
    return (packed(tp),) if is_unpacked(tp) else get_args(tp)


def _for_leaf(tp: Any, path: str) -> Any:
    """``tp`` with other TypeVars in ``PerLeaf``, which are only for ``path``."""
    if get_origin(tp) is PerLeaf:
        own = {variable: _own(variable, path) for variable in _variables(get_args(tp))}
        return _substitute(tp, own)
    if not _has_per_leaf(tp):
        return tp
    if is_unpacked(tp):
        return cast(Any, Unpack)[_for_leaf(packed(tp), path)]
    tp = unwrap_annotation(tp)
    if get_origin(tp) is PerLeaf:
        return _for_leaf(tp, path)
    return _with_args(tp, tuple(_for_leaf(arg, path) for arg in get_args(tp)))


def _variables(args: Iterable[Any]) -> Iterator[Any]:
    for arg in args:
        if isinstance(arg, (TypeVar, TypeVarTuple)):
            yield arg
        else:
            yield from _variables(_arguments_of(arg))


@lru_cache(maxsize=100_000)  # Has to give the same ones for all trees in a call
def _own(variable: Any, path: str) -> Any:
    name = f"{variable.__name__} at {path}" if path else variable.__name__
    # Type checkers only allow a name that is written there
    if isinstance(variable, TypeVarTuple):
        return cast(Any, TypeVarTuple)(name)
    return cast(Any, TypeVar)(name, bound=typevar_bound(variable))

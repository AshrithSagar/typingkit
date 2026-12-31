"""
Typed strategies
=======
Needs the ``hypothesis`` extra: ``pip install "typingkit[hypothesis]"``.

Makes random values from types, to test a function with those that its annotations allow:

    @given(arguments(multiply))
    def test_multiply(arguments: dict[str, Any]) -> None:
        multiply(**arguments)

Hypothesis tries many, and shows the simplest ones that fail.
"""
# src/typingkit/strategies.py

# pyright: reportPrivateUsage = false

import inspect
import sys
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import fields, is_dataclass
from types import NoneType
from typing import (
    Annotated,
    Any,
    TypeVarTuple,
    cast,
    get_args,
    get_origin,
)

from typing_extensions import TypeForm, TypeVar

try:
    from hypothesis import assume
    from hypothesis import strategies as st
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[hypothesis]"')
    raise

from typingkit._compat import is_union_origin, signature_of, subscript_origin
from typingkit.checkers._settings import defined_function
from typingkit.core._binding import Annotations, Call, find_sizes
from typingkit.core._dimexpr import DimExpr, computed_constraint, is_computed
from typingkit.core._dims import (
    Broadcasting,
    BroadcastTo,
    Repeated,
)
from typingkit.core._matching import _COLLECTION_TYPES, _MAPPING_TYPES
from typingkit.core._overloads import find_overloads
from typingkit.core._parsed import _is_container, _is_numpy_array
from typingkit.core._plain import PlainTypes, Scope, by_name, is_fixed_tuple
from typingkit.core._validators import LengthConstraint, length_constraint
from typingkit.core._values import is_ruled
from typingkit.core.dataclass import _hints_of
from typingkit.core.generics import (
    RuntimeGeneric,
    get_runtime_args,
    is_unpacked,
    read_annotations,
    typevar_bound,
    unwrap_annotation,
)
from typingkit.core.sizes import SizeRange

__all__ = ["arguments", "from_type"]

T = TypeVar("T")

_SIZES: st.SearchStrategy[int] = st.integers(1, 5)
_ANY: st.SearchStrategy[Any] = st.none() | st.booleans() | st.integers() | st.text()
_MOST_ITEMS = 3  # Of what may have any number of them


def from_type(
    tp: TypeForm[T],  # type: ignore[valid-type]
    /,
    *,
    sizes: st.SearchStrategy[int] = _SIZES,
) -> st.SearchStrategy[T]:
    """
    A strategy for values of the type ``tp``, such as ``TypedNDArray[tuple[N, N]]``.

    Equal TypeVars have the same size, and one dtype. ``sizes`` is for those that can be
    anything. Types that aren't typingkit's come from ``hypothesis.strategies.from_type``.
    """

    @st.composite
    def values(draw: Any) -> Any:
        return _Maker(draw, sizes, (tp,), {}).make(tp)

    return values()


def arguments(
    func: Callable[..., Any],
    given: Mapping[str, st.SearchStrategy[Any]] | None = None,
    /,
    *,
    sizes: st.SearchStrategy[int] = _SIZES,
) -> st.SearchStrategy[dict[str, Any]]:
    """
    A strategy for the arguments of ``func``, by name, which fit its annotations:

        @given(arguments(train, {"rate": st.floats(0, 1)}))
        def test_train(arguments: dict[str, Any]) -> None:
            train(**arguments)

    - Sizes and dtypes with the same TypeVar are the same in all of them. ``sizes`` is for
      those that can be anything
    - ``given`` has strategies for parameters that should have others, or have no annotation
    - A parameter with a default is left out sometimes, and ``*args`` and ``**kwargs`` always
    - If there are overloads, the arguments are for one of these
    - For a method, give that of an instance, as in ``arguments(model.fit)``. Then the
      sizes that this has already count too
    """
    strategies = dict(given or {})
    signatures = find_overloads(func) or [func]
    is_method = inspect.ismethod(func)
    unknown = strategies.keys() - signature_of(func).parameters.keys()
    if unknown:
        raise TypeError(f"{_name_of(func)} has no parameter {min(unknown)!r}")

    @st.composite
    def values(draw: Any) -> dict[str, Any]:
        signature = draw(st.sampled_from(signatures))
        defined = defined_function(signature)
        type_params = by_name(defined.__type_params__)
        hints = read_annotations(defined, include_extras=True, names=type_params)
        parameters = list(signature_of(signature).parameters.values())
        if is_method and signature is not func:
            del parameters[0]  # The overloads aren't bound to the instance
        taken = [hints[p.name] for p in parameters if p.name in hints]
        maker = _Maker(draw, sizes, taken, type_params)
        if is_method:
            maker.start_with(cast(Any, func).__self__, defined)
        found: dict[str, Any] = {}
        for p in parameters:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            if p.default is not p.empty and draw(st.booleans()):
                continue
            if p.kind is p.POSITIONAL_ONLY:
                raise TypeError(
                    f"The parameter {p.name!r} of {_name_of(func)} can't be given by name"
                )
            if p.name in strategies:
                found[p.name] = draw(strategies[p.name])
            elif p.name in hints:
                found[p.name] = maker.make(hints[p.name])
            else:
                raise TypeError(
                    f"The parameter {p.name!r} of {_name_of(func)} has no annotation."
                    + f" Give a strategy for it, as in {{{p.name!r}: ...}}"
                )
        return found

    return values()


def _name_of(func: Any) -> str:
    return f"{getattr(func, '__name__', func)}(...)"


class _Maker:
    """Makes values that go together, as those for one call do."""

    def __init__(
        self,
        draw: Callable[[st.SearchStrategy[Any]], Any],
        sizes: st.SearchStrategy[int],
        types: Iterable[Any],
        type_params: Mapping[str, Any],
    ) -> None:
        self.draw: Callable[[st.SearchStrategy[Any]], Any] = draw
        self.sizes: st.SearchStrategy[int] = sizes
        # The size of each TypeVar, or several for a TypeVarTuple
        self.known: dict[Any, Any] = {}
        # What others stand for
        self.types: dict[Any, Any] = {}
        self.dtypes: dict[Any, Any] = {}
        # Those that are a size as an argument too, as in ``n: N``
        scope = Scope({}, type_params)
        annotations = Annotations(scope)
        checked = [annotations.checked(tp, True) for tp in types]
        self.numbers: set[Any] = set(find_sizes(checked, scope))

    def start_with(self, owner: Any, defined: Any) -> None:
        """Have the sizes of an instance, for a method that is ``defined`` in its class."""
        where = (
            defined.__module__ or "builtins",
            defined.__qualname__.rpartition(".")[0],
        )
        self.known.update(Call("", owner, where).class_context)

    # ── Types ─────────────────────────────────────────────────────────────────

    def make(self, tp: Any, is_single: bool = True) -> Any:
        """
        A value for ``tp``. ``is_single`` says that it isn't one of several, in which a
        TypeVar is any number, as in ``list[N]``.
        """
        tp = unwrap_annotation(tp, is_ruled)
        origin = get_origin(tp)
        if isinstance(tp, TypeVar):
            return self._for_typevar(tp, is_single)
        if tp is Any or tp is object:
            return self.draw(_ANY)
        if tp is None or tp is NoneType:
            return None
        rules: tuple[Any, ...] = ()
        inside = tp
        if origin is Annotated:
            rules = tp.__metadata__
            inside = unwrap_annotation(tp.__origin__)
        if _is_array(inside):
            from typingkit.numpy._typed._made import make_array

            return make_array(self, inside, tp if rules else None)
        if rules:
            return self._with_rules(inside, rules)
        if is_union_origin(origin):
            return self.make(self.draw(st.sampled_from(get_args(tp))), is_single)
        cls = tp if origin is None else origin
        if isinstance(cls, type) and is_dataclass(cls) and _has_own(cls):
            return self._dataclass(tp, cls)
        if _is_container(tp):
            return self._container(tp, cls)
        if isinstance(cls, type) and issubclass(cls, (DimExpr, SizeRange)):
            return self.size(tp)
        if self._is_plain(tp):
            return self.draw(st.from_type(tp))
        made = self._builtin(origin, get_args(tp), is_single)
        if made is _UNKNOWN:
            raise TypeError(f"Can't make a value for {tp}. Give a strategy for it")
        return made

    @staticmethod
    def _is_plain(tp: Any) -> bool:
        """Whether there is nothing in ``tp`` that only typingkit knows, nor a TypeVar."""
        types = PlainTypes(Scope())
        return types.replace(tp) is tp and not types.parsed and not _has_own(tp)

    def _for_typevar(self, typevar: TypeVar, is_single: bool) -> Any:
        if is_single and typevar in self.numbers:
            return self.size(typevar)
        # The same type each time, as in ``def swap(a: T, b: T)``
        if typevar not in self.types:
            bound = typevar_bound(typevar)
            choices = (int, str) if bound is Any else (bound,)
            choices = typevar.__constraints__ or choices
            self.types[typevar] = self.draw(st.sampled_from(choices))
        return self.make(self.types[typevar], False)

    def _with_rules(self, tp: Any, rules: tuple[Any, ...]) -> Any:
        """Hypothesis knows the rules of ``annotated-types``, but not all types."""
        from typingkit.core._values import follow

        ruled = subscript_origin(Annotated, (tp, *rules))
        if self._is_plain(tp) and not is_union_origin(get_origin(tp)):
            return self.draw(st.from_type(ruled))
        value = self.make(tp)
        assume(follow(value, ruled))
        return value

    def _builtin(self, origin: Any, args: tuple[Any, ...], is_single: bool) -> Any:
        if origin is tuple and not any(map(is_unpacked, args)):
            if is_fixed_tuple(args):
                return tuple([self.make(arg, is_single) for arg in args])
            return tuple(self._several(args[0]))
        if origin in _MAPPING_TYPES:
            keys, values = args
            return {k: self.make(values, False) for k in self._several(keys)}
        if origin in _COLLECTION_TYPES:
            items = self._several(args[0])
            build: Any = origin if origin in _BUILT_FROM_ITEMS else list
            return build(items)
        return _UNKNOWN

    def _several(self, tp: Any) -> list[Any]:
        count = self.draw(st.integers(0, _MOST_ITEMS))
        return [self.make(tp, False) for _ in range(count)]

    # ── typingkit's own ───────────────────────────────────────────────────────

    def _container(self, tp: Any, cls: Any) -> Any:
        length, *types = get_runtime_args(tp)
        count = self.size(length)
        first = types[0]
        if cls._runtime_view_of_ in (list, tuple, deque):
            return cls([self.make(first, False) for _ in range(count)])
        # The others have to be different from each other
        made: dict[Any, None] = {}
        for _ in range(10 * count):
            if len(made) == count:
                break
            made[self.make(first, False)] = None
        assume(len(made) == count)
        if len(types) == 1:
            return cls(made)
        return cls({key: self.make(types[1], False) for key in made})

    def _dataclass(self, tp: Any, cls: Any) -> Any:
        alias = None if tp is cls else tp
        hints = _hints_of(cls, alias, include_extras=True)
        used = [hints[field.name] for field in fields(cls) if field.init]
        # Without type arguments, its TypeVars have nothing to do with those around it
        maker = _Maker(self.draw, self.sizes, used, {})
        if alias is not None:
            maker.known, maker.types = self.known, self.types
            maker.dtypes = self.dtypes
        return tp(
            **{
                field.name: maker.make(hints[field.name])
                for field in fields(cls)
                if field.init
            }
        )

    # ── Sizes ─────────────────────────────────────────────────────────────────

    def size(self, dim: Any) -> int:
        """One for a single dimension, or for the length of a container."""
        dim = unwrap_annotation(dim)
        if isinstance(dim, TypeVar):
            if dim not in self.known:
                self.known[dim] = self.size(typevar_bound(dim))
            size: int = self.known[dim]
            return size
        if is_computed(dim):
            for variable in dim.__parameters__:
                self.size(variable)
            try:
                return self._allowed_by(computed_constraint(dim, self.known))
            except Exception:  # Such as for a Log that isn't an integer
                assume(False)
        return self._allowed_by(length_constraint(dim))

    def _allowed_by(self, allowed: LengthConstraint) -> int:
        if allowed is None:
            chosen: int = self.draw(self.sizes)
            return chosen
        low, high = self.draw(st.sampled_from(allowed))
        assume(high is None or high >= max(low, 0))
        low = max(low, 0)
        if low == high:
            return low  # type: ignore[no-any-return]
        size: int = self.draw(st.integers(low, low + 5 if high is None else high))
        return size

    def shape(self, dims: tuple[Any, ...]) -> tuple[int, ...]:
        """One for the flat ``dims``."""
        made: list[int] = []
        for dim in dims:
            if isinstance(dim, TypeVarTuple):
                made.extend(self._batch(dim))
            elif isinstance(dim, Repeated):
                count = self.draw(st.integers(0, 2))
                made.extend(self.size(dim.dim) for _ in range(count))
            elif isinstance(dim, BroadcastTo):
                made.extend(self._stretched(self.shape(dim.dims), can_be_shorter=True))
            elif isinstance(dim, Broadcasting):
                made.extend(self._stretched((self.size(dim.variable),)))
            else:
                made.append(self.size(dim))
        return tuple(made)

    def _batch(self, variable: Any) -> tuple[int, ...]:
        if variable not in self.known:
            count = self.draw(st.integers(0, 2))
            self.known[variable] = tuple(self.draw(self.sizes) for _ in range(count))
        sizes: tuple[int, ...] = self.known[variable]
        return sizes

    def _stretched(
        self, sizes: tuple[int, ...], can_be_shorter: bool = False
    ) -> tuple[int, ...]:
        """What can be broadcast to ``sizes``."""
        if can_be_shorter and sizes:
            sizes = sizes[self.draw(st.integers(0, len(sizes))) :]
        return tuple(1 if self.draw(st.booleans()) else size for size in sizes)


def _has_own(tp: Any, seen: tuple[Any, ...] = ()) -> bool:
    """Whether something of typingkit's is in ``tp``, also in the fields of a dataclass."""
    cls = get_origin(tp) or tp
    if _is_array(tp) or (isinstance(cls, type) and issubclass(cls, RuntimeGeneric)):
        return True
    inside: list[Any] = [*cast(Any, tp if isinstance(tp, list) else get_args(tp))]
    if isinstance(cls, type) and is_dataclass(cls) and cls not in seen:
        seen = *seen, cls  # It may be in its own fields
        try:
            inside += _hints_of(cls).values()
        except Exception:  # Any, from code in annotations
            return False
    return any(_has_own(unwrap_annotation(arg), seen) for arg in inside)


_UNKNOWN: Any = object()
_BUILT_FROM_ITEMS = (set, frozenset, deque)


def _is_array(tp: Any) -> bool:
    if "numpy" not in sys.modules:
        return False
    if _is_numpy_array(tp):
        return True
    from typingkit.numpy import TypedNDArray
    from typingkit.numpy._typed._arrays import ArrayCheck

    cls = get_origin(tp) or tp
    return isinstance(cls, type) and issubclass(cls, (TypedNDArray, ArrayCheck))

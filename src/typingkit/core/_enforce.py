"""
Enforce types
=======
Checks every annotation of a function. ``typingkit.core._binding`` checks typingkit's own
types and binds their sizes, and a checker from ``typingkit.checkers`` checks the rest.
"""
# src/typingkit/core/_enforce.py

# pyright: reportPrivateUsage = false

import inspect
import sys
import warnings
from collections.abc import Callable
from functools import wraps
from typing import (
    Any,
    ParamSpec,
    Protocol,
    TypeVarTuple,
    cast,
    overload,
)

from typing_extensions import TypeVar

import typingkit.core._generators as _generators
import typingkit.core._pyrefly as _pyrefly
import typingkit.core._quick as _quick
from typingkit._compat import signature_of
from typingkit._environment import IS_DISABLED
from typingkit.checkers._backends import Backend, Known
from typingkit.checkers._rules import Checker, ConfigError, Rules
from typingkit.checkers._settings import (
    UNSET,
    backend_for,
    check_arguments,
    defined_function,
)
from typingkit.core._binding import (
    AnnotationError,
    Annotations,
    Call,
    Checked,
    find_sizes,
    outside_constructors,
)
from typingkit.core._instances import keys_of_class
from typingkit.core._names import NamesAround
from typingkit.core._options import RuntimeOptions
from typingkit.core._overloads import Fitting, Overloads, find_overloads
from typingkit.core._plain import (
    Scope,
    by_name,
)
from typingkit.core._quick import Parameter, quick_function
from typingkit.core._running import Running, codes_with_checks
from typingkit.core._self import mentions_self, replace_in_method
from typingkit.core._sizes import class_sizes, method_sizes
from typingkit.core.generics import (
    is_unpacked,
    packed,
    read_annotations,
    readable_annotations,
)

__all__ = [
    "AnnotationError",
    "enforce_types",
]

P = ParamSpec("P")  # ParamSpec for function parameters
R = TypeVar("R")  # TypeVar for return type


_KINDS: tuple[Callable[[Any], bool], ...] = (
    inspect.iscoroutinefunction,
    inspect.isgeneratorfunction,
    inspect.isasyncgenfunction,
)


class Function:
    """
    What to check in the calls of a function, read from its annotations once, and the
    checker for its types.
    """

    __slots__: tuple[str, ...] = (
        "func",
        "name",
        "defined_in",
        "is_method",
        "positional",
        "keywords",
        "parameters",
        "extra_args",
        "extra_kwargs",
        "result",
        "is_simple",
        "optional",
        "names",
        "report",
        "unread",
        "own_signature",
        "expected",
        "var_args",
        "var_kwargs",
        "packed",
        "packed_args",
        "check",
        "refusals",
        "backend",
        "by_position",
        "codes",
        "body_types",
        "result_type",
        "scope",
        "uses_self",
        "overloads",
    )

    def __init__(
        self,
        func: Callable[..., Any],
        checker: Checker | str | None,
        rules: Rules | None,
        names: dict[str, Any] | None = None,
        report: Callable[[Exception], None] | None = None,
        is_checked: bool = True,
        owner: Any = UNSET,
    ) -> None:
        # Whether there is a Self in the annotations. Then this is only for methods of the
        # class of ``owner``, the first argument
        self.uses_self: bool = False
        self.overloads: Overloads | None = None
        # Given the error of an annotation that can't be read. Else that is raised
        self.report: Callable[[Exception], None] | None = report
        # The parameters whose annotations can't be read
        self.unread: set[str] = set()
        self.func: Callable[..., Any] = func
        # Those around it, for annotations that are strings
        self.names: dict[str, Any] = names or {}
        # What the checker gets, and what to call it in errors, by name
        self.expected: dict[str, tuple[Any, str, Known]] = {}
        # The names of *args and **kwargs, if annotated, and which of those annotations
        # are for all of them together, as in *args: *tuple[int, str]
        self.var_args: str | None = None
        self.var_kwargs: str | None = None
        self.packed: set[str] = set()
        self.packed_args: Checked | None = None
        # Those that use ``check_type`` have more to do, see ``Running``
        self.codes: frozenset[int] = (
            codes_with_checks(func) if is_checked else frozenset()
        )
        self.body_types: Any = None  # Once it is used
        # The annotation of the result, for a generator
        self.result_type: Any = Any
        self.scope: Scope = Scope({}, {})
        # The module, and the name of the class there, if it is a method
        path: str = getattr(func, "__qualname__", "")
        self.defined_in: tuple[str, str] = (
            # With exec, functions may have none, but classes say this
            getattr(func, "__module__", None) or "builtins",
            path.rpartition(".")[0],
        )
        self.name: str
        hints: dict[str, Checked]
        self.name, hints = self._read(func, owner) if is_checked else ("", {})
        parameters = signature_of(func).parameters.values()
        self.positional: tuple[str, ...] = tuple(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        # The first argument is the instance if it isn't annotated
        first = self.positional[0] if self.positional else None
        self.is_method: bool = first == "self" or (
            first is not None and first not in hints and first not in self.unread
        )
        self.keywords: frozenset[str] = frozenset(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
        self.optional: frozenset[str] = frozenset(
            p.name for p in parameters if p.default is not p.empty
        )
        # By name, with the default, and what to call it in errors. The default of a
        # required one is None: the call itself raises the usual error if it is missing.
        self.parameters: dict[str, tuple[Checked, Any, str]] = {}
        # Those of *args and **kwargs describe each of them
        self.extra_args: tuple[str, Checked] | None = None
        self.extra_kwargs: Checked | None = None
        for p in parameters:
            if p.name not in hints:
                continue
            checked = hints[p.name]
            if not checked.is_checkable:
                continue
            if p.kind is p.VAR_POSITIONAL:
                self.extra_args = p.name, checked
            elif p.kind is p.VAR_KEYWORD:
                self.extra_kwargs = checked
            else:
                default = None if p.default is p.empty else p.default
                self.parameters[p.name] = checked, default, f"parameter `{p.name}`"
        self.result: Checked | None = hints.get("return")
        # After that, which says more if a name in an annotation is missing
        self.own_signature: inspect.Signature | None = _own_signature(func)
        backend = backend_for(func, checker, rules)
        self.backend: Backend | None = backend
        self.check: Checker | None = None
        self.refusals: tuple[type[Exception], ...] = ()
        if backend is not None:
            self.check, self.refusals = backend
        # For calls without anything about sizes, see ``check_simple``
        self.is_simple: bool = (
            not self.codes
            and not self.parameters
            and self.extra_args is None
            and self.extra_kwargs is None
            and self.packed_args is None
            and (self.result is None or not self.result.is_checkable)
        )
        self.by_position: tuple[tuple[Any, str, Known] | None, ...] = tuple(
            map(self.expected.get, self.positional)
        )

    def _read(
        self, func: Callable[..., Any], owner: Any
    ) -> tuple[str, dict[str, Checked]]:
        # The same function that the settings are for
        defined = defined_function(func)
        name: str = getattr(func, "__name__", None) or defined.__name__
        try:
            with outside_constructors():
                return name, self._read_hints(func, defined, owner)
        except NameError as error:
            error.add_note(f"In the annotations of {name}(...)")
            if error.name:
                error.add_note(_how_to_define(error.name))
            raise

    def _read_hints(self, func: Any, defined: Any, owner: Any) -> dict[str, Checked]:
        # Its own type parameters hide other names, which the first ones of 3.12 forget
        type_params = by_name(getattr(defined, "__type_params__", ()))
        names = {**self.names, **type_params}
        source = defined
        if symbols := _pyrefly.symbols_for(defined, names):
            names = {**names, **symbols}
            source = _pyrefly.with_annotations_of(defined)
        try:
            hints = read_annotations(source, include_extras=True, names=names)
        except Exception as error:
            if self.report is None:
                raise
            self.report(error)
            hints, self.unread = readable_annotations(source, names)
        if _pyrefly.shape_extensions() is not None:
            hints = {n: _pyrefly.without_pyrefly(hint) for n, hint in hints.items()}
        if any(is_kind(func) != is_kind(defined) for is_kind in _KINDS):
            # Says what is awaited or yielded, which a wrapper such as contextmanager
            # returns in another way
            hints.pop("return", None)

        parameters = signature_of(func).parameters
        if (
            owner is not UNSET
            and parameters
            and any(map(mentions_self, hints.values()))
        ):
            first = next(iter(parameters))
            replaced = replace_in_method(hints, first, owner, self.defined_in)
            if replaced is not None:
                hints, self.uses_self = replaced, True

        annotations = Annotations(
            Scope(
                {**getattr(defined, "__globals__", {}), **self.names},
                type_params,
            )
        )
        self.result_type, self.scope = hints.get("return", Any), annotations.scope
        checked: dict[str, Checked] = {}
        for name, hint in hints.items():
            kind = parameters[name].kind if name in parameters else None
            where = f"parameter `{name}`" if name in parameters else "return value"
            is_single = True
            if kind is inspect.Parameter.VAR_POSITIONAL:
                where, self.var_args = f"parameter `*{name}`", name
            elif kind is inspect.Parameter.VAR_KEYWORD:
                where, self.var_kwargs = f"parameter `**{name}`", name
            if name in (self.var_args, self.var_kwargs):
                if is_unpacked(hint):
                    self.packed.add(name)
                    hint = packed(hint)
                else:
                    is_single = False
            checked[name] = annotations.checked(hint, is_single)
            plain = checked[name].plain
            if not (plain is Any or plain is object or isinstance(plain, TypeVarTuple)):
                self.expected[name] = plain, where, Known(plain)
        sizes = find_sizes(checked.values(), annotations.scope)
        if self.codes:  # What is checked inside may have that size
            sizes = dict.fromkeys(sizes, True)
        annotations.sizes.update(sizes)
        if self.var_args in self.packed:
            self.packed_args = checked[self.var_args]
        return {name: c for name, c in checked.items() if name not in self.packed}

    def check_arguments(
        self, call: Call, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Check the sizes of the arguments, then what the checker is for."""
        try:
            if self.packed_args is not None:
                rest = args[len(self.positional) :]
                call.check(rest, self.packed_args, f"parameter `*{self.var_args}`")
            self._check_sizes(call, args, kwargs)
            if self.check is not None and self.expected:
                self._check_types(self.check, args, kwargs)
            call.looks.clear()  # The function may change the values
            return
        except Exception as error:
            refusal = error
        try:
            self._raise(refusal, args, kwargs)
        finally:
            # Its traceback leads back here, which would keep the arguments alive
            del refusal

    def _check_sizes(
        self, call: Call, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Check the sizes of the arguments."""
        arguments = dict(zip(self.positional, args))
        extra_kwargs = kwargs.keys() - self.keywords if kwargs else ()
        for name, value in kwargs.items():
            if name not in extra_kwargs:
                arguments[name] = value
        for name, (checked, default, where) in self.parameters.items():
            call.check(arguments.get(name, default), checked, where)
        if self.extra_args is not None:
            name, checked = self.extra_args
            for index, value in enumerate(args[len(self.positional) :]):
                call.check(value, checked, f"parameter `*{name}` item {index}")
        if self.extra_kwargs is not None:
            for name, value in kwargs.items():
                if name in extra_kwargs:
                    call.check(value, self.extra_kwargs, f"parameter `{name}`")
        call.check_computed()

    def check_simple(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        """Check the arguments if nothing is about sizes, for which no ``Call`` is needed."""
        check = self.check
        if check is None or not self.expected:
            return
        try:
            if kwargs or self.packed or len(args) > len(self.by_position):
                self._check_types(check, args, kwargs)
                return
            for value, expected in zip(args, self.by_position):
                if expected is not None and value not in expected[2]:
                    self._check_type(check, value, *expected)
            return
        except Exception as error:
            refusal = error
        try:
            self._raise(refusal, args, kwargs)
        finally:
            del refusal

    def check_simple_result(self, result: Any) -> None:
        """Give the result to the checker."""
        expected = self.expected.get("return")
        if self.check is not None and expected is not None:
            if result not in expected[2]:
                self._check_type(self.check, result, *expected)

    def _raise(
        self, refusal: Exception, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Raise ``refusal``, or Python's own error if the arguments don't match."""
        try:
            if self.own_signature is not None:
                try:
                    self.own_signature.bind(*args, **kwargs)
                except TypeError:
                    self.func(*args, **kwargs)  # Raises Python's own error
            raise refusal
        finally:
            # Its traceback leads back here, which would keep the arguments alive
            del refusal

    def _check_types(
        self, check: Checker, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        """Give the arguments to the checker, but not the defaults of others."""
        expected = self.expected
        for name, value in zip(self.positional, args):
            if name in expected:
                self._check_type(check, value, *expected[name])
        if self.var_args in expected:
            plain, where, known = expected[self.var_args]
            rest = args[len(self.positional) :]
            if self.var_args in self.packed:
                self._check_type(check, rest, plain, where, known)
            else:
                for position, value in enumerate(rest):
                    self._check_type(
                        check, value, plain, f"{where} item {position}", known
                    )
        for name, value in kwargs.items():
            if name in self.keywords:
                if name in expected:
                    self._check_type(check, value, *expected[name])
            elif self.var_kwargs in expected and self.var_kwargs not in self.packed:
                plain, _, known = expected[self.var_kwargs]
                self._check_type(check, value, plain, f"parameter `{name}`", known)
        if self.var_kwargs in self.packed and self.var_kwargs in expected:
            named = {k: v for k, v in kwargs.items() if k not in self.keywords}
            self._check_type(check, named, *expected[self.var_kwargs])

    def check_result(self, call: Call, result: Any, checked: Checked) -> None:
        """Check the sizes of the result, then what the checker is for."""
        if checked.is_checkable:
            call.check(result, checked, "return value")
            call.check_computed()
        self.check_simple_result(result)

    def quick(
        self, slowly: Callable[..., Any], finish: Callable[..., Any]
    ) -> Callable[..., Any] | None:
        """``slowly``, but faster for what is mostly given. See ``_quick``."""
        if self.var_args is not None or self.var_kwargs is not None:
            return None
        if self.check is None:
            known = dict[str, Known]()
        elif hasattr(self.check, "fits_by_type"):
            known = {name: expected[2] for name, expected in self.expected.items()}
        elif self.expected:
            return None  # Has to be called for each value
        else:
            known = {}
        positions = {name: i for i, name in enumerate(self.positional)}
        names = dict.fromkeys((*self.positional, *sorted(self.keywords)))
        parameters: list[Parameter] = []
        for name in names:
            checked, default, _ = self.parameters.get(name, (None, None, ""))
            if checked is not None or name in known:
                parameters.append(
                    Parameter(
                        name,
                        positions.get(name),
                        checked,
                        known.get(name),
                        name in self.optional,
                        default,
                    )
                )
        return quick_function(
            self.func,
            parameters,
            len(self.positional),
            None if self.result is None else (self.result, known.get("return")),
            self.defined_in if self.is_method else None,
            getattr(self.check, "fits_by_type", None),
            slowly,
            finish,
            self if self.codes else None,
        )

    def _check_type(
        self, check: Checker, value: Any, plain: Any, where: str, known: Known
    ) -> None:
        if value in known:
            return
        try:
            check(value, plain)
        except self.refusals as error:
            reason = str(error) or repr(error)
            raise AnnotationError(f"In {self.name}(...), {where}: {reason}") from error
        known.add(check, value, plain)


def _how_to_define(name: str, when: str = "the function is first called") -> str:
    """What to do about a name in an annotation that isn't defined."""
    lazily = ", or with a lazy import" if sys.version_info >= (3, 15) else ""
    return (
        f"{name!r} has to exist when {when}. If it is imported"
        + f" under `if TYPE_CHECKING`, import it outside of that{lazily}"
    )


def _own_signature(func: Any) -> inspect.Signature | None:
    """The arguments that ``func`` takes, not those of a function that it wraps."""
    if hasattr(func, "__signature__"):
        return None  # Says what it wants to show, which may differ
    try:
        return signature_of(func, follow_wrapped=False)
    except ValueError:  # Not written in Python, such as the result of functools.cache
        return None


def _with_checks(
    func: Callable[P, R],
    read: Callable[[tuple[Any, ...]], Function],
    is_for_one_class: bool = False,
    has_overloads: bool = True,
) -> Callable[P, R]:
    """
    Wrap ``func``, so that calls are checked by what ``read`` gives for the arguments of
    the first one. Nothing is checked while ``RuntimeOptions`` has ``validate=False``.

    What uses ``Self`` is read for each class, unless ``is_for_one_class`` says that the
    first argument always has the same one. ``has_overloads`` is false if something else
    looks at those.
    """
    checks: Function | None = None
    by_class: dict[type, Function] = {}

    def checks_for(args: tuple[Any, ...]) -> Function:
        # Read on the first call, as annotations may refer to names defined later
        nonlocal checks
        if checks is None:
            checks = read(args)
            if checks.uses_self:
                by_class[_class_of(args)] = checks
        if not checks.uses_self or is_for_one_class or not args:
            return checks
        return _for_class(by_class, _class_of(args), lambda: read(args))

    def start(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Call, Function]:
        """Check the arguments of a call."""
        checks = checks_for(args)
        owner = args[0] if checks.is_method and args else None
        call = Call(checks.name, owner, checks.defined_in)
        call.checker = checks.backend
        call.run(checks.check_arguments, call, args, kwargs)
        if checks.codes:
            call.running = Running(checks, owner, call.method_context, call.numbers)
        return call, checks

    def choose(
        found: Function, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> list[Fitting]:
        """The overloads that a call may be for."""
        if found.overloads is None or not has_overloads:
            return []
        return found.overloads.choose(args, kwargs)

    if inspect.iscoroutinefunction(func):
        # Its body runs, and returns, only when awaited. So check it all then.
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if RuntimeOptions.is_turned_off():
                return await func(*args, **kwargs)
            call, checks = start(args, kwargs)
            # Others say what the call returns, rather than what is awaited
            fitting = [f for f in choose(checks, args, kwargs) if f.is_async]
            with call:
                result = await func(*args, **kwargs)
            if checks.result is not None:
                call.run(checks.check_result, call, result, checks.result)
            if checks.overloads is not None:
                checks.overloads.check_result(fitting, result)
            return result

        return cast(Callable[P, R], async_wrapper)

    is_async = inspect.isasyncgenfunction(func)
    if is_async or inspect.isgeneratorfunction(func):
        # Its body runs whenever an item is asked for
        @wraps(func)
        def generator_wrapper(*args: Any, **kwargs: Any) -> Any:
            if RuntimeOptions.is_turned_off():
                return func(*args, **kwargs)
            call, checks = start(args, kwargs)
            choose(checks, args, kwargs)
            if call.running is None:
                owner = args[0] if checks.is_method and args else None
                call.running = Running(checks, owner, call.method_context, call.numbers)
            types = _generators.read_steps(checks.result_type, checks.scope)
            run: Any = (
                _generators.run_async_steps if is_async else _generators.run_steps
            )
            result = run(call, call.running, func(*args, **kwargs), types)
            if checks.result is not None:
                call.run(checks.check_result, call, result, checks.result)
            return result

        return cast(Callable[P, R], generator_wrapper)

    quick: Callable[..., Any] | None = None
    calls = 0

    def finish(args: tuple[Any, ...], sizes: dict[Any, Any], result: Any) -> Any:
        """Check a result, once the arguments are known to have those ``sizes``."""
        assert checks is not None and checks.result is not None
        owner = args[0] if checks.is_method else None
        call = Call(checks.name, owner, checks.defined_in)
        call.checker = checks.backend
        call.start_with(sizes)
        call.run(checks.check_result, call, result, checks.result)
        return result

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        nonlocal quick, calls
        if quick is not None:
            result: R = quick(*args, **kwargs)
            return result
        result = slowly(*args, **kwargs)
        if checks is not None and checks.uses_self and not is_for_one_class:
            quick = _for_each_class(func, read)
        elif checks is not None and checks.overloads is not None and has_overloads:
            quick = _with_overloads(func, read, checks.overloads)
        elif calls <= _quick.CALLS_BEFORE and checks is not None:
            calls += 1
            if calls == _quick.CALLS_BEFORE:
                quick = checks.quick(slowly, finish)
        return result

    def slowly(*args: P.args, **kwargs: P.kwargs) -> R:
        if RuntimeOptions.is_turned_off():
            return func(*args, **kwargs)
        if (
            checks is not None
            and checks.is_simple
            and (is_for_one_class or not checks.uses_self)
            and not (has_overloads and checks.overloads is not None)
            # The function may make arrays, to which sizes around it must not apply, but
            # those of the instance do
            and not method_sizes.get()
            and not class_sizes.get()
            and not (
                checks.is_method
                and args
                and keys_of_class(cast(Any, type(args[0])), checks.defined_in)
            )
        ):
            checks.check_simple(args, kwargs)
            result = func(*args, **kwargs)
            checks.check_simple_result(result)
            return result
        call, known_checks = start(args, kwargs)
        fitting = choose(known_checks, args, kwargs)
        with call:
            result = func(*args, **kwargs)
        if known_checks.result is not None:
            call.run(known_checks.check_result, call, result, known_checks.result)
        if fitting and known_checks.overloads is not None:
            known_checks.overloads.check_result(fitting, result)
        return result

    return wrapper


_MOST_CLASSES = 256  # In case a new one is made each time


def _class_of(args: tuple[Any, ...]) -> type:
    """That of the first argument, or itself if it is one, as for a class method."""
    first: Any = args[0] if args else None
    found: Any = first if isinstance(first, type) else type(first)
    return found  # type: ignore[no-any-return]


def _for_class[T](known: dict[type, T], cls: type, make: Callable[[], T]) -> T:
    found = known.get(cls)
    if found is None:
        found = make()
        if len(known) >= _MOST_CLASSES:
            known.clear()
        known[cls] = found
    return found


def _for_each_class(
    func: Callable[P, R], read: Callable[[tuple[Any, ...]], Function]
) -> Callable[P, R]:
    """``func`` with checks of its own for each class that ``Self`` stands for."""
    by_class: dict[type, Callable[P, R]] = {}

    def make() -> Callable[P, R]:
        return _with_checks(func, read, is_for_one_class=True)

    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        return _for_class(by_class, _class_of(args), make)(*args, **kwargs)

    return call


def _with_overloads(
    func: Callable[P, R],
    read: Callable[[tuple[Any, ...]], Function],
    overloads: Overloads,
) -> Callable[P, R]:
    """``func`` with checks of its own, and those of its overloads around them."""
    checked = _with_checks(func, read, is_for_one_class=True, has_overloads=False)

    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        if RuntimeOptions.is_turned_off():
            return func(*args, **kwargs)
        fitting = overloads.choose(args, kwargs)
        result = checked(*args, **kwargs)
        overloads.check_result(fitting, result)
        return result

    return call


type _WithNames = tuple[Any, NamesAround]
"""A function, and the names around it."""


def _read_with_overloads(
    func: _WithNames,
    overloads: list[_WithNames],
    make: Callable[[Any, NamesAround], Function],
) -> Function:
    """Read the annotations of ``func`` and its ``overloads``, each with ``make``."""
    function = make(*func)
    if not overloads or function.check is None:
        return function  # Which one a call is for depends on types that aren't checked
    found = [make(*overload) for overload in overloads]
    if not any(overload.unread for overload in found):
        function.overloads = Overloads(function, found)
        function.uses_self |= any(overload.uses_self for overload in found)
    return function


class _Decorator(Protocol):
    def __call__(self, func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def enforce_types(func: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def enforce_types(
    *, checker: Checker | str | None = UNSET, rules: Rules | None = None
) -> _Decorator: ...
def enforce_types(
    func: Callable[..., Any] = UNSET,
    /,
    *,
    checker: Checker | str | None = UNSET,
    rules: Rules | None = None,
) -> Any:
    """
    Decorator that checks the arguments and the result of a function against its
    annotations:

        @enforce_types
        def zeros(n: N, name: str) -> SizedList[N, int]:
            return SizedList([0] * n)

        zeros(3, "a")  # Passes, and the result has to have 3 items
        zeros(3, 4)  # AnnotationError: `name` should be a str

    - Sizes with the same TypeVar have to be equal, in arrays, ``Sized`` containers and
      dataclasses, also inside of a ``list``, ``tuple``, ``dict``, ``set``, ``frozenset``
      or ``deque``
    - ``n: N`` has to be the size ``N``, if an array or container in the signature has
      that size, or one has set it for the instance before
    - Sizes of the TypeVars of a class are kept for each instance
    - Everything else is given to a checker, except defaults
    - Checks nothing while ``RuntimeOptions`` has ``validate=False``

    ``checker`` is ``"builtin"``, ``"beartype"``, ``"typeguard"``, a function that takes
    a value and a type, its name as ``"package.module:function"``, or None to check only
    typingkit's own types. ``rules`` say what the checker accepts. What isn't given comes
    from ``typingkit.checkers.configure``, ``typingkit.toml`` or ``pyproject.toml``.
    """

    def decorate(func: Callable[P, R], /) -> Callable[P, R]:
        if isinstance(func, type):
            raise TypeError(
                f"enforce_types can't check a class, got {func.__name__!r}."
                + " Decorate its methods instead"
            )
        target: Any = func  # Type checkers only expect what is allowed
        if isinstance(target, (property, staticmethod, classmethod)):
            name = type(cast(Any, target)).__name__
            raise TypeError(f"Put enforce_types below @{name}, not above it")
        if not callable(target):
            raise TypeError(
                f"enforce_types takes a function, got {target!r}."
                + " Did you mean enforce_types(checker=...)?"
            )
        check_arguments(checker, rules)
        if IS_DISABLED:
            return func
        hooked: Any = target
        original = getattr(hooked, _HOOKED, None)
        if original is not None and hooked.__wrapped__ is original:
            # What this says counts, rather than the import hook
            func = hooked.__wrapped__
        # Now, as they may be from a function that only runs for now
        overloads = [(found, NamesAround(found)) for found in find_overloads(func)]
        names = NamesAround(defined_function(func))

        def read(args: tuple[Any, ...]) -> Function:
            def make(func: Any, names: NamesAround) -> Function:
                owner = args[0] if args else UNSET
                return Function(func, checker, rules, names.get(args), owner=owner)

            return _read_with_overloads((func, names), overloads, make)

        return _with_checks(func, read)

    return decorate if func is UNSET else decorate(func)


# An attribute of what the import hook returns: the function that it was given. A wrapper
# around that has it too, but another ``__wrapped__``.
_HOOKED = "__typingkit_hooked__"


_reported = set[str]()  # The modules with an annotation that can't be read


def checked_if_readable(
    func: Any, checker: Checker | str | None, rules: Rules | None
) -> Callable[..., Any]:
    """
    ``enforce_types`` for the import hook: annotations that can't be read are left out.
    There is a warning about the first one in each module, as there may be many.
    """
    overloads = [(found, NamesAround(found)) for found in find_overloads(func)]
    names = NamesAround(func)

    def report(error: Exception) -> None:
        if func.__module__ in _reported:
            return
        _reported.add(func.__module__)
        code = func.__code__
        reason = f"{type(error).__name__}: {error}"
        if isinstance(error, NameError) and error.name:
            reason = f"{error.name!r} doesn't exist when it is called"
        warnings.warn_explicit(
            f"Some annotations of {func.__qualname__} aren't checked, as {reason}."
            + f" There may be more of them in {func.__module__}",
            RuntimeWarning,
            code.co_filename,
            code.co_firstlineno,
        )

    def read(args: tuple[Any, ...]) -> Function:
        def make(func: Any, names: NamesAround) -> Function:
            owner = args[0] if args else UNSET
            return Function(func, checker, rules, names.get(args), report, owner=owner)

        try:
            return _read_with_overloads((func, names), overloads, make)
        except ConfigError:
            raise
        except Exception as error:
            report(error)
            return Function(func, None, None, is_checked=False)

    return _with_checks(func, read)

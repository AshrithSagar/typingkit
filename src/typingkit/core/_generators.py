"""
Generators
=======
The body of a generator runs after its call has returned, a step at a time. These run each
step with the sizes of the call in effect, and check what goes in and out.
"""
# src/typingkit/core/_generators.py

# pyright: reportPrivateUsage = false

import collections.abc as abc
from collections.abc import AsyncGenerator, Generator
from typing import Any, NamedTuple, get_args, get_origin

from typingkit.core._binding import Call
from typingkit.core._check_type import BodyTypes, refusal_in, types_of_annotations
from typingkit.core._options import RuntimeOptions
from typingkit.core._plain import Scope, unwrap_quoted
from typingkit.core._running import Running

# What the arguments of these are for: only what is yielded, or also what is sent and
# returned
_ORIGINS = {
    abc.Iterable,
    abc.Iterator,
    abc.Generator,
    abc.AsyncIterable,
    abc.AsyncIterator,
    abc.AsyncGenerator,
}


class Steps(NamedTuple):
    """The types in the annotation of a generator. ``Any`` if it doesn't say."""

    yielded: Any = Any
    sent: Any = Any
    returned: Any = Any


def read_steps(annotation: Any, scope: Scope) -> Steps:
    """Read the annotation of the result of a generator function."""
    annotation = unwrap_quoted(annotation, scope)
    if get_origin(annotation) not in _ORIGINS:
        return Steps()  # Such as a union, or not one of a generator at all
    return Steps(*get_args(annotation)[:3])


class _Checks:
    """What to check in the steps of one generator."""

    def __init__(self, running: Running, steps: Steps) -> None:
        self.running: Running = running
        self.steps: Steps = steps
        self.types: BodyTypes = types_of_annotations(running)

    def check(self, value: Any, tp: Any, where: str) -> None:
        if tp is Any or RuntimeOptions.is_turned_off():
            return
        error = refusal_in(self.running, value, tp, where, self.types)
        if error is not None:
            try:
                raise error
            finally:
                # Its traceback leads back here, which would keep the value alive
                del error


def run_steps(
    call: Call, running: Running, items: Generator[Any, Any, Any], types: Steps
) -> Generator[Any, Any, Any]:
    """Go through ``items``, as ``yield from`` does."""
    checks = _Checks(running, types)
    step: Any = items.send
    value: Any = None
    try:
        while True:
            try:
                with call:
                    item = step(value)
            except StopIteration as stop:
                checks.check(stop.value, types.returned, "return value")
                return stop.value
            checks.check(item, types.yielded, "yielded item")
            try:
                value = yield item
            except GeneratorExit:
                raise
            except BaseException as error:
                step, value = items.throw, error
            else:
                step = items.send
                if value is not None:  # Else it may only ask for the next one
                    checks.check(value, types.sent, "sent value")
            del item  # Isn't needed here while the next one is made
    finally:
        with call:
            items.close()  # Also if an item is refused. Does nothing if it is done


async def run_async_steps(
    call: Call, running: Running, items: AsyncGenerator[Any, Any], types: Steps
) -> AsyncGenerator[Any, Any]:
    """The same for an ``async`` generator."""
    checks = _Checks(running, types)
    step: Any = items.asend
    value: Any = None
    try:
        while True:
            try:
                with call:
                    item = await step(value)
            except StopAsyncIteration:
                return
            checks.check(item, types.yielded, "yielded item")
            try:
                value = yield item
            except GeneratorExit:
                raise
            except BaseException as error:
                step, value = items.athrow, error
            else:
                step = items.asend
                if value is not None:
                    checks.check(value, types.sent, "sent value")
            del item
    finally:
        with call:
            await items.aclose()

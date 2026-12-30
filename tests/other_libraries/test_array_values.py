"""
Array value tests
=======
The rules about every number in an array, for each library that is installed.
"""
# tests/other_libraries/test_array_values.py

# mypy: disable-error-code="valid-type, misc, no-any-return"

from collections.abc import Callable
from typing import Annotated, Any

import numpy as np
import pytest
from annotated_types import Ge, Gt, Interval, Len, Lt, MultipleOf

from typingkit.core import AnnotationError, check_type, enforce_types, fits_type
from typingkit.values import (
    All,
    AllFinite,
    AllNonNegative,
    AllPositive,
    Probabilities,
)

NAN, INF = float("nan"), float("inf")

type Make = Callable[..., Any]


@pytest.fixture(params=["numpy", "torch", "jax", "tensorflow", "mlx"])
def make(request: pytest.FixtureRequest) -> Make:
    """Makes an array of a library from numbers, and maybe the name of a dtype."""
    name: str = request.param
    library: Any = pytest.importorskip("mlx.core" if name == "mlx" else name)
    if name == "jax":
        library = library.numpy
    function = {"torch": "tensor", "tensorflow": "constant"}.get(name, "array")

    def make_array(numbers: Any, dtype: str = "float32") -> Any:
        return getattr(library, function)(numbers, dtype=getattr(library, dtype))

    return make_array


CASES: list[tuple[Any, list[Any], list[Any]]] = [
    (AllFinite, [[1, 2], [[1], [-2]], [], 5], [[1, NAN], [[1], [INF]], [-INF], NAN]),
    (AllPositive, [[1, 2], []], [[1, 0], [NAN]]),
    (AllNonNegative, [[1, 0]], [[1, -1], [NAN]]),
    (
        Probabilities,
        [[0.2, 0.8], [[1, 0], [0.5, 0.5]]],
        [[0.5, 0.4], [-1, 2], [NAN], 1],
    ),
    (Annotated[Any, All(Ge(0), Lt(6), MultipleOf(2))], [[0, 4]], [[6], [3], [-2]]),
    (Annotated[Any, All(Interval(gt=0, le=1))], [[0.5, 1]], [[0], [2]]),
    (AllPositive | None, [[1]], [[0]]),
]


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize(("tp", "right", "wrong"), CASES)
def test_numbers(
    make: Make, tp: Any, right: list[Any], wrong: list[Any], dtype: str
) -> None:
    @enforce_types
    def f(x: tp) -> None: ...

    for _ in range(20):  # Before and after code is written
        for numbers in right:
            f(make(numbers, dtype))
        for numbers in wrong:
            with pytest.raises(AnnotationError):
                f(make(numbers, dtype))


def test_integers(make: Make) -> None:
    for dtype in ("int32", "uint8"):
        assert fits_type(make([1, 200], dtype), AllFinite)
        assert fits_type(make([1, 2], dtype), AllPositive)
        assert not fits_type(make([1, 0], dtype), AllPositive)
        assert fits_type(make([0, 1], dtype), Probabilities)


def test_messages(make: Make) -> None:
    for tp, numbers, message in [
        (AllFinite, [[1, 2], [NAN, 4]], r"to be finite, got nan at index \(1, 0\)"),
        (AllPositive, [1, -2], "all values > 0, got -2.0 at index 1"),
        (Probabilities, [[1, 0], [0.5, 0.25]], "a sum of 1 .*, got 0.75 at index 1"),
        (AllFinite, INF, "to be finite, got inf"),
    ]:
        with pytest.raises(AnnotationError, match=message):
            check_type(make(numbers), tp)


def test_rounding(make: Make) -> None:
    for dtype in ("float32", "float16"):
        x = np.random.default_rng(0).random((50, 100)).astype(dtype)
        assert fits_type(
            make((x / x.sum(-1, keepdims=True)).tolist(), dtype), Probabilities
        )


def test_a_rule_for_one_value(make: Make) -> None:
    assert fits_type(make(1), Annotated[Any, Gt(0)])
    assert not fits_type(make(-1), Annotated[Any, Gt(0)])
    with pytest.raises(TypeError, match="put All"):
        fits_type(make([1, 2]), Annotated[Any, Gt(0)])


def test_what_is_compiled_is_not_checked() -> None:
    jax: Any = pytest.importorskip("jax")

    @enforce_types
    def f(x: AllFinite, scale: Annotated[Any, Gt(0)]) -> Probabilities:
        return jax.nn.softmax(x * scale)

    x, one = jax.numpy.ones(2), jax.numpy.array(1.0)
    for _ in range(20):
        f(x, one)
        jax.jit(f)(x, -one)  # Nobody knows the numbers while it is traced
        jax.grad(lambda x: f(x, one)[0])(x)  # noqa: B023
        with pytest.raises(AnnotationError):
            f(x, -one)


def test_what_is_compiled_by_tensorflow() -> None:
    tensorflow: Any = pytest.importorskip("tensorflow")

    @enforce_types
    def f(x: AllFinite) -> Probabilities:
        return tensorflow.nn.softmax(x)

    tensorflow.function(f)(tensorflow.constant([1.0, 2.0]))


def test_gradients_of_pytorch() -> None:
    torch: Any = pytest.importorskip("torch")
    x = torch.tensor([1.0, NAN], requires_grad=True)
    with pytest.raises(AnnotationError, match="got nan at index 1"):
        check_type(x, AllFinite)


def test_what_is_not_an_array() -> None:
    assert fits_type([1.0, 2.0], AllPositive[list[float]])
    assert not fits_type([1.0, -2.0], AllPositive[list[float]])
    assert not fits_type("a", AllPositive) and not fits_type("a", AllFinite)
    assert fits_type(np.array([1 + 1j]), AllFinite)
    assert not fits_type(np.array([complex(NAN, 1)]), AllFinite)


def test_masked_values_are_left_out() -> None:
    x = np.ma.array([1.0, NAN], mask=[False, True])
    assert fits_type(x, AllFinite) and fits_type(x, AllPositive)
    assert not fits_type(np.ma.array([NAN, 1.0], mask=[False, True]), AllFinite)


def test_all() -> None:
    assert repr(All(Gt(0), Lt(1))) == "All(Gt(gt=0), Lt(lt=1))"
    assert All(Gt(0)) == All(Gt(0)) != All(Gt(1))
    assert hash(All(Gt(0))) == hash(All(Gt(0)))
    assert All(Gt(0)).func(np.ones(2)) and not All(Gt(0)).func(np.zeros(2))
    for wrong in ((), (Len(1),), (AllFinite,), (0,)):
        with pytest.raises(TypeError):
            All(*wrong)

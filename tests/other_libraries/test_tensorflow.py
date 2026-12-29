"""
TensorFlow tests
=======
Skipped if TensorFlow isn't installed.
"""
# tests/other_libraries/test_tensorflow.py

# Shapes made at runtime aren't types to Mypy
# mypy: disable-error-code="misc, valid-type"

from typing import Any, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import PerLeaf, PyTree, check_type

tf: Any = pytest.importorskip("tensorflow")

from typingkit.numpy.dims import Add, Broadcast  # noqa: E402
from typingkit.tensorflow import (  # noqa: E402
    DimensionError,
    DTypeError,
    RankError,
    TypedTensor,
    enforce_types,
)

M = TypeVar("M", bound=int)
N = TypeVar("N", bound=int)
A: Any = TypedTensor
F32 = np.dtype[np.float32]
Matrix = A[tuple[Literal[2], Literal[3]], F32]


def test_returns_the_same_array() -> None:
    x = tf.zeros((2, 3))
    assert Matrix(x) is x
    assert A(x) is x


def test_refuses() -> None:
    for wrong, error in (
        (tf.zeros((2, 4)), DimensionError),
        (tf.zeros((2,)), RankError),
        (tf.zeros((2, 3), tf.int32), DTypeError),
        (np.zeros((2, 3), np.float32), TypeError),
    ):
        with pytest.raises(error):
            Matrix(wrong)


def test_dtypes() -> None:
    for name in "int8 int32 int64 uint8 float16 float32 complex64".split():
        x = tf.ones((1,), getattr(tf, name))
        A[tuple[int], np.dtype[getattr(np, name)]](x)
        kind = np.floating if "float" in name else np.number
        A[tuple[int], np.dtype[kind]](x)
        with pytest.raises(DTypeError):
            A[tuple[int], np.dtype[np.uint16]](x)
    A[tuple[int], np.dtype[np.floating]](tf.ones((1,), tf.bfloat16))
    A[tuple[int], np.dtype[np.bool_]](tf.ones((1,), tf.bool))
    with pytest.raises(DTypeError, match="got bfloat16"):
        A[tuple[int], F32](tf.ones((1,), tf.bfloat16))


def test_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    @enforce_types
    def f(
        x: A[tuple[M, N], F32],
        y: A[tuple[Add[N, Literal[1]]]] | A[tuple[M, N]],
    ) -> A[tuple[M, N], F32]:
        return x

    good = [(tf.zeros((2, 3)), tf.zeros((4,))), (tf.zeros((2, 3)), tf.zeros((2, 3)))]
    for _ in range(20):
        for arguments in good:
            f(*arguments)
        for x, y, error in (
            (tf.zeros((2, 3)), tf.zeros((3,)), DimensionError),
            (tf.zeros((2, 3)), tf.zeros((1, 3)), DimensionError),
            (tf.zeros((2, 3), tf.int32), tf.zeros((4,)), DTypeError),
            (1, tf.zeros((4,)), TypeError),
        ):
            with pytest.raises(error):
                f(x, y)
    # From here on, only code that was written for it runs
    monkeypatch.setattr("typingkit.core._enforce.Call", None)
    for arguments in good:
        f(*arguments)


def test_batch_dimensions() -> None:
    @enforce_types
    def add[*Batch](
        x: A[tuple[*Broadcast[*Batch]]],
        y: A[tuple[*Broadcast[*Batch]]],
    ) -> A[tuple[*Batch]]:
        return x + y

    for _ in range(20):
        add(tf.ones((8, 1, 3)), tf.ones((5, 3)))
        with pytest.raises(DimensionError):
            add(tf.ones((8, 5, 3)), tf.ones((4, 3)))


def test_inside_functions_and_pytrees() -> None:
    tree: Any = PyTree
    check: Any = check_type

    @enforce_types
    def f(params: tree[A[tuple[*PerLeaf[N]]]], x: Any) -> None:
        check(x, A[tuple[M, M]])

    f({"a": tf.zeros((2,)), "b": [tf.zeros((3,))]}, tf.zeros((4, 4)))
    with pytest.raises(DimensionError):
        f({}, tf.zeros((4, 5)))
    with pytest.raises(RankError):
        f({"a": tf.zeros((2, 2))}, tf.zeros((4, 4)))


def test_sizes_that_are_not_known() -> None:
    seen: list[Any] = []

    @enforce_types
    def f(
        x: A[tuple[M, N]],
        y: A[tuple[N, Literal[2]]],
        z: A[tuple[M]],
    ) -> A[tuple[M, Literal[2]]]:
        seen.append(x.shape)
        return tf.matmul(x, y)

    def trace(*shapes: Any) -> None:
        tf.function(f, input_signature=[tf.TensorSpec(s) for s in shapes])(
            tf.zeros((4, 3)), tf.zeros((3, 2)), tf.zeros((4,))
        )

    trace([None, 3], [3, None], None)
    trace([None, None], [None, None], [None])
    trace([4, None], [3, 2], [4])
    assert len(seen) == 3
    for shapes in ([None, 3], [4, None], None), ([None, 3], [3, 5], None):
        with pytest.raises(DimensionError):
            tf.function(f, input_signature=[tf.TensorSpec(s) for s in shapes])(
                *(
                    tf.zeros([1 if size is None else size for size in s or [1]])
                    for s in shapes
                )
            )
    with pytest.raises(RankError):
        tf.function(Matrix, input_signature=[tf.TensorSpec([None])])(tf.zeros((2,)))


def test_function_around_and_inside() -> None:
    @tf.function  # type: ignore[untyped-decorator, unused-ignore]
    @enforce_types
    def inner(x: A[tuple[N]], y: A[tuple[N]]) -> A[tuple[N]]:
        return x + y

    outer = enforce_types(tf.function(lambda x: x))
    assert outer(tf.ones(3)).shape == (3,)
    assert inner(tf.ones(3), tf.ones(3)).shape == (3,)
    with pytest.raises(DimensionError):
        inner(tf.ones(3), tf.ones(4))

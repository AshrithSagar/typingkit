"""
PyTorch tests
=======
Skipped if PyTorch isn't installed.
"""
# tests/other_libraries/test_torch.py

from dataclasses import dataclass
from typing import Any, Literal, TypeVarTuple

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import (
    PerLeaf,
    PyTree,
    RuntimeOptions,
    SizedList,
    SizeError,
    StructureError,
    TypedDataclass,
    check_type,
    fits_type,
)

torch: Any = pytest.importorskip("torch")

from typingkit.numpy.dims import Add, Broadcast  # noqa: E402
from typingkit.torch import (  # noqa: E402
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    TypedTensor,
    bfloat16,
    enforce_types,
)

M = TypeVar("M", bound=int, default=int)
N = TypeVar("N", bound=int, default=int)
F32 = np.dtype[np.float32]

T: Any = TypedTensor
Matrix = T[tuple[Literal[2], Literal[3]], F32]


def test_shared_dtype() -> None:
    D = TypeVar("D", bound=np.generic)

    @enforce_types
    def same(a: T[tuple[N], np.dtype[D]], b: T[tuple[N], np.dtype[D]]) -> None: ...

    for _ in range(20):
        for name in ("float32", "bfloat16", "int64"):
            x = torch.zeros(3, dtype=getattr(torch, name))
            same(x, x)
            with pytest.raises(DTypeError, match=f"expected {name}.* got float64"):
                same(x, torch.zeros(3, dtype=torch.float64))


def test_strategies() -> None:
    from hypothesis import given, settings

    from typingkit.strategies import arguments

    D = TypeVar("D", bound=np.floating)

    @enforce_types
    def func(
        a: T[tuple[M, N], np.dtype[D]], b: T[tuple[N], np.dtype[D]]
    ) -> T[tuple[M], np.dtype[D]]:
        return a @ b

    @settings(max_examples=30, deadline=None)
    @given(arguments(func))
    def check(arguments: Any) -> None:
        func(**arguments)

    check()


def test_broadcasting() -> None:
    @enforce_types
    def add[*Batch](
        x: T[tuple[*Broadcast[*Batch]]],  # type: ignore[valid-type]
        y: T[tuple[*Broadcast[*Batch]]],  # type: ignore[valid-type]
    ) -> T[tuple[*Batch]]:  # type: ignore[valid-type]
        return x + y

    assert add(torch.ones(8, 1, 3), torch.ones(5, 3)).shape == (8, 5, 3)
    with pytest.raises(DimensionError, match=r"\(4, 3\) can't be broadcast with"):
        add(torch.ones(8, 5, 3), torch.ones(4, 3))


def test_checks_inside_functions() -> None:
    check: Any = check_type  # Shapes made at runtime aren't types to a type checker

    @enforce_types
    def f(x: T[tuple[N]], y: Any, z: Any) -> T[tuple[M]]:
        check(y, T[tuple[N, M]])
        return z  # type: ignore[no-any-return]

    for _ in range(20):
        f(torch.zeros(3), torch.zeros((3, 4)), torch.zeros(4))
        with pytest.raises(DimensionError):
            f(torch.zeros(3), torch.zeros((2, 4)), torch.zeros(4))
        with pytest.raises(DimensionError):
            f(torch.zeros(3), torch.zeros((3, 4)), torch.zeros(5))


def test_is_quick(monkeypatch: pytest.MonkeyPatch) -> None:
    @enforce_types
    def f(
        x: T[tuple[N]] | T[tuple[M, N]] | float,
        y: T[tuple[Add[N, Literal[1]]]],  # type: ignore[valid-type]
    ) -> T[tuple[Add[N, Literal[1]]]]:  # type: ignore[valid-type]
        return y

    for _ in range(20):
        f(torch.zeros(3), torch.zeros(4))
    # From here on, only code that was written for it runs
    monkeypatch.setattr("typingkit.core._enforce.Call", None)
    f(torch.zeros(3), torch.zeros(4))
    f(torch.zeros((2, 3)), torch.zeros(4))


def test_batch_dimensions() -> None:
    @enforce_types
    def total[*Batch, D: int](
        x: T[tuple[*Batch, D], F32],  # type: ignore[valid-type]
        mask: T[tuple[*Batch]],  # type: ignore[valid-type]
    ) -> T[tuple[*Batch]]:  # type: ignore[valid-type]
        return (x.sum(-1) * mask)[: len(mask)]

    assert total(torch.ones(2, 5, 3), torch.ones(2, 5)).shape == (2, 5)
    with pytest.raises(DimensionError, match=r"Batch. expected \(2, 5\)"):
        total(torch.ones(2, 5, 3), torch.ones(2, 4))


class TestCalls:
    def test_returns_the_same_tensor(self) -> None:
        x = torch.zeros(2, 3, requires_grad=True)
        assert Matrix(x) is x
        assert TypedTensor(x) is x
        assert vars(x) == {}

    def test_shape(self) -> None:
        with pytest.raises(DimensionError):
            Matrix(torch.zeros(2, 2))
        with pytest.raises(RankError):
            Matrix(torch.zeros(2))
        T[tuple[N, N]](torch.zeros(3, 3))  # type: ignore[valid-type]
        with pytest.raises(DimensionError):
            T[tuple[N, N]](torch.zeros(3, 2))  # type: ignore[valid-type]
        T[Any](torch.zeros(3, 2))

    def test_other_values(self) -> None:
        for value in ([1.0], np.zeros((2, 3), np.float32), None):
            with pytest.raises(TypeError, match="expected a torch.Tensor"):
                Matrix(value)

    def test_subclass(self) -> None:
        class Point(T[tuple[Literal[3]]]): ...  # type: ignore[misc]

        x = torch.zeros(3)
        assert Point(x) is x
        with pytest.raises(DimensionError):
            Point(torch.zeros(4))

    def test_type_arguments(self) -> None:
        with pytest.raises(TypeError, match="has to be within"):
            T[int](torch.zeros(3))

    def test_gradients(self) -> None:
        weights = torch.ones(2, 3, requires_grad=True)
        T[tuple[Literal[2]]](Matrix(weights * 2).sum(dim=1)).sum().backward()
        assert weights.grad.tolist() == [[2.0] * 3] * 2

    def test_parameters(self) -> None:
        parameter = torch.nn.Parameter(torch.ones(2, 3))
        assert Matrix(parameter) is parameter


class TestDTypes:
    @pytest.mark.parametrize(
        ("expected", "actual"),
        [
            (np.float32, "float32"),
            (np.float64, "float64"),
            (np.int64, "int64"),
            (np.uint8, "uint8"),
            (np.bool, "bool"),
            (np.complex64, "complex64"),
            (bfloat16, "bfloat16"),
            (np.floating, "float16"),
            (np.floating, "bfloat16"),
            (np.integer, "int32"),
            (np.float32 | np.float64, "float64"),
            (float, "float64"),
            (Any, "float32"),
        ],
    )
    def test_accepted(self, expected: Any, actual: str) -> None:
        x = torch.zeros(3, dtype=getattr(torch, actual))
        assert T[tuple[int], np.dtype[expected]](x) is x

    @pytest.mark.parametrize(
        ("expected", "actual"),
        [
            (np.float32, "float64"),
            (np.float16, "bfloat16"),
            (bfloat16, "float16"),
            (np.floating, "int64"),
            (np.integer, "bool"),
            (float, "float32"),
        ],
    )
    def test_rejected(self, expected: Any, actual: str) -> None:
        x = torch.zeros(3, dtype=getattr(torch, actual))
        with pytest.raises(DTypeError, match=f"got torch.{actual}"):
            T[tuple[int], np.dtype[expected]](x)


class TestEnforceTypes:
    def test_function(self) -> None:
        @enforce_types
        def linear(
            x: TypedTensor[tuple[N], F32],
            weights: TypedTensor[tuple[M, N], F32],
            bias: TypedTensor[tuple[M], F32] | None = None,
        ) -> TypedTensor[tuple[M], F32]:
            return weights @ x if bias is None else weights @ x + bias

        call: Any = linear
        assert call(torch.ones(3), torch.ones(2, 3)).shape == (2,)
        call(torch.ones(3), torch.ones(2, 3), torch.ones(2))
        with pytest.raises(DimensionError):
            call(torch.ones(4), torch.ones(2, 3))
        with pytest.raises(DimensionError):
            call(torch.ones(3), torch.ones(2, 3), torch.ones(3))
        with pytest.raises(DTypeError):
            call(torch.ones(3).double(), torch.ones(2, 3))

    def test_return_value(self) -> None:
        @enforce_types
        def double(x: TypedTensor[tuple[N]]) -> TypedTensor[tuple[N]]:
            y: Any = torch.cat([x, x])
            return y

        with pytest.raises(DimensionError, match="return value"):
            double(torch.ones(3))

    def test_module(self) -> None:
        class Pad(torch.nn.Module):  # type: ignore[misc]
            @enforce_types
            def forward(
                self, x: TypedTensor[tuple[N]]
            ) -> TypedTensor[tuple[Add[N, Literal[1]]]]:
                y: Any = torch.cat([x, x[:1]])
                return TypedTensor[tuple[Add[N, Literal[1]]]](y)

        assert Pad()(torch.ones(3)).shape == (4,)

    def test_with_other_containers(self) -> None:
        @enforce_types
        def f(x: TypedTensor[tuple[N]], names: SizedList[N, str]) -> None: ...

        f(torch.ones(1), SizedList(["a"]))
        with pytest.raises(SizeError):
            f(torch.ones(2), SizedList(["a"]))

    def test_union(self) -> None:
        @enforce_types
        def f(x: TypedTensor[tuple[Literal[3]]] | float) -> None: ...

        f(1.0)
        f(torch.ones(3))
        with pytest.raises(DimensionError):
            f(torch.ones(4))


def test_dataclass() -> None:
    @dataclass
    class Batch(TypedDataclass[N]):
        x: TypedTensor[tuple[N, Literal[2]], F32]
        y: TypedTensor[tuple[N]] | None = None

    make: Any = Batch
    x = torch.ones(3, 2)
    assert make(x).x is x
    make(x, torch.ones(3))
    with pytest.raises(SizeError):
        make(x, torch.ones(4))
    with pytest.raises(DTypeError):
        make(x.double())
    with pytest.raises(TypeError, match="field `x`: expected 'Tensor'"):
        make(np.ones((3, 2)))


def test_options() -> None:
    x = torch.ones(4)
    with RuntimeOptions.scoped(validate=False):
        assert Matrix(x) is x
    with NDArrayOptions.scoped(validate_shape=False):
        assert Matrix(x) is x
        with pytest.raises(DTypeError):
            Matrix(x.double())


def test_compile() -> None:
    compiled = torch.compile(lambda x: Matrix(x) * 2, backend="eager")
    assert compiled(torch.ones(2, 3)).shape == (2, 3)
    with pytest.raises(DimensionError):
        compiled(torch.ones(3, 3))


def test_compile_a_module() -> None:
    class Linear(torch.nn.Module):  # type: ignore[misc, name-defined, unused-ignore]
        def __init__(self) -> None:
            super().__init__()
            self.weights = torch.nn.Parameter(torch.ones(3, 4))

        @enforce_types
        def forward(self, x: TypedTensor[tuple[N, Literal[3]]]) -> Any:
            T[tuple[N, Literal[4]]](x @ self.weights)  # type: ignore[valid-type]
            return Matrix(x) @ self.weights

    compiled = torch.compile(Linear(), backend="eager")
    for _ in range(2):
        assert compiled(torch.ones(2, 3)).shape == (2, 4)
        with pytest.raises(DimensionError):
            compiled(torch.ones(3, 3))


def test_checks_around_a_compiled_function() -> None:
    def f(x: TypedTensor[tuple[Literal[3]]]) -> Any:
        return x * 2

    compiled = enforce_types(torch.compile(f, backend="eager", fullgraph=True))
    assert compiled(torch.ones(3)).shape == (3,)
    with pytest.raises(DimensionError):
        compiled(torch.ones(4))


def test_pytrees() -> None:
    S = TypeVar("S")
    Shape = TypeVarTuple("Shape")
    tree: Any = PyTree
    params = tree[T[tuple[*PerLeaf[*Shape]]], S]  # type: ignore[valid-type]

    @enforce_types
    def step(x: params, gradients: params) -> params:  # type: ignore[valid-type]
        return x

    x = {"w": torch.zeros((2, 3)), "b": (torch.zeros(3),)}
    step(x, x)
    with pytest.raises(DimensionError, match=r"at \['b'\]\[0\]"):
        step(x, {**x, "b": (torch.zeros(4),)})
    with pytest.raises(StructureError):
        step(x, {**x, "b": [torch.zeros(3)]})


def test_registered_pytrees() -> None:
    class Layer:
        def __init__(self, weights: Any, name: str) -> None:
            self.weights: Any = weights
            self.name: str = name

    def flatten(layer: Any) -> Any:
        return [layer.weights], layer.name

    from torch.utils import _pytree

    make: Any = Layer
    _pytree.register_pytree_node(Layer, flatten, lambda c, name: make(*c, name))
    tree: Any = PyTree
    fits: Any = fits_type
    assert fits([Layer(1, "a"), Layer([2], "b")], tree[int])
    assert not fits([Layer("a", "a")], tree[int])

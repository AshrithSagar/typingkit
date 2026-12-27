"""
Extended Tests for TypedNDArray - 3
"""
# tests/arrays/test_ndarray_3.py

# pyright: reportArgumentType = false
# pyright: reportGeneralTypeIssues = false
# pyright: reportInvalidTypeArguments = false
# pyright: reportPrivateUsage = false

import gc
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Generic, Literal

import numpy as np
import pytest
from typing_extensions import TypeVar

from typingkit.core import RuntimeGeneric
from typingkit.numpy._typed import context
from typingkit.numpy._typed.context import enforce_shapes
from typingkit.numpy._typed.dimexpr import Add, Mul, Sub
from typingkit.numpy._typed.helpers import FIVE, ONE, THREE, TWO
from typingkit.numpy._typed.ndarray import DimensionError, ShapeError, TypedNDArray

N = TypeVar("N", bound=int, default=int)
M = TypeVar("M", bound=int, default=int)


class TestRepeatedTypeVarConsistency:
    def test_square_matrix_success(self) -> None:
        Square = TypedNDArray[tuple[N, N]]
        arr = Square(np.ones((4, 4)))
        assert arr.shape == (4, 4)

    def test_square_matrix_failure(self) -> None:
        Square = TypedNDArray[tuple[N, N]]
        with pytest.raises(ShapeError):
            Square(np.ones((3, 4)))


class TestLiteralAndTypeVarMix:
    def test_literal_and_typevar_reuse(self) -> None:
        Array = TypedNDArray[tuple[TWO, N, N]]
        arr = Array(np.ones((2, 3, 3)))
        assert arr.shape == (2, 3, 3)

    def test_literal_and_typevar_reuse_failure(self) -> None:
        Array = TypedNDArray[tuple[TWO, N, N]]
        with pytest.raises(ShapeError):
            Array(np.ones((2, 3, 4)))


class TestMethodLevelIsolation:
    def test_method_level_does_not_persist(self) -> None:
        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[M]]) -> TypedNDArray[tuple[M]]:
                return x

        m = Model()

        a = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])
        b = TypedNDArray[tuple[THREE]]([1, 2, 3])

        m.foo(a)
        # Should not conflict with previous call
        m.foo(b)


class TestReturnValidation:
    def test_typevar_return_violation(self) -> None:
        """Return shape uses the same TypeVar as input; should raise if mismatched."""

        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
                # Return always size 3, input will be size 5
                return TypedNDArray([1, 2, 3])

        m = Model()
        a = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])

        with pytest.raises(DimensionError):
            m.foo(a)

    def test_literal_return_violation(self) -> None:
        """Return shape is a Literal; should raise if actual shape differs."""

        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[TWO]]:
                return TypedNDArray([1, 2, 3])  # Always size 3

        m = Model()
        a = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])

        with pytest.raises(DimensionError):
            m.foo(a)

    def test_typevar_return_pass(self) -> None:
        """Return shape matches TypeVar-bound input; should pass."""

        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
                return TypedNDArray([1, 2, 3, 4, 5])  # same as input

        m = Model()
        a = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])
        result = m.foo(a)
        assert result.shape == a.shape

    def test_literal_return_pass(self) -> None:
        """Return shape matches Literal; should pass."""

        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[THREE]]:
                return TypedNDArray([1, 2, 3])

        m = Model()
        a = TypedNDArray[tuple[THREE]]([1, 2, 3])
        result = m.foo(a)
        assert result.shape == (3,)


class TestArgumentValidation:
    def test_literal_input_violation(self) -> None:
        """Input shape mismatches a Literal; should raise DimensionError."""

        class Model:
            @enforce_shapes
            def foo(
                self, x: TypedNDArray[tuple[Literal[4]]]
            ) -> TypedNDArray[tuple[Literal[4]]]:
                return x

        m = Model()
        a = TypedNDArray[tuple[Literal[5]]]([1, 2, 3, 4, 5])

        with pytest.raises(DimensionError):
            m.foo(a)  # type: ignore  # This type mismatch is intended

    def test_typevar_input_pass(self) -> None:
        """Input shape matches TypeVar; should pass."""

        class Model:
            @enforce_shapes
            def foo(self, x: TypedNDArray[tuple[N]]) -> TypedNDArray[tuple[N]]:
                return x

        m = Model()
        a = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])
        result = m.foo(a)
        assert result.shape == a.shape

    def test_literal_input_pass(self) -> None:
        """Input shape matches Literal; should pass."""

        class Model:
            @enforce_shapes
            def foo(
                self, x: TypedNDArray[tuple[Literal[3]]]
            ) -> TypedNDArray[tuple[Literal[3]]]:
                return x

        m = Model()
        a = TypedNDArray[tuple[THREE]]([1, 2, 3])
        result = m.foo(a)
        assert result.shape == (3,)

    def test_multiple_args_typevars(self) -> None:
        """Function with multiple TypeVar arguments; mismatched shapes raise DimensionError."""

        class Model:
            @enforce_shapes
            def foo(
                self, x: TypedNDArray[tuple[N]], y: TypedNDArray[tuple[N]]
            ) -> TypedNDArray[tuple[N]]:
                return x

        m = Model()
        x = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])
        y_good = TypedNDArray[tuple[FIVE]]([10, 20, 30, 40, 50])
        y_bad = TypedNDArray[tuple[THREE]]([10, 20, 30])

        # Good call
        result = m.foo(x, y_good)
        assert result.shape == (5,)

        # Bad call
        with pytest.raises(DimensionError):
            m.foo(x, y_bad)

    def test_mixed_typevar_and_literal_args(self) -> None:
        """Function with TypeVar and Literal in arguments; should validate separately."""

        class Model:
            @enforce_shapes
            def foo(
                self, x: TypedNDArray[tuple[N]], y: TypedNDArray[tuple[THREE]]
            ) -> TypedNDArray[tuple[N]]:
                return x

        m = Model()
        x_good = TypedNDArray[tuple[FIVE]]([1, 2, 3, 4, 5])
        y_good = TypedNDArray[tuple[THREE]]([10, 20, 30])
        y_bad = TypedNDArray[tuple[FIVE]]([10, 20, 30, 40, 50])

        # Good call
        result = m.foo(x_good, y_good)
        assert result.shape == (5,)

        # Bad call: Literal mismatch
        with pytest.raises(DimensionError):
            m.foo(x_good, y_bad)  # type: ignore  # This type mismatch is intended


class TestZeroDimIteration:
    def test_zero_dim_not_iterable(self) -> None:
        Scalar = TypedNDArray[tuple[()]]
        arr = Scalar(5)

        with pytest.raises(TypeError):
            iter(arr)


class TestSubclassPreservation:
    def test_view_preserves_type(self) -> None:
        Array3 = TypedNDArray[tuple[THREE]]
        arr = Array3([1, 2, 3])
        view = arr.view()

        assert isinstance(view, TypedNDArray)

    def test_slice_preserves_type(self) -> None:
        Array5 = TypedNDArray[tuple[FIVE]]
        arr = Array5([1, 2, 3, 4, 5])
        sliced = arr[1:]

        assert isinstance(sliced, TypedNDArray)


class TestDTypeTypeVar:
    def test_dtype_typevar_binding(self) -> None:
        T = TypeVar("T", bound=np.generic)

        Array = TypedNDArray[tuple[THREE], np.dtype[T]]
        Array_i32 = Array[np.int32]

        arr = Array_i32([1, 2, 3], dtype=np.int32)
        assert arr.dtype == np.int32


class TestDimExprAnnotations:
    """DimExpr annotations are evaluated by ``enforce_shapes``."""

    class Ops:
        @enforce_shapes
        def concrete(self, a: TypedNDArray[tuple[Add[ONE, TWO]]]) -> None: ...

        @enforce_shapes
        def several(self, a: TypedNDArray[tuple[Add[Literal[1, 2], TWO]]]) -> None: ...

        @enforce_shapes
        def mixed(self, a: TypedNDArray[tuple[N, Sub[FIVE, TWO]]]) -> None: ...

        @enforce_shapes
        def returns(self, n: int) -> TypedNDArray[tuple[Mul[TWO, TWO]]]:
            return np.zeros(n)  # type: ignore[return-value]  # pyright: ignore[reportReturnType]

        @enforce_shapes
        def symbolic(self, a: TypedNDArray[tuple[Add[N, ONE]]]) -> None: ...

    def test_accepts_matching_shapes(self) -> None:
        ops: Any = self.Ops()
        ops.concrete(np.zeros(3))
        ops.several(np.zeros(3))
        ops.several(np.zeros(4))
        ops.mixed(np.zeros((7, 3)))
        assert ops.returns(4).shape == (4,)

    @pytest.mark.parametrize(
        ("method", "arg"),
        [
            ("concrete", np.zeros(99)),
            ("several", np.zeros(5)),
            ("mixed", np.zeros((7, 5))),
            ("returns", 5),
        ],
        ids=["concrete", "several", "mixed", "returns"],
    )
    def test_rejects_wrong_shapes(self, method: str, arg: Any) -> None:
        with pytest.raises(ShapeError):
            getattr(self.Ops(), method)(arg)

    def test_symbolic_expression_is_not_checked(self) -> None:
        # Relating dimensions through a TypeVar isn't supported yet
        ops: Any = self.Ops()
        ops.symbolic(np.zeros(3))


class TestDimensionErrors:
    """Every wrong dimension size is a ``DimensionError``."""

    @pytest.mark.parametrize(
        ("shape", "actual"),
        [
            (tuple[Literal[3]], (4,)),
            (tuple[Literal[3, 5]], (4,)),
            (tuple[Add[ONE, TWO]], (4,)),
            (tuple[N, N], (3, 4)),  # type: ignore[valid-type]
        ],
        ids=str,
    )
    def test_construction(self, shape: Any, actual: tuple[int, ...]) -> None:
        Array: Any = TypedNDArray[shape]
        with pytest.raises(DimensionError):
            Array(np.zeros(actual))

    def test_bound_typevar(self) -> None:
        class Ops:
            @enforce_shapes
            def f(self, a: TypedNDArray[tuple[N]]) -> None:
                Array: Any = TypedNDArray
                Array[tuple[N]](np.zeros(5))  # type: ignore[valid-type]

        ops: Any = Ops()
        with pytest.raises(DimensionError):
            ops.f(np.zeros(3))


DimSpace = TypeVar("DimSpace", bound=int, default=int)
PointsAlias: Any = TypedNDArray[tuple[N, DimSpace]]  # type: ignore[valid-type]


class TestBindingInClasses:
    """TypeVars bound by a ``RuntimeGeneric`` reach the arrays it constructs."""

    class Direct(RuntimeGeneric[N, DimSpace]):
        def __init__(self, points: Any) -> None:
            self.points = TypedNDArray[tuple[N, DimSpace]](points)

    class ThroughAlias(RuntimeGeneric[N, DimSpace]):
        def __init__(self, points: Any) -> None:
            self.points = PointsAlias[N, DimSpace](points)  # type: ignore[misc]

    @pytest.mark.parametrize("cls", [Direct, ThroughAlias])
    def test_bindings_are_enforced(self, cls: Any) -> None:
        class TwoDimensional(cls[N, TWO]): ...  # type: ignore[misc, valid-type]

        curve: Any = TwoDimensional
        assert curve[int](np.zeros((5, 2))).points.shape == (5, 2)
        with pytest.raises(DimensionError):
            curve[int](np.zeros((5, 3)))
        with pytest.raises(DimensionError):
            curve[THREE](np.zeros((5, 2)))


class TestPlainFunctions:
    """``enforce_shapes`` works on functions that aren't methods."""

    @staticmethod
    @enforce_shapes
    def dot(a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]) -> float:
        return float(np.dot(a, b))

    def test_positional_and_keyword_arguments(self) -> None:
        dot: Any = self.dot
        assert dot(np.ones(3), np.ones(3)) == 3
        assert dot(np.ones(3), b=np.ones(3)) == 3
        assert dot(b=np.ones(3), a=np.ones(3)) == 3

    def test_mismatch_through_keywords(self) -> None:
        dot: Any = self.dot
        with pytest.raises(DimensionError):
            dot(a=np.ones(3), b=np.ones(4))

    def test_no_arguments(self) -> None:
        @enforce_shapes
        def make() -> TypedNDArray[tuple[Literal[3]]]:
            return np.ones(4)  # type: ignore[return-value]  # pyright: ignore[reportReturnType]

        with pytest.raises(DimensionError):
            make()

    def test_calls_are_independent(self) -> None:
        dot: Any = self.dot
        a = TypedNDArray(np.ones(3))
        dot(a, np.ones(3))
        assert dot(np.ones(4), np.ones(4)) == 4


class TestInstanceBindings:
    """Class-level bindings live exactly as long as their instance."""

    class Space(Generic[N]):
        @enforce_shapes
        def add(self, a: TypedNDArray[tuple[N]]) -> None: ...

    def test_bindings_persist_and_are_per_instance(self) -> None:
        first: Any = self.Space()
        second: Any = self.Space()
        first.add(np.ones(3))
        second.add(np.ones(4))
        with pytest.raises(DimensionError):
            first.add(np.ones(4))

    def test_bindings_are_released_with_the_instance(self) -> None:
        before = len(context._instance_bindings)
        for size in range(50):
            space: Any = self.Space()
            space.add(np.ones(size + 1))
        del space
        gc.collect()
        assert len(context._instance_bindings) == before

    def test_bindings_are_shared_between_threads(self) -> None:
        space: Any = self.Space()
        space.add(np.ones(3))
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(DimensionError):
                pool.submit(space.add, np.ones(4)).result()

    def test_instances_without_weakref_support(self) -> None:
        class Slotted(Generic[N]):
            __slots__ = ()

            @enforce_shapes
            def add(
                self, a: TypedNDArray[tuple[N]], b: TypedNDArray[tuple[N]]
            ) -> None: ...

        slotted: Any = Slotted()
        slotted.add(np.ones(3), np.ones(3))
        with pytest.raises(DimensionError):
            slotted.add(np.ones(3), np.ones(4))

    def test_empty_dimension_is_a_binding_too(self) -> None:
        class Ops:
            @enforce_shapes
            def f(self, a: TypedNDArray[tuple[N]]) -> None:
                Array: Any = TypedNDArray
                Array[tuple[N]](np.zeros(5))  # type: ignore[valid-type]

        ops: Any = Ops()
        with pytest.raises(DimensionError):
            ops.f(np.zeros(0))

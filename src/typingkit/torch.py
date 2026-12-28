"""
Typed PyTorch
=======
Needs the ``torch`` extra: ``pip install "typingkit[torch]"``.

Checks the shapes and dtypes of PyTorch tensors:

    Points = TypedTensor[tuple[N, Literal[2]], np.dtype[np.float32]]

    points = Points(torch.zeros(5, 2))  # Passes, and is the same torch.Tensor
    Points(torch.zeros(5, 3))  # ShapeError

PyTorch has no types for its dtypes, so these are NumPy's: ``np.dtype[np.float32]`` stands
for ``torch.float32``. For ``torch.bfloat16``, which NumPy doesn't have, use ``bfloat16``
from here.
"""
# src/typingkit/torch.py

# pyright: reportPrivateUsage = false
# Unknown to type checkers if it isn't installed
# pyright: reportMissingImports = false
# pyright: reportUnknownMemberType = false, reportUnknownParameterType = false

from typing import TYPE_CHECKING, Any, Self

try:
    import numpy as np
    import torch  # type: ignore[import-not-found, unused-ignore]
except ModuleNotFoundError as error:
    error.add_note('Install it with: pip install "typingkit[torch]"')
    raise

from typingkit.core.generics import _RuntimeGenericAlias
from typingkit.numpy import (
    DimensionError,
    DTypeError,
    NDArrayOptions,
    RankError,
    ShapeError,
    enforce_shapes,  # pyright: ignore[reportDeprecated]
    enforce_types,
)
from typingkit.numpy._typed._arrays import (
    ArrayCheck,
    OtherDType,
    _DTypeT_co,
    _ShapeT_co,
)

__all__ = [
    "TypedTensor",
    "bfloat16",
    "enforce_types",
    "enforce_shapes",
    "NDArrayOptions",
    "ShapeError",
    "RankError",
    "DimensionError",
    "DTypeError",
]


if TYPE_CHECKING:
    from typingkit.numpy._typed._static_torch import StaticTensor  # pyright: ignore[reportMissingModuleSource]

    class TypedTensor(StaticTensor[_ShapeT_co, _DTypeT_co]):
        """A ``torch.Tensor`` with a shape and dtype."""

        def __new__(cls, tensor: torch.Tensor, /) -> Self: ...

    class bfloat16(np.floating[Any]):
        """Stands for ``torch.bfloat16``, as in ``np.dtype[bfloat16]``."""

else:

    class bfloat16(np.floating):
        """Stands for ``torch.bfloat16``, as in ``np.dtype[bfloat16]``."""

    _NAMES = (
        "bool uint8 uint16 uint32 uint64 int8 int16 int32 int64"
        " float16 float32 float64 complex64 complex128"
    ).split()
    _DTYPES = {
        getattr(torch, name): OtherDType(
            f"torch.{name}", getattr(np, name), np.dtype(name)
        )
        for name in _NAMES
        if hasattr(torch, name)
    }
    _DTYPES[torch.bfloat16] = OtherDType("torch.bfloat16", bfloat16)

    class TypedTensor(ArrayCheck[_ShapeT_co, _DTypeT_co]):
        """
        Checks a ``torch.Tensor``, and returns it:

            TypedTensor[tuple[Literal[3]], np.dtype[np.float32]](torch.zeros(3))
        """

        _array_type_: Any = torch.Tensor

        @classmethod
        def _numpy_dtype(cls, array: Any) -> Any:
            dtype = _DTYPES.get(array.dtype)
            if dtype is None:  # Such as the quantized ones
                dtype = _DTYPES[array.dtype] = OtherDType(str(array.dtype), np.generic)
            return dtype

    def _run_uncompiled(function: Any) -> None:
        """
        Make ``torch.compile`` run ``function`` as it is, rather than look into it.

        ``torch.compiler.disable`` does this too, but it adds a wrapper, which would slow
        down every class of typingkit. Importing what it needs also takes long.
        """
        function._torchdynamo_disable = True
        try:
            from torch._C._dynamo.eval_frame import (
                _FrameAction,
                _FrameExecStrategy,
                set_code_exec_strategy,
            )
        except ImportError:  # These aren't public, so may change
            return
        skip = _FrameExecStrategy(_FrameAction.SKIP, _FrameAction.SKIP)
        set_code_exec_strategy(function.__code__, skip)

    _run_uncompiled(_RuntimeGenericAlias.__call__)

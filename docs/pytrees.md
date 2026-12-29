# PyTrees

A PyTree is a nest of containers with something at the end of each branch, such as the parameters of a model.
`PyTree[Leaf]` checks each of those leaves:

```python
from typing import Any, TypeVarTuple

import numpy as np
from typing_extensions import TypeVar

from typingkit.core import PerLeaf, PyTree, enforce_types
from typingkit.numpy import TypedNDArray

N = TypeVar("N", bound=int)


@enforce_types
def save(params: PyTree[TypedNDArray[tuple[int, N]]]) -> None: ...


save({"first": np.ones((2, 3)), "others": [np.ones((5, 3)), np.ones((1, 3))]})  # Passes
save({"first": np.ones((2, 3)), "others": [np.ones((5, 4))]})  # Raises: DimensionError, at ['others'][0]
```

As always, `N` is one size in the whole call.
This doesn't need JAX, and works with arrays of any library, or with something else such as `PyTree[float]`.
It also works in `check_type`, in dataclasses, and for what a function returns.

## The same structure

With a `TypeVar` as the second argument, trees have to be made of the same containers, with the same keys and lengths:

```python
S = TypeVar("S")


@enforce_types
def add(x: PyTree[float, S], y: PyTree[float, S]) -> PyTree[float, S]:
    return {name: x[name] + y[name] for name in x}


add({"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0})  # Passes
add({"a": 1.0, "b": 2.0}, {"a": 3.0})  # Raises: StructureError
```

If `S` is a `TypeVar` of the class, as in `class Optimizer(RuntimeGeneric[S])`, each instance keeps its structure.

The structure can also be part of another:

| Structure                          | The tree has                                      |
| ---------------------------------- | ------------------------------------------------- |
| `S`                                | that structure                                    |
| `tuple[S, T]`                      | the structure of `T` at each leaf of `S`          |
| `tuple[S, Any]` or `tuple[S, ...]` | the structure of `S`, and anything at its leaves  |
| `tuple[Any, S]`                    | the structure of `S` at the end of every branch   |

## Sizes of each leaf

Gradients have the shapes of the parameters, but each parameter has another one.
Sizes in `PerLeaf` are those of one leaf, and are compared to the leaf at the same place in other trees:

```python
Shape = TypeVarTuple("Shape")

type Params[Structure] = PyTree[TypedNDArray[tuple[*PerLeaf[*Shape]]], Structure]


@enforce_types
def step(params: Params[S], gradients: Params[S]) -> Params[S]:
    return {name: params[name] - 0.1 * gradients[name] for name in params}


params = {"weights": np.ones((2, 3)), "bias": np.ones(3)}

step(params, params)  # Passes
step(params, {"weights": np.ones((2, 3)), "bias": np.ones(4)})  # Raises: DimensionError, at ['bias']
```

It can be some of the sizes only, as in `tuple[Batch, *PerLeaf[N]]`.

## What is looked into

- `list`, `tuple`, `dict`, `deque`, `OrderedDict`, `defaultdict` and named tuples.
  As for JAX, other subclasses of these are leaves, `SizedList` included.
- `None`, which is a tree without leaves, as for JAX.
  For PyTorch it is a leaf, so use `PyTree[Leaf | None]` if that matters.
- Classes that are registered with JAX or PyTorch, such as the modules of Equinox.
- What you register yourself, which needs neither of these:

```python
from typingkit.core import register_pytree_node


class Layer:
    def __init__(self, weights: Any, name: str) -> None:
        self.weights = weights
        self.name = name


register_pytree_node(Layer, lambda layer: ((layer.weights,), layer.name))
```

The function gives what is inside, and something that is equal for objects with the same structure.

A container that is a `Leaf` itself isn't looked into, as in `PyTree[tuple[int, int]]`.

Checking takes about 4 µs for each leaf.
Type checkers see `Any` for a `PyTree`, as they can't know what is registered.

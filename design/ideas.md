# Ideas

Status: notes, nothing here is planned or built.

## How strict to be

Follow NumPy at runtime: what works there should work with typingkit too, such as broadcasting.
Refuse only what goes against something that an annotation says.
There should be a way to say less for whoever wants less, such as `np.dtype[np.floating]` for any mix of floats.
Where it isn't clear how strict to be, pick what can be changed later.

## Hints about what was probably meant

Some annotations are allowed, but probably don't say what was meant.
A tool could point those out, with a code for each rule and what to write instead, as Ruff does.

The case that this came from is `F = TypeVar("F", bound=np.floating)` for the dtype of two arrays.
Type checkers accept `float32` with `float64` for it, but `enforce_types` refuses that.
The hint: list the dtypes, as in `TypeVar("F", np.float32, np.float64)`, or use a TypeVar for each if they may differ.
See [the same dtype](../docs/arrays.md#the-same-dtype).

Others that it could find:

- An annotation such as `x: Vector3 = array`, which checks nothing by itself.
- `tuple[3]` for a shape, instead of `tuple[Literal[3]]`.
- A TypeVar for a size that is used only once in a signature, so it is compared to nothing.
- `@enforce_types` on an `@overload`, instead of on the implementation.

Ways to build it:

- Hints in the errors that typingkit raises already.
  The least work, but only for code that runs and fails.
- A small command of its own, such as `python -m typingkit check`, that reads code with `ast`.
- A plugin for Flake8 or Pylint, which allow those.
  Ruff has no custom rules (December 2026), though it may take rules for libraries that are used widely.

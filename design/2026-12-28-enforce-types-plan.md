# `enforce_types` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `enforce_types`, which checks every annotation of a function, with a checker and rules that can be chosen in code or in `pyproject.toml`.

**Architecture:** typingkit binds sizes and checks its own types, in code that moves from `numpy/_typed/context.py` to `core`.
Everything else goes to a checker, which is a function that takes a value and a type.
A new package, `typingkit.checkers`, has the checkers, the rules and the settings.

**Tech Stack:** Python 3.12 to 3.15, `tomllib`, `typing_extensions`. beartype and typeguard are optional.

**Spec:** [`2026-12-28-enforce-types.md`](2026-12-28-enforce-types.md)

## Global Constraints

- Follow `AGENTS.md`: its commands, its rules, and one Conventional Commit per change.
  Don't push, tag or bump the version.
- `typingkit.core` and `typingkit.checkers` import without NumPy, beartype and typeguard, and in either order.
- `enforce_shapes` behaves as it does now, apart from its deprecation warning.
- The items of `Sized` containers always use the builtin checker, with no rules.
- Defaults of parameters are checked for sizes only.
- Don't add features to the mypy plugin.
  Only its paths change, in Task 5.
- "Run the checks" means all the type checkers, `ruff` and `rumdl` commands in `AGENTS.md`, and `uv run pytest`, on Python 3.14 and 3.12.

## Review Focus

1. An annotation that only exists under `if TYPE_CHECKING`: the first call raises the `NameError`, with a note that names the function. (Task 6)
2. A recursive alias, such as `type JSON = dict[str, JSON] | str`: is checked, or left to the checker, without recursing forever. (Task 6)
3. A generator passed as an `Iterable[int]`: isn't used up by checking. (Task 6)
4. A `pyproject.toml` that isn't valid TOML: a `ConfigError` that names the file. (Task 4)
5. A call with missing or too many arguments: Python's usual `TypeError`, not one of typingkit's. (Task 6)

## Files

| Path                                          | Responsibility                                             |
| --------------------------------------------- | ---------------------------------------------------------- |
| `src/typingkit/core/_matching.py` (new)       | The builtin checker: whether a value fits a type           |
| `src/typingkit/core/_validators.py`           | Lengths, and errors for items. Uses `_matching.py`         |
| `src/typingkit/core/_sizes.py`, `_dimexpr.py` | Moved from `numpy/_typed/`                                 |
| `src/typingkit/core/_binding.py` (new)        | Reads annotations and binds sizes, moved from `context.py` |
| `src/typingkit/core/_enforce.py` (new)        | `enforce_types`, and what it gives to the checker          |
| `src/typingkit/numpy/_typed/context.py`       | What is about arrays, plugged into `_binding.py`           |
| `src/typingkit/checkers/__init__.py` (new)    | Public names                                               |
| `src/typingkit/checkers/_rules.py` (new)      | `Rules`, `Checker`, `ConfigError`                          |
| `src/typingkit/checkers/_backends.py` (new)   | One function that makes each checker                       |
| `src/typingkit/checkers/_settings.py` (new)   | `configure`, `pyproject.toml`, and which settings win      |

---

### Task 1: `TypedNDArray` next to `@beartype`

**Files:**

- Modify: `src/typingkit/numpy/_typed/ndarray.py`, `pyproject.toml`, `CHANGELOG.md`
- Test: `tests/other_libraries/test_beartype.py`
- [ ] **Step 1:** Add `beartype>=0.23.1` and `typeguard>=4.4` to the `test` group, and as extras named `beartype` and `typeguard`.
      Run `uv lock`.
- [ ] **Step 2: Write the failing tests.**
      Start the file with `pytest.importorskip("beartype")`.

```python
@pytest.mark.parametrize("hint", [A, A[tuple[N]], A[tuple[Literal[3]], np.dtype[np.float64]]])
def test_array_annotations(hint: Any) -> None:
    @beartype
    def f(a: hint) -> None: ...

    f(TypedNDArray(np.zeros(3)))
    with pytest.raises(BeartypeCallHintViolation):
        f("a")

def test_with_enforce_shapes() -> None:
    @beartype
    @enforce_shapes
    def f(a: A[tuple[N]], b: A[tuple[N]]) -> None: ...

    f(TypedNDArray(np.zeros(3)), TypedNDArray(np.zeros(3)))
    with pytest.raises(DimensionError):
        f(TypedNDArray(np.zeros(3)), TypedNDArray(np.zeros(4)))
```

- [ ] **Step 3:** Run `uv run pytest tests/other_libraries/test_beartype.py`.
      Expected: FAIL with `BeartypeDecorHintNonpepNumpyException`.
- [ ] **Step 4:** After the class, at runtime only, set `TypedNDArray.__orig_bases__` to its first item and plain `np.ndarray`, with a comment on why.
- [ ] **Step 5:** Run the checks.
      Expected: PASS.
- [ ] **Step 6:** Commit as `fix(ndarray): allow TypedNDArray in functions under beartype`.

### Task 2: The builtin checker

**Files:**

- Create: `src/typingkit/core/_matching.py`
- Modify: `src/typingkit/core/_validators.py`, `CHANGELOG.md`
- Test: `tests/core/test_item_types.py`

**Interfaces:**

- Produces: `class Matcher(int_as_float: bool = True, bool_as_int: bool = True)`, with `fits(value: Any, expected: Any) -> bool` and `all_fit(items: Collection[Any], expected: Any) -> bool`.
  `DEFAULT_MATCHER: Matcher`.
- [ ] **Step 1:** Move `_is_assignable`, `_accepts_types`, `_are_assignable`, `_are_items_assignable` and what they need into `Matcher`.
      `_validators.py` calls `DEFAULT_MATCHER`.
      Update the imports in the tests.
      Behaviour stays the same.
- [ ] **Step 2:** Run the checks and `uv run python benchmarks/run.py list`.
      Expected: PASS, and no benchmark over 5% slower than before the task.
      Commit as `refactor(core): move the matching of types to its own module`.
- [ ] **Step 3: Write the failing tests.**

```python
class Movie(TypedDict):
    name: str
    year: NotRequired[int]

class Closer(Protocol):
    def close(self) -> None: ...

@pytest.mark.parametrize(("value", "expected", "fits"), [
    ({"name": "a"}, Movie, True),
    ({"name": "a", "year": 1}, Movie, True),
    ({"name": 1}, Movie, False),
    ({}, Movie, False),
    ({"name": "a", "other": 1}, Movie, True),   # May be from a class that extends it
    ("a", LiteralString, True),
    (1, LiteralString, False),
    (object(), Closer, True),          # Can't be checked
    (int, type[int], True),
    (bool, type[int], True),
    (str, type[int], False),
    (str, type[int | str], True),
    (str, type[Any], True),
    (1, type[int], False),
])
def test_special_types(value: Any, expected: Any, fits: bool) -> None:
    assert DEFAULT_MATCHER.fits(value, expected) is fits

@pytest.mark.parametrize(("matcher", "value", "expected", "fits"), [
    (Matcher(int_as_float=False), 1, float, False),
    (Matcher(int_as_float=False), 1.5, float, True),
    (Matcher(int_as_float=False), 1, complex, False),
    (Matcher(int_as_float=False), [1], list[float], False),
    (Matcher(bool_as_int=False), True, int, False),
    (Matcher(bool_as_int=False), True, float, False),
    (Matcher(bool_as_int=False), True, bool, True),
    (Matcher(bool_as_int=False), True, int | str, False),
    (Matcher(bool_as_int=False), {"a": True}, dict[str, int], False),
])
def test_rules(matcher: Matcher, value: Any, expected: Any, fits: bool) -> None:
    assert matcher.fits(value, expected) is fits
```

- [ ] **Step 4:** Run `uv run pytest tests/core/test_item_types.py`.
      Expected: the new cases FAIL.
- [ ] **Step 5:** Implement them.
      For a `TypedDict`, read its types with `read_annotations`, and its keys from `__required_keys__` and `__optional_keys__`.
      Other keys are allowed, as in type checkers, unless it is `closed=True`.
      With `extra_items`, check their values.
- [ ] **Step 6:** Run the checks.
      Add two lines to the changelog: the types that work now, and **Breaking** for `type[int]`, which refuses other classes.
- [ ] **Step 7:** Commit as `fix(core)!: check TypedDict, LiteralString, protocols and type[...]`.

### Task 3: Checkers and rules

**Files:**

- Create: `src/typingkit/checkers/__init__.py`, `_rules.py`, `_backends.py`
- Test: `tests/checkers/test_backends.py`

**Interfaces:**

- Consumes: `Matcher`, imported inside of the function that needs it, so that `checkers` doesn't import `core`.
- Produces:
  - `type Checker = Callable[[Any, Any], object]`
  - `@dataclass(frozen=True) class Rules`, with `int_as_float: bool | None = None`, `bool_as_int: bool | None = None` and `items: Literal["all", "some"] | None = None`
  - `class ConfigError(ValueError)`
  - `class Backend(NamedTuple)`, with `check: Checker` and `refusals: tuple[type[Exception], ...]`, the errors that mean that a value doesn't fit
  - `make_backend(checker: Checker | str | None, rules: Rules) -> Backend | None`
- [ ] **Step 1: Write the failing tests.**
      `None` is a rule that isn't set, and `ERROR` means a `ConfigError`.

```python
@pytest.mark.parametrize(("checker", "rule", "setting", "value", "hint", "fits"), [
    ("builtin", "int_as_float", None, 1, float, True),
    ("builtin", "int_as_float", False, 1, float, False),
    ("builtin", "bool_as_int", False, True, int, False),
    ("builtin", "items", "all", LAST_IS_WRONG, list[int], False),
    ("builtin", "items", "some", LAST_IS_WRONG, list[int], False),
    ("beartype", "int_as_float", None, 1, float, False),
    ("beartype", "int_as_float", True, 1, float, True),
    ("beartype", "bool_as_int", None, True, int, True),
    ("beartype", "bool_as_int", False, [True], list[int], False),
    ("beartype", "items", "some", [1], list[int], True),
    ("beartype", "items", "all", [1], list[int], ERROR),
    ("typeguard", "int_as_float", True, 1, float, True),
    ("typeguard", "int_as_float", False, 1, float, ERROR),
    ("typeguard", "bool_as_int", False, True, int, ERROR),
    ("typeguard", "items", None, LAST_IS_WRONG, list[int], True),
    ("typeguard", "items", "all", LAST_IS_WRONG, list[int], False),
])
```

Also test that:

- `make_backend("beartyp", Rules())` raises a `ConfigError` with `beartype` in its message.
- `make_backend("json:dumps", Rules())` uses that function, and `"json:nothing"` raises a `ConfigError`.
- `make_backend(None, Rules())` and `make_backend("none", Rules())` are `None`.
- Without beartype installed, `make_backend("beartype", Rules())` raises a `ModuleNotFoundError` with `pip install "typingkit[beartype]"` in a note.
- [ ] **Step 2:** Run `uv run pytest tests/checkers`.
      Expected: FAIL, as there is no `typingkit.checkers`.
- [ ] **Step 3:** Implement it.
  - beartype: `die_if_unbearable`, with a `BeartypeConf`.
    `is_pep484_tower=True` gives `int_as_float`.
    `hint_overrides` of `int` to `Annotated[int, Is[...]]` gives `bool_as_int=False`.
    It refuses with `BeartypeCallHintViolation`.
  - typeguard: `check_type`.
    `CollectionCheckStrategy.ALL_ITEMS` gives `items="all"`.
    It refuses with `TypeCheckError`.
  - A function: refuses with any `Exception`.
- [ ] **Step 4:** Run the checks.
      Expected: PASS.
- [ ] **Step 5:** Commit as `feat(checkers): add checkers and rules`.

### Task 4: Settings

**Files:**

- Create: `src/typingkit/checkers/_settings.py`
- Test: `tests/checkers/test_settings.py`

**Interfaces:**

- Consumes: `Rules`, `ConfigError`, `Backend`, `make_backend`.
- Produces:
  - `UNSET`, for a `checker` that isn't given, as `None` means no checker
  - `configure(package: str, *, checker: Checker | str | None = UNSET, rules: Rules | None = None) -> None`, public
  - `backend_for(func: Callable[..., Any], checker: Checker | str | None, rules: Rules | None) -> Backend | None`
- [ ] **Step 1: Write the failing tests**, with projects made in `tmp_path`:

| Test                                   | Expected                                                                           |
| -------------------------------------- | ---------------------------------------------------------------------------------- |
| `test_nearest_file_wins`               | The `pyproject.toml` nearest to the module, even if it has no `[tool.typingkit]`   |
| `test_working_directory_is_ignored`    | `chdir` to another project changes nothing for a module with a file                |
| `test_no_file_uses_working_directory`  | A function made with `exec` uses the working directory                             |
| `test_site_packages_get_no_settings`   | A module in `project/.venv/lib/python3.14/site-packages/` gets the builtin checker |
| `test_order`                           | Argument, then `configure`, then the file, then the default                        |
| `test_each_rule_by_itself`             | `bool-as-int` from the file and `int_as_float` from the argument both apply        |
| `test_configure_covers_subpackages`    | `configure("a")` applies to `a.b`, not to `ab`. `configure("a.b")` wins over it    |
| `test_rules_with_own_function`         | `ConfigError` if both are arguments. Those of the file are left out                |
| `test_rule_that_checker_cannot_follow` | `items = "all"` in the file, with `checker="beartype"`, is a `ConfigError`         |
| `test_unknown_name`                    | `bool-as-imt` is a `ConfigError` that says `bool-as-int` and the path of the file  |
| `test_wrong_type`                      | `bool-as-int = "no"` is a `ConfigError`                                            |
| `test_invalid_toml`                    | A `ConfigError` with the path of the file                                          |

- [ ] **Step 2:** Run `uv run pytest tests/checkers/test_settings.py`.
      Expected: FAIL.
- [ ] **Step 3:** Implement it.
      Find the file with `sys.modules[func.__module__].__file__`, after `inspect.unwrap`.
      A path with a `site-packages` or `dist-packages` folder has no settings.
      Read each file once.
- [ ] **Step 4:** Test in `tests/test_public_api.py` that `typingkit.checkers` and `typingkit.core` import without `numpy beartype typeguard`.
      Run the checks.
      Expected: PASS.
- [ ] **Step 5:** Commit as `feat(checkers): read settings from pyproject.toml`.

### Task 5: Move the binding of sizes to `core`

Nothing changes for users.

**Files:**

- Create: `src/typingkit/core/_binding.py`
- Move: `numpy/_typed/_sizes.py` to `core/_sizes.py`, and `numpy/_typed/dimexpr.py` to `core/_dimexpr.py`
- Modify: `numpy/_typed/context.py`, `numpy/_typed/ndarray.py`, `numpy/dims.py`, and the paths in `mypy_plugin.py` and `tests/`

**Interfaces:**

- Produces, in `core/_binding.py`:
  - `class Parsed(ABC)`, for one annotation that typingkit checks, with:
    - `size_error: type[Exception]`
    - `dims: tuple[Any, ...]`, its sizes as written
    - `accepts(value: Any) -> bool`
    - `check(value: Any) -> Iterable[tuple[Any, int, int | None]]`, which raises if the value is wrong, and yields each size with its TypeVar and dimension
  - `register_reader(reader: Callable[[Any], Parsed | None]) -> None`
  - `Checked`, `Function` and `Call`, from `context.py` without the underscore
- `numpy/_typed/context.py` keeps `enforce_shapes`, and registers a reader for `TypedNDArray`, `np.ndarray[...]` and `ArrayCheck`.
- [ ] **Step 1:** Note the output of `uv run python benchmarks/run.py enforce`.
- [ ] **Step 2:** Move the two files, and update every import and path.
- [ ] **Step 3:** Run the checks and the tests of the mypy plugin.
      Expected: PASS.
      Commit as `refactor(core): move computed sizes out of the NumPy part`.
- [ ] **Step 4:** Move the rest, with the interfaces above.
- [ ] **Step 5:** Run the checks, and those with PyTorch and JAX.
      Expected: PASS, with no test changed other than its imports.
      The benchmarks of Step 1 are at most 5% slower.
- [ ] **Step 6:** Commit as `refactor(core): bind sizes without needing NumPy`.

### Task 6: `enforce_types`

**Files:**

- Create: `src/typingkit/core/_enforce.py`
- Modify: `src/typingkit/core/__init__.py`, `core/generics.py`, `numpy/_typed/ndarray.py`, `numpy/_typed/_arrays.py`
- Test: `tests/core/test_enforce_types.py`, `tests/arrays/test_static.py`

**Interfaces:**

- Consumes: `backend_for`, `UNSET`, `Function`, `Call`.
- Produces:
  - `enforce_types(func, /)` and `enforce_types(*, checker=UNSET, rules=None)`, as overloads that keep `Callable[P, R]`
  - `class AnnotationError(TypeError)`
  - `RuntimeGeneric.__runtime_generic_plain_type__() -> Any`, a class method: `_runtime_view_of_`, or else the class itself.
    `np.ndarray | np.generic` for `TypedNDArray`, and `_array_type_` for `ArrayCheck`
  - `plain_annotation(annotation: Any) -> Any`, what the checker gets
- [ ] **Step 1: Write the failing tests for `plain_annotation`.**

| Annotation                               | The checker gets                               |
| ---------------------------------------- | ---------------------------------------------- |
| `int`, `list[str]`, `Literal[3]`         | The same object                                |
| `SizedList[N, int]`                      | `list`                                         |
| `tuple[Vector[N], int]`                  | `tuple[np.ndarray \| np.generic, int]`         |
| `Vector[N] \| None`                      | `np.ndarray \| np.generic \| None`             |
| `Annotated[int, "note"]`                 | The same object, so beartype's validators work |
| `N`, bound to `int`                      | `int`                                          |
| `T`, `T: (int, str)`, `T` bound to `str` | `Any`, `int \| str`, `str`                     |
| `Callable[[Vector[N]], T]`               | `Callable[[np.ndarray \| np.generic], Any]`    |
| `Self`, `P.args`, `P.kwargs`             | `Any`                                          |
| `TypeGuard[int]`, `TypeIs[int]`          | `bool`                                         |
| `type V = SizedList[N, int]`             | `list`                                         |
| A recursive `type`                       | The same object                                |
| `tuple[int, *tuple[str, ...]]`           | The same object                                |

- [ ] **Step 2:** Run them.
      Expected: FAIL.
      Implement `plain_annotation`, and run them again.
      Expected: PASS.
- [ ] **Step 3: Write the failing tests for the decorator.**

```python
@enforce_types
def greet(name: str, times: int = None) -> str:  # type: ignore[assignment]
    return name if times is None else name * times

def test_parameters() -> None:
    assert greet("a") == "a"                     # The default isn't checked
    with pytest.raises(AnnotationError, match=r"greet\(\.\.\.\), parameter `name`") as info:
        greet(1)
    assert info.value.__cause__ is not None

def test_wrong_calls_are_those_of_python() -> None:
    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        greet()
    with pytest.raises(TypeError, match="takes from 1 to 2 positional arguments"):
        greet("a", 1, 2)

@enforce_types
def zeros(n: N) -> SizedList[N, int]:
    return SizedList([0] * 3)

def test_int_is_a_size() -> None:
    assert zeros(3) == [0, 0, 0]
    with pytest.raises(SizeError):
        zeros(4)

@enforce_types
def smaller(a: N, b: N) -> N:                    # No container has the size N
    return min(a, b)

def test_int_is_not_always_a_size() -> None:
    assert smaller(1, 2) == 1

@enforce_types
def rows(items: list[SizedList[N, int]]) -> None: ...

def test_inside_containers() -> None:
    rows([SizedList([1]), SizedList([2])])
    with pytest.raises(SizeError, match="item 1"):
        rows([SizedList([1]), SizedList([1, 2])])
```

Also test:

- The return value, `*args`, `**kwargs`, an `async` function, and a method.
- `shape: tuple[M, N]` binds both sizes.
  `sizes: list[N]` binds none.
- `n: N` in a method of `class Model(RuntimeGeneric[N])` is compared to the size of the instance.
  `True` binds nothing.
- Containers inside `dict` values, `set`, `deque`, and `list[tuple[...]]`.
- A generator given as `Iterable[int]` still yields every item.
- A `str` where a `Vector[N]` is expected raises an `AnnotationError`.
  `enforce_shapes` still ignores it.
- `checker=None` ignores `greet(1)`, and still raises the `SizeError` of `zeros(4)`.
- `checker="beartype"` and `"typeguard"` raise an `AnnotationError` for `greet(1)`, with their own error as the cause.
- A hint that beartype doesn't support raises beartype's own error.
- `RuntimeOptions.scoped(validate=False)` turns everything off.
- A name that exists only under `TYPE_CHECKING` raises a `NameError`, with a note that names the function.
- `type JSON = dict[str, JSON] | str` as a parameter accepts `{"a": "b"}`.
- [ ] **Step 4:** Run `uv run pytest tests/core/test_enforce_types.py`.
      Expected: FAIL.
- [ ] **Step 5:** Implement it.
      Sizes are checked first, then the checker runs.
      Work out the annotations and the backend once, on the first call.
- [ ] **Step 6:** Run each test in `tests/arrays/test_enforce_shapes.py` with both decorators, by a fixture.
      Mark the ones where `enforce_types` is stricter, with the reason.
- [ ] **Step 7:** Add to `tests/arrays/test_static.py` that `enforce_types`, with and without arguments, keeps the types of parameters and results, also for an `async` function.
- [ ] **Step 8:** Run the checks.
      Expected: PASS.
- [ ] **Step 9:** Commit as `feat(core): add enforce_types`.

### Task 7: Replace `enforce_shapes`, and the docs

**Files:**

- Create: `docs/checking-functions.md`, `docs/reference/checkers.md`
- Modify: `numpy/__init__.py`, `torch.py`, `jax.py`, `context.py`, `zensical.toml`, `README.md`, `USAGE.md`, `docs/`, the skill, `AGENTS.md`, `CHANGELOG.md`, `benchmarks/run.py`, `pyproject.toml`
- [ ] **Step 1: Write the failing test.**
      `enforce_shapes(f)` raises a `DeprecationWarning` that says `Use enforce_types instead. It will be removed in 0.6.0.`, on the line of the user.
- [ ] **Step 2:** Use `typing_extensions.deprecated`.
      Export `enforce_types` from `typingkit.numpy`, `.torch` and `.jax`.
      Outside of its own tests, use `enforce_types` everywhere.
- [ ] **Step 3:** Write the guide, with examples that run as tests:
  - What is checked, and how `n: N` works
  - Choosing a checker, with the table of rules from the spec, and that beartype and typeguard skip items
  - Settings, and that a published library has to call `configure`
  - Moving from `enforce_shapes`: `enforce_types(checker=None)` is the closest
- [ ] **Step 4:** Move the parts about `enforce_shapes` from `docs/arrays.md` there.
      Update the limitations: `@beartype` by itself doesn't check shapes.
- [ ] **Step 5:** Add `checkers` to the tests of public names and of the reference.
      Add benchmarks for `enforce_types`: with two arrays, with an `int` and a `str`, and with `checker=None`.
- [ ] **Step 6:** Run the checks, those with PyTorch and JAX, and `uv run zensical build --clean --strict`.
      Expected: PASS.
- [ ] **Step 7:** Commit as `feat!: deprecate enforce_shapes for enforce_types`.

## After this

A release as 0.5.0, when you say so.
Then batch axes, `tuple[*Batch, N]`, and `TypedDataclass`, each with its own design.

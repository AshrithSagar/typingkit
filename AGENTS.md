# Working on typingkit

Instructions for coding agents that change this repository.
To write code that uses typingkit, read the [skill](src/typingkit/.agents/skills/typingkit/SKILL.md) or the [docs](docs/index.md) instead.

typingkit checks generic types at runtime: array shapes and dtypes, the length and items of containers, and the annotations of functions.
The same annotations also work in static type checkers.

## Commands

```shell
uv sync                                                        # Install everything
uv run pytest                                                  # Tests, including the examples in the docs
uv run ruff check --select I --fix src tests benchmarks        # Sort imports
uv run ruff format src tests benchmarks                        # Format
uv run rumdl fmt .                                             # Format Markdown
uv run python benchmarks/run.py                                # Time the checks
uv run --with pydantic --with jaxtyping --with torch --with jax python benchmarks/compare.py  # Next to other libraries, for docs/performance.md
uv run zensical serve                                          # Preview the docs site
```

Every type checker must have no errors, and basedpyright no warnings:

```shell
uv run mypy src benchmarks
uv run mypy --allow-untyped-calls --no-strict-equality --no-warn-return-any tests/*.py tests/core tests/arrays tests/checkers
uv run basedpyright --warnings src tests/arrays/test_static.py
uv run pyright src tests/arrays/test_static.py
uv run ty check src tests/arrays/test_static.py
uv run pyrefly check
uv run zuban check src tests/arrays/test_static.py
```

If one of them is wrong about a line, rewrite it so that they all agree, such as with a variable of type `Any`.
Else use a comment for Mypy and one for Pyright, or a rule in `pyproject.toml` for the others, which don't read those.
`warn_unused_ignores` is off, as an ignore may be for zuban only.

Run the tests on the oldest Python too, as typing internals differ between versions:

```shell
uv run --isolated --python 3.12 --no-default-groups --group dev --group test pytest
```

The mypy plugin's tests aren't part of pytest:

```shell
uv run python tests/mypy_plugin/test_mypy_plugin_logic.py
uv run mypy tests/mypy_plugin/test_mypy_plugin_expected.py
```

The stress tests do random operations, and compare the results with those of NumPy and the builtins.
They try few by default, and many with:

```shell
HYPOTHESIS_PROFILE=stress uv run pytest tests/stress
```

The tests of other libraries are skipped unless those are installed.
TensorFlow and MLX need an environment of their own, as they may lack a version for the newest Python or NumPy:

```shell
uv run --with torch --with jax pytest tests/other_libraries
uv run --with torch --with jax basedpyright --warnings src tests/other_libraries/*_static.py  # And the others, as above
```

## Where things are

| Path                                       | Contents                                                                                  |
| ------------------------------------------ | ----------------------------------------------------------------------------------------- |
| `src/typingkit/core/generics.py`           | `RuntimeGeneric`, which everything else builds on                                         |
| `src/typingkit/core/_options.py`           | `RuntimeOptions` and `scoped()`                                                           |
| `src/typingkit/core/_enforce.py`           | `enforce_types`: reads a function's signature, and checks each call                       |
| `src/typingkit/core/_binding.py`           | What each annotation says, and the sizes that one call binds                              |
| `src/typingkit/core/_parsed.py`            | Finds the sizes in typingkit's own types, and registers readers of others                 |
| `src/typingkit/core/_quick.py`             | Writes code for functions and dataclasses that are checked often, to accept what is right |
| `src/typingkit/core/_dims.py`              | Parts of a shape with any number of dimensions, such as `*Batch`, and broadcasting        |
| `src/typingkit/core/_instances.py`         | The sizes that an instance keeps between calls of its methods                             |
| `src/typingkit/core/_plain.py`             | Replaces typingkit's own types in an annotation, for the checker                          |
| `src/typingkit/core/_names.py`             | Finds the names around a function or class, for annotations that are strings              |
| `src/typingkit/core/_overloads.py`         | Finds the `@overload` that a call is for, and compares the result to it                   |
| `src/typingkit/core/_self.py`              | What `Self` is in a method, which is read once for each class                             |
| `src/typingkit/core/_matching.py`          | The builtin checker: whether a value fits a type                                          |
| `src/typingkit/core/_callables.py`         | Whether a function fits a `Callable[[int], str]`                                          |
| `src/typingkit/core/_protocols.py`         | Whether a value has what a `Protocol` needs                                               |
| `src/typingkit/core/_values.py`            | The rules of `annotated-types`, such as `Gt(0)`, read without importing it                |
| `src/typingkit/core/_array_values.py`      | The rules about every number in an array, for all libraries                               |
| `src/typingkit/values.py`                  | `Positive` and others, which do need it                                                   |
| `src/typingkit/core/_dimexpr.py`           | Dimension operators, and how they are evaluated                                           |
| `src/typingkit/core/_adapters.py`          | Finds the adapter for the annotations of one type checker, if the settings have it        |
| `src/typingkit/_pyrefly.py`                | The one for Pyrefly. Only this file may know about it                                     |
| `src/typingkit/core/_check_type.py`        | `check_type` and `fits_type`, which check a value inside of a function                    |
| `src/typingkit/core/_generators.py`        | Checks generators, whose body runs after the call                                         |
| `src/typingkit/core/_tree.py`              | `PyTree`: what is in one, and its structure. `_binding.py` checks them                    |
| `src/typingkit/core/_running.py`           | The calls that those add sizes to. Only for functions that use them, as it takes time     |
| `src/typingkit/core/_sizes.py`             | The sizes in effect while a checked function runs, and those of inherited TypeVars        |
| `src/typingkit/core/`                      | The `Sized` containers, one file each, and their shared `_` modules                       |
| `src/typingkit/checkers/`                  | The checkers that can check values, and the rules they follow                             |
| `src/typingkit/checkers/_import_hook.py`   | `install_import_hook`: adds decorators to the code of a module                            |
| `src/typingkit/core/_hooked.py`            | Those decorators, which have to work for code that wasn't written for typingkit           |
| `src/typingkit/strategies.py`              | Random values from types, with Hypothesis. `numpy/_typed/_made.py` makes the arrays       |
| `src/typingkit/_pytest_plugin.py`          | The same for pytest. Loaded in every run of it, so must import nothing                    |
| `src/typingkit/_notebook.py`               | The same for notebooks                                                                    |
| `src/typingkit/_environment.py`            | `TYPINGKIT_DISABLE`                                                                       |
| `src/typingkit/numpy/_typed/`              | `TypedNDArray`, and how arrays are read for `_parsed.py`                                  |
| `src/typingkit/numpy/_typed/_static.pyi`   | What type checkers see for operations on arrays                                           |
| `src/typingkit/numpy/_typed/_static_*.pyi` | The same for PyTorch and JAX. Change the rules in all of them                             |
| `src/typingkit/torch.py`, `jax.py`         | Checks for tensors of other libraries. They share `numpy/_typed/_arrays.py`               |
| `src/typingkit/tensorflow.py`, `mlx.py`    | The same, without rules for type checkers. `arrays.py` is for any other library           |
| `src/typingkit/numpy/dims.py`              | The public dimension operators                                                            |
| `src/typingkit/_compat.py`                 | Differences between Python versions                                                       |
| `docs/`, `zensical.toml`                   | The docs site. `docs/reference/` lists each public name                                   |
| `src/typingkit/mypy_plugin.py`             | Experimental. Don't extend it, or make features depend on it                              |

The tests have a folder for each part, and a file for each topic:

| Path                     | Contents                                                                           |
| ------------------------ | ---------------------------------------------------------------------------------- |
| `tests/core/`            | `RuntimeGeneric`, options, annotations, `enforce_types` and the `Sized` containers |
| `tests/arrays/`          | `TypedNDArray`, sizes in functions, and dimension operators                        |
| `tests/checkers/`        | The checkers, their rules and settings                                             |
| `tests/other_libraries/` | PyTorch, JAX, ...                                                                  |
| `tests/stress/`          | Random operations, threads, memory and limits                                      |
| `tests/mypy_plugin/`     | The mypy plugin. Not part of pytest                                                |
| `tests/*.py`             | The package as a whole: examples in the docs, and public names                     |

Add a test to the file of its topic, or a case to a table there, rather than a new file for each change.

`X[int](...)` works through `RuntimeGeneric.__class_getitem__`, which returns an alias.
Calling the alias creates the object, then calls its `__runtime_generic_validate__`.
To add a check, override that method, not `__runtime_generic_post_init__`.

## Rules

- Support Python 3.12 to 3.15.
  3.14 and 3.15 matter most, and 3.12 and 3.13 are for backward compatibility.
  Don't work around features of Python that those lack.
  Say in `docs/limitations.md` what needs a newer version.
  Import `TypeVar` from `typing_extensions`, as its defaults need Python 3.13.
- Names in NumPy that exist only in its stubs, such as `np._OrderKACF`, must stay out of code that runs.
- Both `typing.Union[X, Y]` and `X | Y` must work.
  Use the helpers in `_compat.py`.
- Arrays behave like NumPy arrays, and containers like the builtins they extend.
  A check may refuse a value when it is made, or a change to a container.
  Everything else has to give the same result as without typingkit, which `tests/arrays/test_numpy_compat.py` checks for arrays.
- Export public names in `__all__` of `typingkit.core`, `typingkit.checkers`, `typingkit.values`, `typingkit.strategies` or `typingkit.numpy`.
  Everything else is private.
  Add them to `docs/reference/` too, which shows their docstrings as Markdown.
- typingkit works the same with every type checker.
  What only one of them knows needs a setting to turn it on, and goes in an adapter of its own.
- Checks must respect `RuntimeOptions`, including `scoped()`.
- `_quick.py` may only accept what the other checks accept, as nothing else looks at that again.
  What it doesn't know has to go to those, which raise all errors.
  When you change what they accept, run `HYPOTHESIS_PROFILE=stress uv run pytest tests/stress/test_quick.py`, which compares the two for random functions.
- Constructors are a hot path.
  Run the benchmarks before and after changing `generics.py`, or what it calls.

## Tests and docs

- Add a test that fails without your change.
- Python examples in `README.md`, `docs/` and the skill run as tests, in order, in one namespace per file.
  An example must raise if a comment on it says `Fails` or names an error, such as `ShapeError`.
- When you change behaviour that users see, update `docs/`, and the skill if it covers it.
  Add a line to `CHANGELOG.md` under `## Unreleased`, with **Breaking** if code that worked may fail.

### Static types

`_static.pyi` holds the rules for what type checkers see, such as that `T` swaps the dimensions of a matrix.
Add a case to `tests/arrays/test_static.py` for each rule.
Its `assert_type` is checked by type checkers, and at runtime against the array that NumPy returns, so a wrong rule fails.
When a result can't be known, say `tuple[Any, ...]` rather than guess.

## Commits

- One change per commit, and the tests pass at each one.
- Use [Conventional Commits](https://www.conventionalcommits.org), such as `fix(ndarray): treat a bound size of 0 as bound`.
  Add a `!` for a breaking change, as in `feat(core)!: ...`.
- Don't add co-author or "generated by" lines.
- Don't push, tag or bump the version unless asked.

## Versions

While everything is experimental, the size of a change decides, and not whether it breaks something:

| Change                                                                       | Version, from 0.6.0 |
| ---------------------------------------------------------------------------- | ------------------- |
| Fixes, docs, additions, and small changes, also those marked **Breaking**    | 0.6.1               |
| Large changes, such as a new part of the API, or removing a deprecated one   | 0.7.0               |
| The API is stable, which the maintainer decides                              | 1.0.0               |

- Mark each breaking change with **Breaking** in `CHANGELOG.md`, as the version doesn't show it.
- Stricter checks are breaking, at runtime and in type checkers, even if the code they refuse was wrong.
- Group changes, rather than release each one.
- To release, rename `## Unreleased` in `CHANGELOG.md` to the version, and commit that with the bump as `chore: bump to v0.6.1`.
  Once the tests pass on `main`, push an annotated tag, `git tag -a v0.6.1 -m v0.6.1 && git push origin v0.6.1`.
  `.github/workflows/python-publish.yml` does the rest: it runs the tests, uploads to PyPI, and makes a GitHub release with that part of the changelog.
  Don't run `uv publish` too, as PyPI takes each file only once.
- If a release fails before the upload to PyPI, fix it in a new version, or run the failed jobs again if the code isn't the reason.
- PyPI accepts that workflow as a [trusted publisher](https://docs.pypi.org/trusted-publishers/), which is set in the settings of the project there: owner `AshrithSagar`, repository `typingkit`, workflow `python-publish.yml`, environment `pypi`.

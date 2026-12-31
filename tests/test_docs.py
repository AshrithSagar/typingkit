"""
Documentation examples
=======
Runs the Python examples in the README, ``docs/`` and the agent skill, in order.

An example is expected to raise when a comment on it, or right below it, says
``Fails`` or names an error such as ``ShapeError``. Otherwise it must run.
"""
# tests/test_docs.py

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parent.parent
EXPECTED_TO_RAISE = re.compile(r"#.*(\bFails\b|\b\w+Error\b)")


def _examples(markdown: str) -> Iterator[tuple[str, bool]]:
    """Yield each top-level statement, and whether it is expected to raise."""
    for block in re.findall(
        r"^```python\n(.*?)^```", markdown, re.DOTALL | re.MULTILINE
    ):
        lines = block.splitlines()
        statements = ast.parse(block).body
        starts = [
            min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
            for node in statements
        ]
        for start, end in zip(starts, [*starts[1:], len(lines) + 1]):
            source = "\n".join(lines[start - 1 : end - 1])
            yield source, EXPECTED_TO_RAISE.search(source) is not None


@pytest.mark.parametrize(
    "module",
    "checkers core strategies numpy torch jax tensorflow mlx arrays".split(),
)
def test_reference_has_every_public_name(module: str) -> None:
    source = ROOT / "src/typingkit" / module
    source = source / "__init__.py" if source.is_dir() else source.with_suffix(".py")
    (names,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__"
    ]
    page = (ROOT / f"docs/reference/{module}.md").read_text(encoding="utf-8")
    # The other modules have these from ``typingkit.numpy``, and only say so
    shared = "and the errors are those of" in page
    missing = [
        name
        for name in names
        if not re.search(rf"\b{name}\b", page) and not (shared and "Error" in name)
    ]
    assert not missing


SKILL = "src/typingkit/.agents/skills/typingkit/SKILL.md"


OTHER_LIBRARIES = "docs/pytorch-and-jax.md"
GUIDES = sorted(
    name
    for path in (ROOT / "docs").rglob("*.md")
    if "```python" in path.read_text(encoding="utf-8")
    if (name := path.relative_to(ROOT).as_posix()) != OTHER_LIBRARIES
)


def test_examples_with_other_libraries() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    test_examples(OTHER_LIBRARIES)


@pytest.mark.parametrize("name", ["README.md", *GUIDES, SKILL])
def test_examples(name: str) -> None:
    examples = list(_examples((ROOT / name).read_text(encoding="utf-8")))
    assert examples

    namespace: dict[str, Any] = {}
    line = 0
    for source, raises in examples:
        # Each on lines of its own, as Python tells overloads apart by those
        code = "\n" * line + source
        line += source.count("\n") + 1
        try:
            exec(code, namespace)
        except Exception as error:
            if not raises:
                pytest.fail(f"Example raised {error!r}:\n\n{source}")
        else:
            if raises:
                pytest.fail(f"Example should have raised:\n\n{source}")

"""
Documentation examples
=======
Runs the Python examples in the README, USAGE, the guides and the agent skill, in order.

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


SKILL = "src/typingkit/.agents/skills/typingkit/SKILL.md"


GUIDES = ["docs/runtime-generics.md", "docs/limitations.md"]


OTHER_LIBRARIES = "docs/pytorch-and-jax.md"


def test_examples_with_other_libraries() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    test_examples(OTHER_LIBRARIES)


@pytest.mark.parametrize("name", ["README.md", "USAGE.md", *GUIDES, SKILL])
def test_examples(name: str) -> None:
    examples = list(_examples((ROOT / name).read_text(encoding="utf-8")))
    assert any(raises for _, raises in examples)

    namespace: dict[str, Any] = {}
    for source, raises in examples:
        try:
            exec(source, namespace)
        except Exception as error:
            if not raises:
                pytest.fail(f"Example raised {error!r}:\n\n{source}")
        else:
            if raises:
                pytest.fail(f"Example should have raised:\n\n{source}")

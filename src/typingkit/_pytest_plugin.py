"""
Pytest plugin
=======
Checks packages while their tests run, and at no other time. It is loaded in every run of
pytest, so it imports nothing until it is used.
"""
# src/typingkit/_pytest_plugin.py

from typing import Any

import pytest

_OPTION = "typingkit_packages"


def pytest_addoption(parser: pytest.Parser) -> None:
    text = "Packages whose functions typingkit checks, separated by commas"
    parser.getgroup("typingkit").addoption(
        "--typingkit-packages", dest=_OPTION, metavar="NAMES", help=text
    )
    parser.addini(_OPTION, "Packages whose functions typingkit checks", type="args")


@pytest.hookimpl(tryfirst=True)  # A conftest.py may import them
def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    given: str | None = getattr(early_config.known_args_namespace, _OPTION, None)
    names: list[str] = (
        early_config.getini(_OPTION)
        if given is None
        else [name.strip() for name in given.split(",") if name.strip()]
    )
    if names:
        from typingkit.checkers import install_import_hook

        hook: Any = install_import_hook(names)
        early_config.add_cleanup(hook.uninstall)

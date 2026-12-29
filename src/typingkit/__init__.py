"""
TypingKit
=======
"""
# src/typingkit/__init__.py

from typing import Any


def load_ipython_extension(ipython: Any) -> None:
    """Check the functions of a notebook, with ``%load_ext typingkit``."""
    from typingkit._notebook import load

    load(ipython)


def unload_ipython_extension(ipython: Any) -> None:
    """Stop that, with ``%unload_ext typingkit``."""
    from typingkit._notebook import unload

    unload(ipython)

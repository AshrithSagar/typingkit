"""
Notebooks
=======
Checks the functions of the cells that run after ``%load_ext typingkit``.
"""
# src/typingkit/_notebook.py

from typing import Any

from typingkit._environment import IS_DISABLED
from typingkit.checkers._import_hook import Transformer, register
from typingkit.checkers._settings import UNSET


def load(ipython: Any) -> None:
    unload(ipython)  # Else it would be there twice
    if not IS_DISABLED:
        ipython.ast_transformers.append(Transformer(register(UNSET, None)))


def unload(ipython: Any) -> None:
    ipython.ast_transformers[:] = [
        transformer
        for transformer in ipython.ast_transformers
        if not isinstance(transformer, Transformer)
    ]

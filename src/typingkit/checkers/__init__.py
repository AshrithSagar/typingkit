"""
Checkers
=======
Which checker checks the values, and what it accepts.
"""
# src/typingkit/checkers/__init__.py

from typingkit.checkers._rules import Checker, ConfigError, Rules
from typingkit.checkers._settings import configure

__all__ = [
    "Checker",
    "Rules",
    "configure",
    "ConfigError",
]

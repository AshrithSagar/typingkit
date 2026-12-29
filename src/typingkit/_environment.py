"""
Environment variables
=======
"""
# src/typingkit/_environment.py

import os

_NAME = "TYPINGKIT_DISABLE"


def _is_disabled() -> bool:
    value = os.environ.get(_NAME, "")
    match value.strip().lower():
        case "1" | "true" | "yes" | "on":
            return True
        case "" | "0" | "false" | "no" | "off":
            return False
        case _:
            raise ValueError(f"{_NAME} has to be 1 or 0, got {value!r}")


IS_DISABLED: bool = _is_disabled()
"""Whether nothing is checked at all. Read once, so that functions can stay as they are."""

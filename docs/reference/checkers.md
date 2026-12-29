# typingkit.checkers

Which checker `enforce_types` uses, and what it accepts.
For an introduction, see [Checking functions](../checking-functions.md#choosing-a-checker).

::: typingkit.checkers.configure

::: typingkit.checkers.Rules

::: typingkit.checkers.install_import_hook

::: typingkit.checkers.ImportHook
    options:
      members: [uninstall]

## `Checker`

The type of a checker of your own: a function that takes a value and a type, and raises any error if they don't fit.
What it returns is ignored.

## Errors

::: typingkit.checkers.ConfigError

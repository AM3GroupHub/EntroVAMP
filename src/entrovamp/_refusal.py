"""One-line refusals: the exception for a missing config key, and the switch back to a traceback.

The command line and the svib driver turn a library exception into a one-line ``SystemExit``;
with ``ENTROVAMP_TRACEBACK=1``, :func:`traceback_if_asked`, called first in such an ``except``
block, re-raises the exception instead. Of the KeyErrors, only :class:`ConfigKeyError` is a refusal."""
from __future__ import annotations

import os

#: Set to anything but empty or 0, a refusal keeps its exception and traceback.
TRACEBACK_ENV = "ENTROVAMP_TRACEBACK"


class ConfigKeyError(KeyError):
    """A required key absent or null, in a config or a file it names: a one-line refusal."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


def require_keys(entry, keys: tuple[str, ...], what: str) -> dict:
    """``entry``, a mapping holding every key of ``keys`` (null counts as missing), else refused."""
    names = repr(keys[-1])
    if len(keys) > 1:
        names = ", ".join(repr(k) for k in keys[:-1]) + " and " + names
    if not isinstance(entry, dict):
        raise ValueError(f"{what} must be a mapping with {names}, got {entry!r}")
    missing = [k for k in keys if entry.get(k) is None]
    if missing:
        raise ConfigKeyError(f"{what} needs {names} (missing: {missing})")
    return entry


def traceback_if_asked() -> None:
    """Re-raise the exception the caller is handling when ``ENTROVAMP_TRACEBACK`` is set
    (not empty, not 0); otherwise return, and the caller raises its one-line refusal."""
    if os.environ.get(TRACEBACK_ENV, "") not in ("", "0"):
        raise   # noqa: PLE0704 -- re-raises the exception the caller is handling

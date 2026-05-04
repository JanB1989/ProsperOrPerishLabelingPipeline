"""Test helpers: project root, independent of test file location."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """First directory at or above this file that contains ``pyproject.toml`` (repo root)."""
    for d in Path(__file__).resolve().parents:
        if (d / "pyproject.toml").is_file():
            return d
    raise RuntimeError(f"Could not find project root (pyproject.toml) above {__file__!r}")


# Stable for the whole test run
REPO_ROOT: Path = repo_root()

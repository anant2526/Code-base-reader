"""Step 1 of indexing: find the source files.

Walk a directory and yield every .py file, skipping the usual noise (virtual
envs, caches, .git, our own Qdrant data folder, etc.).
"""
from __future__ import annotations

import os
from typing import Iterator

IGNORE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "env", "node_modules",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode",
    "build", "dist", "site-packages", ".qdrant_data", ".qdrant_storage",
}


def iter_python_files(root: str) -> Iterator[str]:
    """Yield the path of every .py file under `root` worth indexing."""
    if os.path.isfile(root):
        if root.endswith(".py"):
            yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        # prune ignored / hidden directories in-place so os.walk skips them
        dirnames[:] = [
            d for d in dirnames
            if d not in IGNORE_DIRS and not d.startswith(".")
        ]
        for name in filenames:
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)

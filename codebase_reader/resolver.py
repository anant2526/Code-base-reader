"""Turn call sites into edges — the hard part of Phase 2.

A call site is just a name. `save()` could be any of three functions in the
repo. Jedi (the static-analysis engine behind editor "go to definition")
follows imports and scope to find the *real* definition, so the edges we draw
point at the right symbol instead of every symbol that happens to share a name.

This is a best-effort static approximation: Python is dynamic, so calls made
through `getattr`, duck typing, or runtime dispatch may not resolve. We keep
the high-confidence edges and report the rest as counts rather than guessing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from .parser import Reference, Symbol


@dataclass
class Edge:
    src: str    # symbol id of the caller
    dst: str    # symbol id of the callee
    kind: str = "calls"


def symbol_id(file: str, qualified_name: str) -> str:
    """Stable node id, e.g. 'auth.py::Session.describe'."""
    return f"{file}::{qualified_name}"


def resolve_references(
    symbols: list[Symbol],
    references: list[Reference],
    sources: dict[str, str],
    repo_root: str,
    verbose: bool = True,
) -> tuple[list[Edge], dict]:
    """Resolve every call site to an in-repo definition and return `calls` edges."""
    import jedi  # lazy import: only Phase 2 needs it

    repo_root = os.path.abspath(repo_root)
    project = jedi.Project(path=repo_root)

    # A resolved definition gives us (file, line); our symbols are keyed the same way.
    by_position = {(s.file, s.start_line): s for s in symbols}
    known_ids = {symbol_id(s.file, s.qualified_name) for s in symbols}

    scripts: dict[str, object] = {}
    edges: list[Edge] = []
    stats = {"call_sites": len(references), "resolved": 0, "external": 0, "unresolved": 0}

    for ref in references:
        script = scripts.get(ref.file)
        if script is None:
            try:
                script = jedi.Script(
                    code=sources[ref.file],
                    path=os.path.join(repo_root, ref.file),
                    project=project,
                )
            except Exception:
                stats["unresolved"] += 1
                continue
            scripts[ref.file] = script

        try:
            definitions = script.goto(ref.line, ref.col, follow_imports=True)
        except Exception:
            stats["unresolved"] += 1
            continue

        if not definitions:
            stats["unresolved"] += 1
            continue

        target = _first_in_repo(definitions, repo_root, by_position)
        if target is None:
            # resolved, but to the stdlib or a third-party package — not our code
            stats["external"] += 1
            continue

        src_id = symbol_id(ref.file, ref.from_symbol)
        dst_id = symbol_id(target.file, target.qualified_name)
        if src_id in known_ids and dst_id in known_ids:
            edges.append(Edge(src_id, dst_id, "calls"))
            stats["resolved"] += 1
        else:
            stats["unresolved"] += 1

    if verbose:
        print(f"resolved {stats['resolved']}/{stats['call_sites']} call sites "
              f"({stats['external']} external, {stats['unresolved']} unresolved)")
    return edges, stats


# --- internals -------------------------------------------------------------

def _first_in_repo(definitions, repo_root: str, by_position: dict) -> Symbol | None:
    """Return the first definition that lives inside the repo and maps to a Symbol."""
    for d in definitions:
        if not d.module_path:
            continue
        path = os.path.abspath(str(d.module_path))
        if not _inside(path, repo_root):
            continue
        rel = os.path.relpath(path, repo_root)
        symbol = by_position.get((rel, d.line))
        if symbol is not None:
            return symbol
    return None


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root + os.sep)

"""Command-line interface.

    python reader.py symbols <path>          # Phase 0: list functions/classes
    python reader.py index [--repo DIR]      # Phase 1: build the search index
    python reader.py ask "how does X work?"  # Phase 1: retrieve + answer

Add --offline to force the free hash embedder even if a Voyage key is set.
"""
from __future__ import annotations

import argparse
import os

from .answer import answer
from .config import Settings
from .indexer import index_repo
from .parser import extract_symbols
from .retriever import search
from .walker import iter_python_files


def cmd_symbols(args, settings: Settings) -> None:
    root = args.path
    base = root if os.path.isdir(root) else (os.path.dirname(root) or ".")
    total = 0
    for path in iter_python_files(root):
        rel = os.path.relpath(path, base)
        with open(path, "rb") as f:
            symbols = extract_symbols(rel, f.read())
        if not symbols:
            continue
        print(f"\n{rel}")
        for s in symbols:
            label = s.name if s.kind == "class" else s.signature
            where = f"({s.start_line}-{s.end_line})"
            indent = "    " if s.kind == "method" else "  "
            print(f"{indent}[{s.kind}] {label}  {where}")
            total += 1
    print(f"\n{total} symbols")


def cmd_index(args, settings: Settings) -> None:
    stats = index_repo(args.repo, settings, offline=args.offline)
    print("done:", stats)


def cmd_ask(args, settings: Settings) -> None:
    try:
        hits = search(args.question, settings, k=args.k, offline=args.offline)
    except Exception as e:  # noqa: BLE001
        mode = "offline" if args.offline else "online"
        print(f"Search failed: {e}\n"
              f"Have you run `index` yet, in the same mode ({mode})? "
              f"Switching embedder/mode requires re-indexing.")
        return

    if not hits:
        print("No matches. Did you run `index` first?")
        return

    print(f"\nTop {len(hits)} matches (naive similarity search):")
    for h in hits:
        print(f"  {h.score:6.3f}  {h.qualified_name:32s} {h.location}")
    print("\n" + "=" * 72)
    print(answer(args.question, hits, settings))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="reader",
                                 description="Codebase Reader — code-aware RAG (Phase 0-1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("symbols", help="list functions/classes in a file or repo")
    p.add_argument("path")
    p.set_defaults(fn=cmd_symbols)

    p = sub.add_parser("index", help="build the search index")
    p.add_argument("--repo", default="sample_repo", help="folder to index (default: sample_repo)")
    p.add_argument("--offline", action="store_true", help="force the free hash embedder")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("ask", help="ask a question about the indexed repo")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=8, help="how many chunks to retrieve")
    p.add_argument("--offline", action="store_true", help="force the free hash embedder")
    p.set_defaults(fn=cmd_ask)

    args = ap.parse_args(argv)
    args.fn(args, Settings())


if __name__ == "__main__":
    main()

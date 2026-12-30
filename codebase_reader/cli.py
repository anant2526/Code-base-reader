"""Command-line interface.

    python reader.py symbols <path>              # Phase 0: list functions/classes
    python reader.py index [--repo DIR]          # Phase 1+2: build both indexes
    python reader.py ask "how does X work?"      # Phase 1: retrieve + answer
    python reader.py graph <action> [name]       # Phase 2: query the code graph

Graph actions: stats | calls <name> | callers <name> | top | dead
Add --offline to force the free hash embedder even if a Voyage key is set.
"""
from __future__ import annotations

import argparse
import os

from . import graph as G
from .answer import answer, build_context, build_context_items
from .config import Settings
from .expander import expand_context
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
            indent = "    " if s.kind == "method" else "  "
            print(f"{indent}[{s.kind}] {label}  ({s.start_line}-{s.end_line})")
            total += 1
    print(f"\n{total} symbols")


def cmd_index(args, settings: Settings) -> None:
    stats = index_repo(args.repo, settings, offline=args.offline,
                       with_graph=not args.no_graph)
    print("done:", stats)


def cmd_ask(args, settings: Settings) -> None:
    try:
        if args.no_graph:
            # Phase 1 baseline: pure similarity search
            hits = search(args.question, settings, k=args.k, offline=args.offline)
            if not hits:
                print("No matches. Did you run `index` first?")
                return
            print(f"\nNAIVE retrieval — top {len(hits)} by similarity:")
            for h in hits:
                print(f"  {h.score:6.3f}  {h.qualified_name:32s} {h.location}")
            context = build_context(hits)
        else:
            # Phase 3: graph-aware retrieval
            items, meta = expand_context(args.question, settings,
                                         k=args.k, offline=args.offline)
            if not items:
                print("No matches. Did you run `index` first?")
                return
            if not meta.get("graph"):
                print("(no code graph found — falling back to similarity only; "
                      "run `index` to build it)")
            else:
                print(f"\nGRAPH-AWARE retrieval — anchor: {', '.join(meta['anchors'])}")
            for it in items:
                print(f"  [{it.role:10s}] {it.qualified_name:30s} {it.location}")
            context = build_context_items(items)
    except Exception as e:  # noqa: BLE001
        mode = "offline" if args.offline else "online"
        print(f"Retrieval failed: {e}\n"
              f"Have you run `index` yet, in the same mode ({mode})?")
        return

    print("\n" + "=" * 72)
    print(answer(args.question, context, settings))


def cmd_graph(args, settings: Settings) -> None:
    try:
        g = G.load_graph(settings.graph_path)
    except FileNotFoundError:
        print(f"No graph at {settings.graph_path}. Run `index` first.")
        return

    action = args.action

    if action == "stats":
        s = G.stats(g)
        print(f"\nnodes {s['nodes']}   edges {s['edges']}")
        print(f"  symbols: {s['by_kind']}")
        print(f"  edges:   {s['by_edge']}")
        return

    if action == "top":
        ranked = sorted(G.rank(g).items(), key=lambda t: -t[1])[:args.k]
        print("\nMost-referenced symbols (PageRank):")
        for node, score in ranked:
            print(f"  {score:.4f}  {G.label(g, node)}")
        return

    if action == "dead":
        found = G.dead_code(g)
        print(f"\n{len(found)} symbol(s) nothing in the repo calls "
              f"(entry points and dynamic calls show up here too):")
        for node in found:
            print(f"  {G.label(g, node)}")
        return

    # calls / callers need a target
    if not args.name:
        print(f"`graph {action}` needs a symbol name, e.g. "
              f"`graph {action} authenticate_user`")
        return

    matches = G.find(g, args.name)
    if not matches:
        print(f"No symbol matching {args.name!r}.")
        return
    if len(matches) > 1:
        print(f"{len(matches)} matches — using the first. Others: "
              + ", ".join(matches[1:5]))
    node = matches[0]

    if action == "calls":
        rows = G.callees(g, node)
        print(f"\n{G.label(g, node)}")
        print(f"  calls {len(rows)} symbol(s):")
        for target, weight in rows:
            times = f"  x{weight}" if weight > 1 else ""
            print(f"    -> {G.label(g, target)}{times}")
    else:  # callers
        rows = G.callers(g, node)
        print(f"\n{G.label(g, node)}")
        print(f"  called by {len(rows)} symbol(s):")
        for source, weight in rows:
            times = f"  x{weight}" if weight > 1 else ""
            print(f"    <- {G.label(g, source)}{times}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="reader",
                                 description="Codebase Reader — code-aware RAG")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("symbols", help="list functions/classes in a file or repo")
    p.add_argument("path")
    p.set_defaults(fn=cmd_symbols)

    p = sub.add_parser("index", help="build the vector index and the code graph")
    p.add_argument("--repo", default="sample_repo", help="folder to index")
    p.add_argument("--offline", action="store_true", help="force the free hash embedder")
    p.add_argument("--no-graph", action="store_true", help="skip the Phase 2 code graph")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("ask", help="ask a question (graph-aware retrieval by default)")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=6, help="how many vector hits to seed from")
    p.add_argument("--offline", action="store_true", help="force the free hash embedder")
    p.add_argument("--no-graph", action="store_true",
                   help="use the naive Phase 1 baseline (no graph expansion)")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("graph", help="query the code graph")
    p.add_argument("action", choices=["stats", "calls", "callers", "top", "dead"])
    p.add_argument("name", nargs="?", help="symbol name, for calls/callers")
    p.add_argument("--k", type=int, default=10, help="how many rows for `top`")
    p.set_defaults(fn=cmd_graph)

    args = ap.parse_args(argv)
    args.fn(args, Settings())


if __name__ == "__main__":
    main()

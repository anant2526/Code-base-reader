"""Ties indexing together — one parse, two indexes.

    walk -> parse ─┬─> chunk -> embed -> Qdrant      (the vector index)
                   └─> resolve -> graph -> JSON      (the code graph, Phase 2)

Both indexes are built from the same pass over the repo, which is the whole
point of the architecture: parsing is the expensive part, so we do it once.
"""
from __future__ import annotations

import os

from .chunker import chunk_symbols
from .embedder import get_embedder
from .graph import build_graph, save_graph, stats as graph_stats
from .parser import parse_file
from .resolver import resolve_references
from .store import VectorStore
from .walker import iter_python_files


def index_repo(root: str, settings, offline: bool = False, verbose: bool = True,
               with_graph: bool = True) -> dict:
    embedder = get_embedder(settings, offline=offline)
    store = VectorStore(settings)

    all_symbols = []
    all_references = []
    sources: dict[str, str] = {}
    all_chunks = []
    n_files = 0

    # --- one parse, feeding everything below -------------------------------
    for path in iter_python_files(root):
        rel = os.path.relpath(path, root) if os.path.isdir(root) else os.path.basename(path)
        with open(path, "rb") as f:
            raw = f.read()
        symbols, references = parse_file(rel, raw)
        sources[rel] = raw.decode("utf-8", "replace")
        all_symbols.extend(symbols)
        all_references.extend(references)
        all_chunks.extend(chunk_symbols(symbols))
        n_files += 1

    if not all_chunks:
        print(f"No Python symbols found under {root!r}.")
        return {"files": n_files, "symbols": 0, "chunks": 0, "embedder": embedder.name}

    if verbose:
        print(f"parsed {n_files} files -> {len(all_symbols)} symbols, "
              f"{len(all_references)} call sites -> {len(all_chunks)} chunks")

    # --- index 1: vectors --------------------------------------------------
    if verbose:
        print(f"embedding with {embedder.name} (dim {embedder.dim}) ...")
    vectors = embedder.embed([c.embed_text for c in all_chunks], input_type="document")
    store.recreate(embedder.dim)
    store.upsert(all_chunks, vectors)
    if verbose:
        print(f"indexed {store.count()} chunks into Qdrant [{store.mode}], "
              f"collection {store.collection!r}")

    result = {"files": n_files, "symbols": len(all_symbols),
              "chunks": len(all_chunks), "embedder": embedder.name}

    # --- index 2: the code graph -------------------------------------------
    if with_graph:
        if verbose:
            print("resolving call sites with Jedi ...")
        try:
            edges, rstats = resolve_references(
                all_symbols, all_references, sources, root, verbose=verbose)
            G = build_graph(all_symbols, edges)
            save_graph(G, settings.graph_path)
            g = graph_stats(G)
            if verbose:
                print(f"built graph: {g['nodes']} nodes, {g['edges']} edges "
                      f"{g['by_edge']} -> {settings.graph_path}")
            result["graph"] = {**g, "resolution": rstats}
        except ImportError:
            print("jedi not installed — skipping the code graph "
                  "(pip install jedi networkx)")
        except Exception as e:  # noqa: BLE001 - the vector index is still usable
            print(f"graph build failed ({e}); the vector index is still available.")

    return result

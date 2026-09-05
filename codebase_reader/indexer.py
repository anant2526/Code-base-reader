"""Ties indexing together: walk -> parse -> chunk -> embed -> store."""
from __future__ import annotations

import os

from .chunker import chunk_symbols
from .embedder import get_embedder
from .parser import extract_symbols
from .store import VectorStore
from .walker import iter_python_files


def index_repo(root: str, settings, offline: bool = False, verbose: bool = True) -> dict:
    embedder = get_embedder(settings, offline=offline)
    store = VectorStore(settings)

    all_chunks = []
    n_files = 0
    n_symbols = 0
    for path in iter_python_files(root):
        rel = os.path.relpath(path, root) if os.path.isdir(root) else os.path.basename(path)
        with open(path, "rb") as f:
            source = f.read()
        symbols = extract_symbols(rel, source)
        all_chunks.extend(chunk_symbols(symbols))
        n_files += 1
        n_symbols += len(symbols)

    if not all_chunks:
        print(f"No Python symbols found under {root!r}.")
        return {"files": n_files, "symbols": 0, "chunks": 0, "embedder": embedder.name}

    if verbose:
        print(f"parsed {n_files} files -> {n_symbols} symbols -> {len(all_chunks)} chunks")
        print(f"embedding with {embedder.name} (dim {embedder.dim}) ...")

    vectors = embedder.embed([c.embed_text for c in all_chunks], input_type="document")
    store.recreate(embedder.dim)
    store.upsert(all_chunks, vectors)

    if verbose:
        print(f"indexed {store.count()} chunks into Qdrant [{store.mode}], "
              f"collection {store.collection!r}")

    return {"files": n_files, "symbols": n_symbols,
            "chunks": len(all_chunks), "embedder": embedder.name}

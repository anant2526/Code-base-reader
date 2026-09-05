"""Query time: embed the question and pull the nearest chunks from Qdrant.

This is the Phase 1 *naive* retriever on purpose: pure similarity search, no
graph. It's the baseline you'll compare against once Phase 2 adds the
dependency graph — and it's exactly where you'll watch it miss the helpers a
function depends on.
"""
from __future__ import annotations

from .embedder import get_embedder
from .store import Hit, VectorStore


def search(query: str, settings, k: int = 8, offline: bool = False) -> list[Hit]:
    embedder = get_embedder(settings, offline=offline)
    store = VectorStore(settings)
    query_vec = embedder.embed([query], input_type="query")[0]
    return store.search(query_vec, limit=k)

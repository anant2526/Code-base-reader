"""Phase 3: dependency-aware retrieval — the payoff.

Naive retrieval (retriever.py) returns whatever is textually similar. This
walks the code graph outward from the matched function to gather the definitions
it actually depends on — the helpers that similarity search never fetches.

    vector search  ->  anchor  ->  walk `calls` edges  ->  + class + callers
                                    (depth 1 full, depth 2 signature-only)
                                    ->  trim to a token budget by PageRank

If no graph exists, it degrades gracefully to plain vector hits.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass

from . import graph as GR
from .embedder import get_embedder
from .resolver import symbol_id
from .store import VectorStore


@dataclass
class ContextItem:
    node: str
    qualified_name: str
    file: str
    start_line: int
    source: str          # full source, or signature+docstring when detail == "signature"
    role: str            # anchor | match | dependency | deep-dep | class | caller
    detail: str          # "full" | "signature"

    @property
    def location(self) -> str:
        return f"{self.file}:{self.start_line}"


def expand_context(query, settings, k: int = 6, offline: bool = False,
                   max_depth: int = 2, budget_chars: int = 12000):
    """Return an ordered list of ContextItems and a small meta dict."""
    embedder = get_embedder(settings, offline=offline)
    store = VectorStore(settings)
    qvec = embedder.embed([query], input_type="query")[0]
    hits = store.search(qvec, limit=k)

    try:
        G = GR.load_graph(settings.graph_path)
    except FileNotFoundError:
        # no graph yet — behave like the naive retriever
        items = [_from_hit(h) for h in hits]
        return items, {"graph": False, "anchors": [], "reason": "no graph; run index"}

    picked: "OrderedDict[str, ContextItem]" = OrderedDict()

    def add(node: str, role: str, detail: str) -> None:
        if node not in G:
            return
        if node in picked:
            # a symbol reached two ways — keep the fuller version
            if detail == "full" and picked[node].detail != "full":
                picked[node] = _item(G, node, picked[node].role, "full")
            return
        picked[node] = _item(G, node, role, detail)

    # 1) anchors = the vector hits, mapped into the graph
    anchors: list[str] = []
    for h in hits:
        nid = symbol_id(h.file, h.qualified_name)
        if nid in G:
            add(nid, "anchor" if not anchors else "match", "full")
            anchors.append(nid)
        else:
            picked.setdefault(nid, _from_hit(h))

    # 2) expand from the top anchor(s) along the graph
    for anchor in anchors[:2]:
        for node, depth in _bfs_calls(G, anchor, max_depth):
            add(node, "dependency" if depth == 1 else "deep-dep",
                "full" if depth == 1 else "signature")
        cls = _class_of(G, anchor)
        if cls:
            add(cls, "class", "signature")
        for caller, _w in GR.callers(G, anchor)[:2]:
            add(caller, "caller", "signature")

    items = _fit_budget(G, list(picked.values()), budget_chars)
    meta = {"graph": True,
            "anchors": [G.nodes[a]["qualified_name"] for a in anchors[:2]],
            "items": len(items)}
    return items, meta


# --- internals -------------------------------------------------------------

def _item(G, node: str, role: str, detail: str) -> ContextItem:
    d = G.nodes[node]
    if detail == "signature":
        src = d.get("signature", "")
        if d.get("docstring"):
            src += f'\n    """{d["docstring"]}"""'
    else:
        src = d.get("source") or d.get("signature", "")
    return ContextItem(node, d.get("qualified_name", node), d.get("file", "?"),
                       d.get("start_line", 0), src, role, detail)


def _from_hit(h) -> ContextItem:
    return ContextItem(symbol_id(h.file, h.qualified_name), h.qualified_name,
                       h.file, h.start_line, h.source, "match", "full")


def _bfs_calls(G, start: str, max_depth: int) -> list[tuple[str, int]]:
    seen = {start}
    out: list[tuple[str, int]] = []
    q = deque([(start, 0)])
    while q:
        node, depth = q.popleft()
        if depth >= max_depth:
            continue
        for _u, v, data in G.out_edges(node, data=True):
            if data.get("kind") != "calls" or v in seen:
                continue
            seen.add(v)
            out.append((v, depth + 1))
            q.append((v, depth + 1))
    return out


def _class_of(G, node: str) -> str | None:
    for u, _v, data in G.in_edges(node, data=True):
        if data.get("kind") == "defines":
            return u
    return None


def _fit_budget(G, items: list[ContextItem], budget: int) -> list[ContextItem]:
    if sum(len(i.source) for i in items) <= budget:
        return items
    ranks = GR.rank(G)
    order = {id(i): n for n, i in enumerate(items)}
    keep = [i for i in items if i.role in ("anchor", "match")]
    rest = sorted((i for i in items if i.role not in ("anchor", "match")),
                  key=lambda i: -ranks.get(i.node, 0))
    used = sum(len(i.source) for i in keep)
    for i in rest:
        if used + len(i.source) > budget:
            continue
        keep.append(i)
        used += len(i.source)
    return sorted(keep, key=lambda i: order.get(id(i), 0))

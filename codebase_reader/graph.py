"""The code graph — Phase 2's deliverable.

Nodes are symbols (functions, methods, classes). Edges are relationships:

  * `calls`   — resolved by Jedi in resolver.py  (authenticate_user -> verify_password)
  * `defines` — a class to each of its methods

This is the structural index that sits beside the vector index. It answers
questions similarity search fundamentally cannot: who calls this, what does it
depend on, what's unreachable, what's central to the codebase.

Serialised as plain JSON (not networkx's own format) so the file stays readable
and stable across library versions.
"""
from __future__ import annotations

import json
import os

import networkx as nx

from .parser import Symbol
from .resolver import Edge, symbol_id


def build_graph(symbols: list[Symbol], edges: list[Edge]) -> nx.DiGraph:
    """Assemble symbols + resolved call edges into a directed graph."""
    G = nx.DiGraph()

    for s in symbols:
        G.add_node(
            symbol_id(s.file, s.qualified_name),
            name=s.name, qualified_name=s.qualified_name, kind=s.kind,
            file=s.file, start_line=s.start_line, end_line=s.end_line,
            signature=s.signature, docstring=s.docstring,
            # full source for callables (Phase 3 retrieval needs it); classes use
            # their signature so we don't store method bodies twice.
            source=s.source if s.kind != "class" else "",
        )

    # `defines` edges: a class to each method declared on it
    classes = {(s.file, s.name): s for s in symbols if s.kind == "class"}
    for s in symbols:
        if s.kind == "method" and s.parent:
            owner = classes.get((s.file, s.parent))
            if owner is not None:
                G.add_edge(symbol_id(owner.file, owner.qualified_name),
                           symbol_id(s.file, s.qualified_name),
                           kind="defines", weight=1)

    # `calls` edges: repeated calls to the same target raise the weight
    for e in edges:
        if e.src not in G or e.dst not in G:
            continue
        if G.has_edge(e.src, e.dst):
            G[e.src][e.dst]["weight"] = G[e.src][e.dst].get("weight", 1) + 1
        else:
            G.add_edge(e.src, e.dst, kind=e.kind, weight=1)

    return G


# --- persistence -----------------------------------------------------------

def save_graph(G: nx.DiGraph, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {
        "nodes": [{"id": n, **G.nodes[n]} for n in G.nodes],
        "edges": [{"src": u, "dst": v, **G.edges[u, v]} for u, v in G.edges],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def load_graph(path: str) -> nx.DiGraph:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    G = nx.DiGraph()
    for node in data["nodes"]:
        node = dict(node)
        G.add_node(node.pop("id"), **node)
    for edge in data["edges"]:
        edge = dict(edge)
        G.add_edge(edge.pop("src"), edge.pop("dst"), **edge)
    return G


# --- queries ---------------------------------------------------------------

def find(G: nx.DiGraph, query: str) -> list[str]:
    """Resolve a user-typed name to node ids: exact id, qualified name, then substring."""
    if query in G:
        return [query]
    exact = [n for n, d in G.nodes(data=True)
             if d.get("qualified_name") == query or d.get("name") == query]
    if exact:
        return sorted(exact)
    return sorted(n for n in G.nodes if query.lower() in n.lower())


def callees(G: nx.DiGraph, node: str) -> list[tuple[str, int]]:
    """What this symbol calls, with how many times."""
    return sorted(
        ((v, d.get("weight", 1)) for _, v, d in G.out_edges(node, data=True)
         if d.get("kind") == "calls"),
        key=lambda t: -t[1],
    )


def callers(G: nx.DiGraph, node: str) -> list[tuple[str, int]]:
    """What calls this symbol — the query similarity search can never answer."""
    return sorted(
        ((u, d.get("weight", 1)) for u, _, d in G.in_edges(node, data=True)
         if d.get("kind") == "calls"),
        key=lambda t: -t[1],
    )


def rank(G: nx.DiGraph) -> dict[str, float]:
    """PageRank over the call graph: heavily-referenced symbols score higher.

    Used later (Phase 3) to decide what to keep when the context budget is tight.
    """
    if G.number_of_nodes() == 0:
        return {}
    # Rank on real call paths only — `defines` edges would otherwise inflate
    # every method just for belonging to a class.
    calls_only = nx.DiGraph()
    calls_only.add_nodes_from(G.nodes)
    for u, v, d in G.edges(data=True):
        if d.get("kind") == "calls":
            calls_only.add_edge(u, v, weight=d.get("weight", 1))
    return nx.pagerank(calls_only, weight="weight")


def dead_code(G: nx.DiGraph) -> list[str]:
    """Functions/methods nothing in the repo calls — candidates, not proof.

    Entry points, dunder methods, and anything invoked dynamically or from
    outside the repo will show up here too.
    """
    out = []
    for n, d in G.nodes(data=True):
        if d.get("kind") not in ("function", "method"):
            continue
        if d.get("name", "").startswith("__"):
            continue
        if not callers(G, n):
            out.append(n)
    return sorted(out)


def stats(G: nx.DiGraph) -> dict:
    kinds: dict[str, int] = {}
    for _, d in G.nodes(data=True):
        kinds[d.get("kind", "?")] = kinds.get(d.get("kind", "?"), 0) + 1
    edge_kinds: dict[str, int] = {}
    for _, _, d in G.edges(data=True):
        k = d.get("kind", "?")
        edge_kinds[k] = edge_kinds.get(k, 0) + 1
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "by_kind": kinds, "by_edge": edge_kinds}


def label(G: nx.DiGraph, node: str) -> str:
    """Human-readable 'qualified_name  file:line' for printing."""
    d = G.nodes[node]
    return f"{d.get('qualified_name', node):32s} {d.get('file','?')}:{d.get('start_line','?')}"

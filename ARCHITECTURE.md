# Architecture — Codebase Reader

A code-aware Retrieval-Augmented Generation (RAG) system that answers questions about a large Python repository by retrieving a function **together with the definitions it depends on** — using a structural graph of the code, not text similarity alone.

This document describes the system as designed and as currently built. Anything marked **`[planned]`** is designed and specified here but not yet implemented; everything else ships in the current codebase.

---

## Table of contents

1. [Design goals](#1-design-goals)
2. [The core problem](#2-the-core-problem)
3. [High-level architecture](#3-high-level-architecture)
4. [Components](#4-components)
5. [Data model](#5-data-model)
6. [The indexing pipeline](#6-the-indexing-pipeline)
7. [The query pipeline](#7-the-query-pipeline)
8. [The dependency-graph layer](#8-the-dependency-graph-layer)
9. [Technology choices & rationale](#9-technology-choices--rationale)
10. [Configuration & deployment](#10-configuration--deployment)
11. [Extensibility](#11-extensibility)
12. [Status & roadmap](#12-status--roadmap)

---

## 1. Design goals

| Goal | How the architecture serves it |
| --- | --- |
| **Understand code, not just match text** | A structural graph of `calls`/`imports`/`defines` sits beside the vector index, so retrieval can follow dependencies. |
| **Production-shaped from day one** | Qdrant as a real vector service; every external dependency sits behind a thin interface that can be swapped with one line. |
| **Runnable with zero setup** | An offline embedder and a prompt-preview mode let the whole pipeline run with no API keys and no server. |
| **Incremental & observable** | The pipeline is a series of small, single-responsibility stages that can be inspected and re-run independently. |
| **Language-extensible** | Parsing is grammar-driven (tree-sitter), so adding a language is adding a grammar, not rewriting the pipeline. |

**Non-goals (current scope):** multi-language resolution, an IDE plugin, and full runtime/dynamic analysis. These are discussed under [Status & roadmap](#12-status--roadmap).

---

## 2. The core problem

Generic RAG chunks a document, embeds the chunks, and at query time retrieves the chunks most **textually similar** to the question. That is the right model for prose, where meaning lives in the words.

Code is different: meaning lives in the **connections**. To explain a function you need the helpers it calls, the class it belongs to, and the callers that use it — and those dependencies rarely *look* like the question, so similarity search never retrieves them.

> **Concrete case.** `authenticate_user` (`auth.py:180`) calls `verify_password` (`auth.py:2`). A question about authentication retrieves `authenticate_user`, but nothing pulls in `verify_password` — a password-check helper doesn't read like the question. The model is left to guess what the call does.

The architecture's answer: **retrieve an entry point by similarity, then expand along a dependency graph** to gather what the entry point actually needs.

---

## 3. High-level architecture

One parse of the repository feeds **two indexes** that answer different questions:

- a **vector index** (Qdrant) — *"which code is this question about?"*
- a **code graph** `[planned]` — *"what does that code depend on?"*

```mermaid
flowchart LR
  subgraph Index time
    R[Python repo] --> P[tree-sitter parse]
    P --> S[Symbols and references]
    S -->|semantics| V[(Vector index<br/>Qdrant)]
    S -->|structure| G[(Code graph<br/>networkx)]
  end
  subgraph Query time
    Q[Question] --> AN[Anchor symbol]
    AN --> V
    AN -.walk edges.-> G
    V --> CTX[Assembled context]
    G -.-> CTX
    CTX --> LLM[LLM answer + citations]
  end
```

Query time reads what index time built: the vector index finds the **anchor** (the symbol the question is about), and the graph expands from it to pull in dependencies before the model is asked to explain anything.

---

## 4. Components

The system is a Python package of small, single-responsibility modules. Each stage takes plain data and returns plain data, which keeps them independently testable and swappable.

| Module | Responsibility | Key types / functions |
| --- | --- | --- |
| `config.py` | One source of truth for settings, read once from the environment. Nothing else touches `os.environ`. | `Settings` |
| `walker.py` | Discover the `.py` files worth indexing, skipping caches, virtualenvs, and VCS dirs. | `iter_python_files()` |
| `parser.py` | Parse each file with tree-sitter and extract functions, methods, and classes with exact line ranges, signatures, and docstrings. | `Symbol`, `extract_symbols()` |
| `chunker.py` | Turn symbols into retrievable chunks on AST boundaries (never mid-function) and build the header used for embedding. | `Chunk`, `chunk_symbols()` |
| `embedder.py` | Turn text into vectors, behind one interface: voyage-code-3 for quality, a deterministic hash embedder for offline/no-key use. | `Embedder`, `VoyageEmbedder`, `HashEmbedder`, `get_embedder()` |
| `store.py` | A thin wrapper over Qdrant (local folder or remote server): create the collection, upsert points, search. | `Hit`, `VectorStore` |
| `resolver.py` | Resolve each call site to its real definition with Jedi, keeping only in-repo targets. Produces the graph's `calls` edges. | `Edge`, `resolve_references()` |
| `graph.py` | Hold the symbol graph in networkx, persist it as JSON, and answer traversal queries. | `build_graph()`, `callers()`, `callees()`, `rank()`, `dead_code()` |
| `indexer.py` | Orchestrate indexing: walk → parse → chunk → embed → store. | `index_repo()` |
| `retriever.py` | Naive similarity retrieval — the `--no-graph` baseline. | `search()` |
| `expander.py` | Graph-aware retrieval: map a vector hit to an anchor, walk `calls` edges (depth 1 full, depth 2 signature), add class + callers, trim by PageRank. | `expand_context()`, `ContextItem` |
| `answer.py` | Assemble retrieved code into a grounded prompt and call the LLM — or preview the prompt when no key is set. | `build_prompt()`, `answer()` |
| `cli.py` / `reader.py` | Command-line entry points: `symbols`, `index`, `ask`. | `main()` |
| `sample_repo/` | A tiny demo repo with real cross-file dependencies to run against. | `auth.py`, `db.py`, `crypto.py` |

**Dependency direction** is strictly one-way — `cli → indexer/retriever/answer → parser/chunker/embedder/store → config`. No module reaches back up, so any stage can be reasoned about in isolation.

---

## 5. Data model

Three small dataclasses carry information between stages. Keeping them explicit (rather than passing dicts around) is what makes the pipeline readable.

**`Symbol`** — one definition, straight from the parser:

| Field | Meaning |
| --- | --- |
| `name`, `kind` | e.g. `authenticate_user`, one of `function` / `method` / `class` |
| `file`, `start_line`, `end_line` | repo-relative path and 1-indexed, inclusive line range |
| `source` | full source text of the symbol |
| `signature`, `docstring` | e.g. `authenticate_user(email: str, password: str)`; first docstring line |
| `parent` | enclosing class name, for methods (`qualified_name` derives from it) |

**`Chunk`** — a retrievable unit (usually one symbol):

| Field | Meaning |
| --- | --- |
| `id` | stable id from `file + qualified_name + start_line + part` |
| `qualified_name`, `kind`, `file`, `start_line`, `end_line`, `signature`, `docstring` | carried from the symbol for display and filtering |
| `source` | the text shown to the model / user |
| `embed_text` (property) | **header + body** — path, qualified name, signature, docstring, then source — this is what actually gets embedded |

**`Hit`** — a search result: a `score` plus the chunk's payload (`file`, `qualified_name`, `source`, line range, …) and a `location` (`file:line`) helper.

---

## 6. The indexing pipeline

Runs once per repo (and, `[planned]`, incrementally on file changes).

```mermaid
flowchart TD
  A[Python repo] --> B[walker.py<br/>find .py files]
  B --> C[parser.py<br/>tree-sitter to Symbols]
  C --> D[chunker.py<br/>AST-aware Chunks]
  D --> E[embedder.py<br/>voyage-code-3 or hash]
  E --> F[store.py<br/>Qdrant upsert]
```

Stage by stage:

1. **Walk** — collect every `.py` file, pruning ignored directories.
2. **Parse** — tree-sitter builds a syntax tree; `extract_symbols` walks it for `function_definition` / `class_definition` nodes, recursing into class bodies (methods) and decorated definitions, capturing exact line ranges, signatures, and docstrings.
3. **Chunk** — one function/method per chunk (never split mid-body; oversized functions split on line boundaries, class bodies become a light skeleton so method bodies aren't duplicated). A **header** — path, qualified name, signature, docstring — is prepended to the text that gets embedded, so a bare body embeds as *what it is*.
4. **Embed** — the active embedder turns each chunk's `embed_text` into a vector. voyage-code-3 when a key is present; otherwise a deterministic hash embedder (stable across runs) so the pipeline always runs.
5. **Store** — the collection is (re)created sized to the embedder's dimension, then points (vector + payload) are upserted into Qdrant in batches. Point ids are UUIDv5 of the stable chunk id, so re-indexing is idempotent.

---

## 7. The query pipeline

Runs per question. The current implementation is the **naive similarity baseline** — deliberately kept so the improvement from the graph layer is measurable.

```mermaid
sequenceDiagram
  actor U as User
  participant R as retriever.py
  participant E as embedder.py
  participant Q as Qdrant
  participant AN as answer.py
  participant L as LLM
  U->>R: ask "how does X work?"
  R->>E: embed(query, input_type=query)
  E-->>R: query vector
  R->>Q: query_points(vector, k)
  Q-->>R: top-k Hits (cosine)
  R->>AN: build grounded prompt from Hits
  AN->>L: prompt (or preview if no key)
  L-->>U: answer with file:line citations
```

The prompt instructs the model to answer **only** from the provided code, to say when something isn't shown, and to cite `file:line` for every claim — so answers are grounded and checkable. When no LLM key is set, `answer.py` returns the exact prompt instead of calling a model, keeping the tool fully usable and inspectable offline.

---

## 8. The dependency-graph layer

### 8.1 Building the graph — built

For each call site tree-sitter finds, **Jedi** (Python static analysis, the engine behind editor "go to definition") resolves the name to its real definition, following imports and scope — so `save()` maps to the *right* `save`. Resolved links become edges in a **networkx** directed graph:

- **`calls`** — caller symbol → callee symbol, weighted by call count. Definitions outside the repo (stdlib, third-party) are filtered out.
- **`defines`** — a class → each of its methods.

The graph persists as plain JSON (not networkx's own format, so it stays readable and version-stable) and is queryable today via `reader.py graph`: `callers`, `calls`, `top` (PageRank over call edges only), `dead`, and `stats`.

On the sample repo: 15 call sites → 5 in-repo `calls` edges + 2 `defines` edges across 9 nodes, with 10 stdlib calls correctly excluded.

> **Honest scope:** the graph is *built and queryable*, but **not yet wired into retrieval**. `ask` still uses naive similarity search. Section 8.2 is what changes that.

### 8.2 Dependency-aware retrieval — built (`expander.py`)

`ask` is now graph-aware by default (`--no-graph` runs the naive baseline). From the anchor, it walks the graph to assemble exactly what's needed to explain it, within a token budget:

```mermaid
flowchart TD
  ANC["authenticate_user<br/>auth.py:180 — ANCHOR"]
  CAL["login<br/>views.py:88"] -->|calls| ANC
  CLS["class Session<br/>auth.py:150"] -.method of.- ANC
  ANC -->|calls| VP["verify_password<br/>auth.py:2 — full source"]
  ANC -->|calls| GU["get_user<br/>db.py:44 — full source"]
  ANC -->|calls| MT["make_token<br/>crypto.py:12 — full source"]
  GU -->|calls| DC["db_connect<br/>db.py:8 — signature only"]
```

- **Callees** (depth-limited BFS over `calls`): depth 1 → full source; deeper → signature + docstring only.
- **Class context**: if the anchor is a method, include the class skeleton.
- **Callers**: one or two, as signatures, to show how it's used.
- **Budget trimming**: when context overflows, rank by **PageRank** over the graph and keep the most-referenced symbols first.

**Hybrid search `[planned]`.** Alongside dense vectors, store a sparse (BM25-style) vector per chunk in Qdrant and let it fuse the two server-side — so exact identifier lookups (`where is parse_config`) and semantic queries both work, from one store.

---

## 9. Technology choices & rationale

| Layer | Choice | Why this, and not the alternative |
| --- | --- | --- |
| Parsing | **tree-sitter** (`tree-sitter-python`) | Grammar-aware, tolerates syntax errors, gives byte/line ranges, and generalizes to other languages. Regex is fragile; the stdlib `ast` is Python-only and fails on broken files. |
| Resolution | **Jedi** | Real go-to-definition for Python (follows imports/scope) → correct edges. Blind name-matching draws false edges. |
| Graph | **networkx** | In-memory graph with built-in `pagerank`; zero infrastructure. A graph DB (Neo4j/Kùzu) is warranted only past in-memory scale. |
| Embeddings | **voyage-code-3** (API) / hash embedder (offline) | Code-specialized, 32K context, strong on code-retrieval benchmarks, 200M free tokens. General text embedders place code less accurately. |
| Vector store | **Qdrant** | Real service: on-disk storage, metadata filtering, horizontal scaling, native hybrid search. FAISS is only an index; Chroma is embedded-only. |
| Answer LLM | **Claude / GPT** (API), preview fallback | Large-context models read and explain code well and cite lines. A small local model fits less context and explains worse. |
| Orchestration | **Hand-written** | The graph walk is the project's actual idea; frameworks (LangChain/LlamaIndex) would hide it. Libraries are used only for solved parts. |

Versions currently pinned: `tree-sitter` 0.25–0.26, `tree-sitter-python` 0.25, `qdrant-client` ≥ 1.12 (cosine distance), `numpy`, `python-dotenv`; `voyageai` and `anthropic` for production.

---

## 10. Configuration & deployment

All configuration is environment-driven via `Settings` (loaded from `.env`). The system has three "levels," each unlocked by adding a key — and it works at every level:

| Level | Embeddings | Vector store | Answer |
| --- | --- | --- | --- |
| **Offline** (default, no keys) | hash embedder | Qdrant local folder | prompt preview |
| **Local dev** | voyage-code-3 | Qdrant local folder | Claude / GPT |
| **Production** | voyage-code-3 | Qdrant server (`docker compose up -d`, set `QDRANT_URL`) | Claude / GPT |

Because `store.py` chooses local vs server purely from `QDRANT_URL`, moving to production is a one-variable change with no code edits.

---

## 11. Extensibility

The architecture is built around two swap points and one grammar point:

- **`Embedder` interface** — `VoyageEmbedder`, `HashEmbedder`, and any future `OpenAIEmbedder` or local model implement the same `embed()` contract; `get_embedder()` selects one. *(Switching changes the vector dimension, so re-index after a swap.)*
- **`VectorStore` wrapper** — the rest of the app never imports Qdrant directly, so another backend is a single new class.
- **tree-sitter grammar** — adding a language is loading its grammar and mapping its node types; the chunker, embedder, and store are language-agnostic. (A non-Python language also needs its own resolver in place of Jedi.)

---

## 12. Status & roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| **0 — Skeleton** | Walk + parse; list every symbol with line ranges | ✅ Built |
| **1 — Naive RAG baseline** | Chunk → embed → Qdrant → retrieve → answer | ✅ Built |
| **2 — Code graph** | Jedi resolution + networkx `calls`/`defines` graph, `graph` query commands, PageRank | ✅ Built |
| **3 — Dependency-aware retrieval** | Anchor → graph expansion (depth + PageRank budget), wired into `ask` | ✅ Built |
| **4 — Ranking & hybrid** | Qdrant hybrid (sparse + dense) + PageRank trimming | ⏭ Designed |
| **5 — Polish** | Incremental re-indexing, caching, UI, evaluation | ⏭ Designed |

**Evaluation approach.** The headline metric is **context completeness**: of the definitions a symbol actually depends on, what fraction appear in the retrieved context? The naive baseline scores low (it misses dependencies — visibly, on the sample repo); the graph-aware version should be near-complete. Secondary metrics: retrieval recall@k and answer faithfulness (does every claim cite a supporting `file:line`).

---

*This document reflects the architecture of the current codebase plus the specified `[planned]` layers. It is the technical companion to the [README](./README.md).*

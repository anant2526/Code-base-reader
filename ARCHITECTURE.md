# Architecture

This document describes how Codebase Reader is built, why it is built that way, and where it is going. The README tells you how to *run* it; this tells you how it *works*.

## 1. The problem

Standard RAG chunks documents by character or token count and retrieves by embedding similarity. That works for prose, where a paragraph is a self-contained unit of meaning. It breaks down for code, for two reasons:

1. **A chunk boundary that ignores syntax produces garbage.** Cut a function in half and you get two chunks, neither of which compiles, means anything on its own, or embeds usefully.
2. **A function's meaning is relational, not lexical.** `authenticate_user` is only fully explained by also knowing what `verify_password`, `get_user`, and `make_token` do — and none of those names need to appear anywhere near the question a user asks. Pure similarity search has no way to know they're relevant.

Codebase Reader is built in phases specifically to make this failure visible before fixing it. Phase 0–1 (this repo, today) is a syntax-aware but still *relationally naive* baseline: correct chunk boundaries, wrong retrieval model. Phase 2+ (roadmap) adds a dependency graph so retrieval can follow `calls`/`imports` edges instead of guessing from text alone.

## 2. Design principles

These are the decisions that shape every module below.

- **Parse, don't split.** Chunk boundaries come from the language grammar (tree-sitter), never from a fixed character/token window. A chunk is always a whole function, method, or class skeleton.
- **One interface, swappable backends.** Embedding provider, LLM provider, and vector store are each hidden behind a small interface (`Embedder`, `answer()`'s provider branches, `VectorStore`). The rest of the codebase never imports `voyageai`, `anthropic`, `google.genai`, or `qdrant_client` directly outside that one file. Swapping or adding a provider is a localized, one-file change.
- **Runs with zero configuration.** No API keys, no external services, no cost — `HashEmbedder` and the local-folder Qdrant mode make the full pipeline (`symbols` → `index` → `ask`) work out of the box. Every "online" upgrade (Voyage embeddings, a real Qdrant server, a real LLM) is additive, controlled entirely by which `.env` keys are set.
- **Configuration lives in one place.** `config.py` is the only module that reads `os.environ`. Everything else takes a `Settings` object, so behavior is explicit, testable, and never depends on ambient global state.
- **Fail visibly, never silently wrong.** If a provider call fails, the error is shown *and* the tool falls back to a usable state (the prompt preview) rather than crashing or returning a misleading empty result. If embedder mode is mismatched between `index` and `ask` (different vector size), the failure is caught and explained, not silently corrupted.
- **The naive baseline is deliberate, not a shortcut.** Phase 1's retriever is pure cosine similarity on purpose — it is the measurable "before" that the Phase 2 dependency graph will be compared against.

## 3. Pipeline overview

Two entry points share the same first four stages, then diverge:

```
                          ┌─────────────┐
                          │  walker.py  │  find every .py file (skip .git, .venv, caches, ...)
                          └──────┬──────┘
                                 ▼
                          ┌─────────────┐
                          │  parser.py  │  tree-sitter → Symbols (functions, methods, classes)
                          └──────┬──────┘
                                 ▼
                          ┌─────────────┐
                          │ chunker.py  │  Symbols → Chunks (1 symbol = 1 chunk, header-prefixed)
                          └──────┬──────┘
                    ┌────────────┴────────────┐
                    ▼ (index)                  ▼ (ask)
            ┌───────────────┐          ┌───────────────┐
            │  embedder.py  │          │  embedder.py  │   same interface, different input_type
            │  (documents)  │          │   (query)      │
            └───────┬───────┘          └───────┬───────┘
                    ▼                          ▼
            ┌───────────────┐          ┌───────────────┐
            │   store.py    │◄─────────┤ retriever.py  │   nearest-neighbor search
            │  (Qdrant)     │  search  └───────┬───────┘
            └───────────────┘                  ▼
                                        ┌───────────────┐
                                        │  answer.py    │   assemble prompt, call LLM (or preview)
                                        └───────────────┘
```

`cli.py` is the only caller of both paths — it has no logic of its own beyond argument parsing and printing.

## 4. Component reference

### `walker.py` — file discovery
Walks a directory tree and yields every `.py` file, pruning `IGNORE_DIRS` (`.git`, `__pycache__`, `.venv`, `node_modules`, the index's own `.qdrant_data`, etc.) and any hidden directory in-place during `os.walk`, so ignored subtrees are never even descended into. Also accepts a single file path directly. This is the only module aware of "what counts as source" — adding a new ignored directory or a new language's file extension touches only this file.

### `parser.py` — structure extraction (Phase 0)
Turns raw source bytes into a flat list of `Symbol` objects using **tree-sitter** (`tree-sitter-python` grammar), not regex or `ast`. Why tree-sitter over the stdlib `ast` module:
- **Error-tolerant** — it produces a usable tree even for files with syntax errors, which real repos always contain somewhere.
- **Language-agnostic pattern** — a future JS/TS/Go/Rust parser is "swap the grammar," not a rewrite of this module's logic.

The parser is built once and memoized (`@lru_cache`), then walked recursively: `decorated_definition` nodes are unwrapped to find the real `def` underneath, `class_definition` bodies are recursed into so methods get `parent=<ClassName>` and `kind="method"`, everything else is `kind="function"`. Each `Symbol` carries its exact 1-indexed line range, full source text, a synthesized signature (`name(params) -> return_type`), and the first line of its docstring if any.

### `chunker.py` — AST-aware chunking (the "cAST" rule)
Converts `Symbol`s into `Chunk`s under one hard rule: **never cut a function in half.**
- One function/method → one chunk (or, if it's very large, several chunks split only on whole-line boundaries via `_pack_lines`, never mid-line — `MAX_CHARS = 1600` is a soft cap, not a hard truncation).
- One class → a lightweight *skeleton* chunk (signature + docstring only) — its methods are already separate chunks, so the body is never duplicated in the index.

Every chunk also has an `embed_text` property that prepends a synthetic header (`file :: qualified_name signature` + docstring) before the source. This is deliberate: a bare function body like `return db["users"].get(email)` embeds ambiguously, but `db.py :: get_user(email: str)\nLook up a user record by email...` embeds as *what the code is*, which is what makes natural-language queries match it. Chunk IDs are a stable SHA-1 of `(file, qualified_name, start_line, part)`, so re-indexing the same code always produces the same IDs.

### `embedder.py` — text → vectors
A single `Embedder` interface with two implementations, selected automatically by `get_embedder()`:

| | `HashEmbedder` | `VoyageEmbedder` |
|---|---|---|
| Cost / setup | Free, no key, fully offline | `VOYAGE_API_KEY` (200M free tokens) |
| Model | Deterministic hashing bag-of-subtokens (MD5) | `voyage-code-3`, a code-specific embedding model |
| Dimension | 256 (configurable, `HASH_DIM`) | 1024 (configurable, `EMBED_DIM`) |
| Quality | Baseline — enough to prove the pipeline works | Production-grade semantic retrieval |

`HashEmbedder` splits identifiers into subtokens (`authenticate_user` → `authenticate`, `user`, plus the raw token) using a camelCase/snake_case-aware regex, so an English query like "authenticate" can still hit `authenticate_user` without any model at all. It's a bag-of-subtokens hash, not a learned embedding — good enough to demonstrate retrieval end-to-end, not a substitute for `voyage-code-3` in production.

`get_embedder(settings, offline=False)` picks Voyage automatically whenever a key is present and `--offline` wasn't passed; otherwise it always falls back to the hash embedder, so the tool never hard-fails for lack of a key. **The two are not interchangeable mid-index**: they produce different-sized vectors, so switching modes requires re-running `index` (the CLI's error message in `cmd_ask` says this explicitly when a dimension mismatch causes a search failure).

### `store.py` — vector storage (Qdrant)
A thin wrapper around `qdrant-client` — the only file in the codebase that imports it. Two modes, selected by whether `QDRANT_URL` is set:
- **Local mode** (default): a folder on disk (`QDRANT_PATH`, `./.qdrant_data`), no server process, zero setup.
- **Server mode**: a real Qdrant instance (see `docker-compose.yml`), for concurrent access / production scale.

`recreate(dim)` drops and rebuilds the collection sized for the active embedder's dimension — every `index` run is a full rebuild, not an incremental merge, which keeps the mental model simple (what you last indexed is exactly what's queryable) at the cost of re-embedding everything each time (acceptable at this scale; incremental indexing is Phase 5). Chunk IDs are mapped to Qdrant point IDs via a fixed-namespace UUID5, and each point's payload carries everything needed to reconstruct a `Hit` without a second lookup (`file`, `qualified_name`, `kind`, line range, `signature`, `docstring`, `source`).

### `indexer.py` — orchestration
`index_repo()` is the only place that wires walker → parser → chunker → embedder → store together for the write path: parse every file into symbols, chunk all of them, embed every chunk's `embed_text` in one batched call, `recreate()` the collection at the right dimension, then `upsert()`. Returns a small stats dict (`files`, `symbols`, `chunks`, `embedder`) that the CLI prints as-is.

### `retriever.py` — naive similarity search (Phase 1 baseline, by design)
`search()` embeds the question with `input_type="query"` (Voyage encodes queries and documents asymmetrically for better retrieval; the hash embedder ignores the distinction) and returns Qdrant's nearest neighbors by cosine similarity. This is intentionally the entire retrieval strategy for now — no graph traversal, no reranking. The README documents its measured failure mode: asking about `authenticate_user` retrieves it, but not the `verify_password` helper it calls, because nothing in `verify_password`'s text looks like the question. This module is the named integration point for Phase 2 — dependency-graph traversal will expand a similarity hit into its `calls` neighborhood *here*.

### `answer.py` — prompt assembly + LLM call
Builds a single deterministic prompt (`build_prompt`) from the question and the retrieved chunks — each rendered as a fenced code block with a `qualified_name (file:line)` header — plus a system instruction that constrains the model to answer **only** from the provided code and to **cite `file:line` for every claim**. This is a grounding constraint, not a formatting suggestion: it's what keeps `ask` from hallucinating behavior that isn't in the retrieved context.

`answer()` then tries configured LLM providers in a fixed priority order, calling the first one with a key set — **Gemini → Anthropic → OpenAI** — via three structurally identical branches (each lazily imports its SDK, so you only need the one package for the provider you actually use). If a call raises, the exception is caught, surfaced inline (`[Gemini call failed: ...]`), and followed by the same prompt preview used when no key is set at all — so a billing error or bad model name degrades to "here's what would have been asked," never a crash. With no provider key configured, `_preview()` alone is returned: the exact prompt, unsent, so the tool is fully inspectable with zero API keys.

### `config.py` — settings
The single `Settings` dataclass, populated from environment variables read once via `python-dotenv`'s `load_dotenv()`. Every other module receives a `Settings` instance as a parameter rather than reading `os.environ` itself — this is what makes "which embedder/provider is active" fully determined by one object you can construct by hand in a test, log, or override for a single call.

### `cli.py` — the entry point
A thin `argparse` layer with three subcommands and no business logic of its own:

| Command | Backing function | Purpose |
|---|---|---|
| `symbols <path>` | `parser.extract_symbols` | List every function/class/method with line ranges — Phase 0's deliverable, still useful standalone. |
| `index --repo <dir> [--offline]` | `indexer.index_repo` | Run the full write pipeline. |
| `ask "<question>" [--k N] [--offline]` | `retriever.search` + `answer.answer` | Run the full read pipeline and print scored matches + the answer. |

`--offline` on `index`/`ask` forces `HashEmbedder` even if `VOYAGE_API_KEY` is set — useful for testing the free path without unsetting keys.

## 5. Data model

The pipeline transforms one representation into the next; nothing is mutated in place.

```
Symbol            (parser.py)      →  Chunk              (chunker.py)     →  Hit                (store.py)
─────────────────────────────────     ──────────────────────────────────     ──────────────────────────────
name, kind                            id (stable SHA-1)                      score (similarity)
file                                   file, qualified_name, kind             file, qualified_name, kind
start_line, end_line                   start_line, end_line, part             start_line, end_line
source (full text)                     signature, docstring                   signature, docstring
signature, docstring                   source (chunk text)                    source
parent (enclosing class)               embed_text (header + source)
```

`Symbol` is what the parser knows about a piece of code. `Chunk` is what gets embedded and stored — same information, repackaged for retrieval, with a stable identity independent of re-parsing order. `Hit` is what comes back from a query — a `Chunk`'s payload plus a similarity `score`. `qualified_name` (`ClassName.method_name`, or just `function_name`) is threaded through all three so every layer of output — CLI listings, retrieved-context headers, LLM citations — refers to code the same way.

## 6. Configuration surface

Everything is controlled by `.env` (see `.env.example`); nothing requires editing code.

| Concern | Env vars | Default behavior with none set |
|---|---|---|
| Vector store | `QDRANT_URL`, `QDRANT_PATH`, `COLLECTION` | Local on-disk Qdrant at `./.qdrant_data` |
| Embeddings | `VOYAGE_API_KEY`, `EMBED_MODEL`, `EMBED_DIM`, `HASH_DIM` | Offline hash embedder, 256-dim |
| LLM answers | `GEMINI_API_KEY`/`GEMINI_MODEL`, `ANTHROPIC_API_KEY`/`LLM_MODEL`, `OPENAI_API_KEY`/`OPENAI_MODEL` | Prompt preview, no model call |

Provider priority (first key found wins, at both the embedding and the answer step) is what lets you go from "zero setup" to "production quality" by only ever *adding* keys — never by editing source.

## 7. Current limitations (by design, not oversight)

- **Retrieval is purely lexical/semantic similarity.** It has no notion of "this function calls that one." This is Phase 1's known, intended gap — see §1 and the README's worked example.
- **No incremental indexing.** Every `index` run re-embeds and re-uploads the entire repo. Fine at demo scale; addressed in Phase 5.
- **Python only.** `parser.py` is hardwired to the `tree-sitter-python` grammar. The tree-sitter choice makes adding a language a contained change, but it isn't done yet.
- **No reranking or hybrid search.** Results are raw cosine-similarity order from Qdrant. BM25 hybrid is on the roadmap (Phase 4).

## 8. Roadmap

- **Phase 0 — Skeleton** ✅ `symbols`: list every function/class/method with exact locations.
- **Phase 1 — Naive RAG baseline** ✅ *(this repo)* parse → chunk → embed → store → similarity-retrieve → answer.
- **Phase 2 — The code graph** ⏭ resolve call targets (via Jedi) into a `networkx` graph of `calls` / `imports` / `defines` edges.
- **Phase 3 — Dependency-aware retrieval** ⏭ from a similarity-anchored hit, walk the graph outward to pull in what it depends on, bounded by depth and a token budget — plugs into `retriever.py`.
- **Phase 4 — Ranking & hybrid** ⏭ BM25 hybrid search (native in Qdrant) + PageRank-style trimming of the expanded graph neighborhood.
- **Phase 5 — Polish** ⏭ incremental re-indexing, caching, a minimal UI, and a naive-vs-graph evaluation harness to quantify the Phase 1→3 improvement.

## 9. Project structure

```
codebase-reader/
├─ reader.py                 entry point: python reader.py <command>
├─ requirements.txt
├─ .env.example              copy to .env
├─ docker-compose.yml        real Qdrant service for production
├─ sample_repo/              tiny demo repo with cross-file dependencies
│  ├─ auth.py                authenticate_user → get_user, verify_password, make_token
│  ├─ crypto.py
│  └─ db.py
└─ codebase_reader/
   ├─ config.py               all settings, read once from .env               (§4, §6)
   ├─ walker.py                find .py files                                  (§4)
   ├─ parser.py                tree-sitter symbol extraction        [Phase 0]  (§4)
   ├─ chunker.py                AST-aware chunking                             (§4)
   ├─ embedder.py               Voyage + offline hash embedders                (§4)
   ├─ store.py                  Qdrant wrapper                                 (§4)
   ├─ indexer.py                walk → parse → chunk → embed → store           (§4)
   ├─ retriever.py              naive similarity search              [Phase 2 hooks in here]
   ├─ answer.py                 prompt assembly + LLM call / preview           (§4)
   └─ cli.py                    symbols / index / ask                         (§4)
```

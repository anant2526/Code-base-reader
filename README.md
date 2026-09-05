# Codebase Reader

A code-aware RAG tool: point it at a Python repo and ask *"how does this function work?"* — instead of reading every line by hand.

Most RAG chops a document into chunks and retrieves by text similarity. That fails on code, because a function's meaning lives in its **connections** — the helpers it calls, the class it lives on, the callers that use it. This project builds toward retrieval that *follows those connections*.

This repo is **Phase 0–1**: the foundation (parse → chunk → embed → store → answer) plus a deliberately naive retriever, so you have a working baseline — and a clear "before" — before the dependency graph lands in Phase 2.

> Full architecture & roadmap: see [ARCHITECTURE.md](ARCHITECTURE.md). This README is how to run what's built.

---

## Quickstart (no API keys needed)

Everything runs offline out of the box: with no keys set, it uses a free built-in embedder and prints the LLM prompt instead of calling a model.

Create a virtual environment first. This isolates the dependencies **and** gives you working `python` / `pip` commands — on macOS the bare names usually aren't on your PATH, only `python3` / `pip3`.

```bash
cd codebase-reader

python3 -m venv .venv          # create an isolated environment
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Phase 0 — see the structure tree-sitter extracts
python reader.py symbols sample_repo

# Phase 1 — build the search index (into local Qdrant, a folder on disk)
python reader.py index --repo sample_repo

# Phase 1 — ask a question
python reader.py ask "how does authenticate_user work?"
```

That's it. No server, no keys, no cost.

> **Prefer no venv?** Use `python3` and `pip3` (or `python3 -m pip`) in place of `python` / `pip`.
>
> **VS Code warnings on the imports?** After installing, click **Select Python Interpreter** in the status bar and choose the `.venv` one. The red underlines on `import tree_sitter` just mean the package isn't installed in the interpreter yet — they clear once the venv is selected. They are not code errors.

---

## Watch the naive baseline fall short (on purpose)

Ask about `authenticate_user` and look at what similarity search retrieves:

```
Top 4 matches (naive similarity search):
   0.397  authenticate_user                auth.py:24
   0.190  make_token                       crypto.py:19
   0.153  Session.__init__                 auth.py:15
   0.150  get_user                         db.py:19
```

`authenticate_user` calls **`verify_password`** — but it isn't in the results. Similarity search had no reason to fetch it, because a password-check helper doesn't "look like" the question. The model would be left guessing what that call does.

**That gap is the whole reason for Phase 2.** Once we build the dependency graph, we'll start from `authenticate_user` and *walk its `calls` edges* to pull in `verify_password`, `get_user`, and `make_token` — every definition it depends on — no matter how differently they read.

---

## Going to production

Flip on real quality by filling in `.env` (copy `.env.example` first):

**1. Better embeddings — voyage-code-3.** Add `VOYAGE_API_KEY`. The first 200M tokens are free, far more than a repo needs. The tool switches automatically; just re-index.

**2. A real Qdrant service.** Instead of local-folder mode:

```bash
docker compose up -d          # starts Qdrant on :6333
# then in .env:  QDRANT_URL=http://localhost:6333
python reader.py index --repo sample_repo
```

**3. Real answers.** Add `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`). `ask` will call the model instead of printing the prompt.

> Switching embedder (offline ↔ voyage) changes the vector size, so **re-index** after any switch.

---

## Commands

| Command | What it does |
| --- | --- |
| `python reader.py symbols <path>` | List every function/class/method with line ranges (Phase 0). |
| `python reader.py index --repo <dir>` | Parse, chunk, embed, and store the whole repo. |
| `python reader.py ask "<question>" --k <n>` | Retrieve the top-n chunks and answer (or preview the prompt). |

Add `--offline` to `index`/`ask` to force the free hash embedder even if a Voyage key is set.

---

## Using it on a different repo

`sample_repo` is just the default — point `--repo` at any folder of Python files, local or elsewhere on disk:

```bash
python reader.py symbols /path/to/other-repo     # optional: sanity-check what it finds first
python reader.py index --repo /path/to/other-repo
python reader.py ask "your question about that repo"
```

Each `index` run **replaces** whatever was indexed before (the collection is dropped and rebuilt), so `ask` always answers questions about the most recently indexed repo. To keep several repos indexed at once and switch between them without re-indexing, give each one its own collection by setting `COLLECTION` in `.env` (e.g. `COLLECTION=my_other_repo`) before indexing it — they're stored independently under `.qdrant_data`.

---

## How it works (the pipeline)

```
walker.py    find every .py file
   ↓
parser.py    tree-sitter → functions / classes / methods (+ line ranges, signatures, docstrings)
   ↓
chunker.py   one symbol per chunk, never split mid-function; prepend a context header
   ↓
embedder.py  voyage-code-3 (prod)  |  hash embedder (offline, free)
   ↓
store.py     Qdrant (local folder or a real server) — thin wrapper, easy to swap
   ↓
retriever.py embed the question, pull nearest chunks   ← Phase 2 will expand along the graph here
   ↓
answer.py    assemble prompt, call the LLM (or preview it)
```

## Project structure

```
codebase-reader/
├─ reader.py                 # entry point: python reader.py <command>
├─ requirements.txt
├─ .env.example              # copy to .env
├─ docker-compose.yml        # a real Qdrant service for production
├─ sample_repo/              # tiny demo repo with cross-file dependencies
│  ├─ auth.py                # authenticate_user → get_user, verify_password, make_token
│  ├─ crypto.py
│  └─ db.py
└─ codebase_reader/
   ├─ config.py              # all settings, read once from .env
   ├─ walker.py              # find .py files
   ├─ parser.py              # tree-sitter symbol extraction  (Phase 0)
   ├─ chunker.py             # AST-aware chunking
   ├─ embedder.py            # Voyage + offline hash embedders
   ├─ store.py               # Qdrant wrapper
   ├─ indexer.py             # walk → parse → chunk → embed → store
   ├─ retriever.py           # naive similarity search  (Phase 2 hooks in here)
   ├─ answer.py              # prompt assembly + LLM call / preview
   └─ cli.py                 # symbols / index / ask
```

## Roadmap

- **Phase 0 — Skeleton** ✅ list every symbol with its location.
- **Phase 1 — Naive RAG baseline** ✅ parse → chunk → embed → Qdrant → retrieve → answer.
- **Phase 2 — The code graph** ⏭ resolve calls (with Jedi) and build a networkx graph of `calls`/`imports`/`defines` edges.
- **Phase 3 — Dependency-aware retrieval** ⏭ from an anchor, walk the graph to pull in the definitions it depends on (with a depth + token budget).
- **Phase 4 — Ranking & hybrid** ⏭ BM25 hybrid search (native in Qdrant) + PageRank-based trimming.
- **Phase 5 — Polish** ⏭ incremental re-indexing, caching, a small UI, and a naive-vs-graph evaluation.

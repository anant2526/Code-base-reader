# Codebase Reader

A code-aware RAG tool: point it at a Python repo and ask *"how does this function work?"* — instead of reading every line by hand.

Most RAG chops a document into chunks and retrieves by text similarity. That fails on code, because a function's meaning lives in its **connections** — the helpers it calls, the class it lives on, the callers that use it. This project builds toward retrieval that *follows those connections*.

This repo is **Phase 0–3**: the foundation (parse → chunk → embed → store → answer), the **code graph** (who-calls-what, via tree-sitter + Jedi + networkx), and **graph-aware retrieval** — `ask` now walks the graph from the matched function to pull in the definitions it depends on.

> **`ask` is graph-aware by default.** Run `ask "..." --no-graph` for the naive Phase 1 baseline — the two side by side are the project's before/after.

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

# Phase 1+2 — build BOTH indexes: vectors into Qdrant, and the code graph
python reader.py index --repo sample_repo

# Phase 1 — ask a question (naive similarity retrieval)
python reader.py ask "how does authenticate_user work?"

# Phase 2 — query the code graph
python reader.py graph calls authenticate_user
python reader.py graph callers verify_password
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

**That gap is the whole reason for the graph.**

---

## Phase 2: the graph knows what similarity search doesn't

The same question, asked of the code graph:

```
$ python reader.py graph calls authenticate_user

authenticate_user                auth.py:24
  calls 4 symbol(s):
    -> Session                          auth.py:12
    -> make_token                       crypto.py:19
    -> verify_password                  crypto.py:13
    -> get_user                         db.py:19
```

Every real dependency, across three files — including the `verify_password` that similarity search missed. And the reverse direction works too, which embeddings can never do:

```
$ python reader.py graph callers verify_password

verify_password                  crypto.py:13
  called by 1 symbol(s):
    <- authenticate_user                auth.py:24
```

How it's built: tree-sitter finds every call site, **Jedi** resolves each one to its real definition (following imports and scope, so `save()` maps to the *right* `save`), and **networkx** holds the result. On the sample repo that's 15 call sites → 5 in-repo edges, with 10 stdlib calls correctly filtered out.

## Phase 3: the graph feeds retrieval

`ask` now uses the graph. Same question, two modes:

```
$ python reader.py ask "how does authenticate_user work?" --no-graph   # NAIVE
   authenticate_user   make_token   Session.__init__   get_user
   # verify_password is MISSING — similarity never fetched it

$ python reader.py ask "how does authenticate_user work?"              # GRAPH-AWARE
  [anchor    ] authenticate_user      auth.py:24
  [dependency] verify_password        crypto.py:13   ← pulled in by walking the graph
  [dependency] Session                auth.py:12
  [deep-dep  ] connect                db.py:6
```

The anchor comes from vector search; then we walk `calls` edges (depth 1 → full source, depth 2 → signature only), add the class it belongs to and a couple of callers, and trim to a token budget by PageRank. Every piece is labeled in the prompt by *why* it's there, so the model — and you — can see the dependency chain.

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

**3. Real answers.** Add `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY`. `ask` will call the model instead of printing the prompt.

**Using Gemini?** A single `GEMINI_API_KEY` powers **both** the embeddings and the answers — no other provider needed:

```bash
pip install google-genai
# in .env:
GEMINI_API_KEY=your-key
python reader.py index --repo sample_repo   # embeds with gemini-embedding-001
python reader.py ask "how does authenticate_user work?"   # answers with gemini-3.6-flash
```

Provider priority: embeddings use Voyage → Gemini → offline hash; answers use Anthropic → OpenAI → Gemini. (voyage-code-3 is still the strongest for *code* retrieval, but Gemini embeddings work well and keep you on one key.) Remember: switching the embedder changes the vector size, so **re-index** after changing it.

> Switching embedder (offline ↔ voyage) changes the vector size, so **re-index** after any switch.

---

## Commands

| Command | What it does |
| --- | --- |
| `python reader.py symbols <path>` | List every function/class/method with line ranges (Phase 0). |
| `python reader.py index --repo <dir>` | Parse once; build the vector index **and** the code graph. Add `--no-graph` to skip Phase 2. |
| `python reader.py ask "<question>"` | Graph-aware retrieval + answer. Add `--no-graph` for the naive baseline. |
| `python reader.py graph stats` | Node/edge counts for the code graph. |
| `python reader.py graph calls <name>` | What this symbol depends on. |
| `python reader.py graph callers <name>` | What calls this symbol. |
| `python reader.py graph top --k <n>` | Most-referenced symbols, by PageRank over call edges. |
| `python reader.py graph dead` | Symbols nothing in the repo calls (candidates only). |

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
parser.py    tree-sitter → Symbols (defs) + References (call sites)   ← ONE parse
   ↓
   ├─────────────────────────────┬──────────────────────────────────┐
   ↓ vector index                ↓ code graph (Phase 2)
chunker.py   one symbol/chunk    resolver.py  Jedi: call site → real definition
   ↓         + context header       ↓
embedder.py  voyage-code-3       graph.py     networkx: calls / defines edges
   ↓         | hash (offline)       ↓
store.py     Qdrant                 .graph_data/graph.json
   ↓                                ↓
retriever.py embed question,     (Phase 3 walks these edges
   ↓         pull nearest         to expand the retrieved context)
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
   ├─ parser.py              # tree-sitter → Symbols + References  (Phase 0 / 2)
   ├─ chunker.py             # AST-aware chunking
   ├─ embedder.py            # Voyage + offline hash embedders
   ├─ store.py               # Qdrant wrapper
   ├─ resolver.py            # Jedi: call site → real definition   (Phase 2)
   ├─ graph.py               # networkx graph + queries + PageRank (Phase 2)
   ├─ indexer.py             # one parse → vector index + code graph
   ├─ retriever.py           # naive similarity search  (the --no-graph baseline)
   ├─ expander.py            # graph-aware retrieval: anchor → walk edges  (Phase 3)
   ├─ answer.py              # prompt assembly + LLM call / preview
   └─ cli.py                 # symbols / index / ask / graph
```

## Roadmap

- **Phase 0 — Skeleton** ✅ list every symbol with its location.
- **Phase 1 — Naive RAG baseline** ✅ parse → chunk → embed → Qdrant → retrieve → answer.
- **Phase 2 — The code graph** ✅ resolve call sites with Jedi and build a networkx graph of `calls`/`defines` edges, with `graph` queries and PageRank.
- **Phase 3 — Dependency-aware retrieval** ✅ `ask` walks the graph from the anchor to pull in dependencies (depth + PageRank budget), labeled by role.
- **Phase 4 — Ranking & hybrid** ⏭ BM25 hybrid search (native in Qdrant) + PageRank-based trimming.
- **Phase 5 — Polish** ⏭ incremental re-indexing, caching, a small UI, and a naive-vs-graph evaluation.

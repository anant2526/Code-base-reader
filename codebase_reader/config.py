"""All configuration lives here, read once from the environment (.env).

Design choice: nothing else in the codebase reads os.environ directly. Every
module takes a Settings object. That keeps configuration in one place and makes
the code easy to test (you can build a Settings by hand).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # read a local .env file if present (harmless if it isn't)


@dataclass
class Settings:
    # --- Qdrant (the vector store) ---
    # Leave qdrant_url empty to use fast local mode (a folder on disk, no server).
    # Set it (e.g. http://localhost:6333) to talk to a real Qdrant service.
    qdrant_url: str | None = os.getenv("QDRANT_URL") or None
    qdrant_path: str = os.getenv("QDRANT_PATH", "./.qdrant_data")
    collection: str = os.getenv("COLLECTION", "codebase")

    # --- Code graph (Phase 2) ---
    # The structural index: nodes = symbols, edges = calls / defines.
    graph_path: str = os.getenv("GRAPH_PATH", "./.graph_data/graph.json")

    # --- Embeddings ---
    # With a Voyage key we use voyage-code-3. Without one, the tool falls back to
    # an offline hash embedder automatically, so it always runs.
    voyage_api_key: str | None = os.getenv("VOYAGE_API_KEY") or None
    embed_model: str = os.getenv("EMBED_MODEL", "voyage-code-3")
    embed_dim: int = int(os.getenv("EMBED_DIM", "1024"))
    hash_dim: int = int(os.getenv("HASH_DIM", "256"))

    # --- Answer step (the LLM) ---
    # Without a key, `ask` prints the prompt that WOULD be sent, so you can see
    # exactly what the model would receive.
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY") or None
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    llm_model_anthropic: str = os.getenv("LLM_MODEL", "claude-3-5-sonnet-latest")
    llm_model_openai: str = os.getenv("OPENAI_MODEL", "gpt-4o")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

    # Gemini can also do the embeddings, so a single Gemini key runs the whole
    # pipeline (search + answers) with no other provider.
    gemini_embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    gemini_embed_dim: int = int(os.getenv("GEMINI_EMBED_DIM", "768"))

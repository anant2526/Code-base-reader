"""Step 4 of indexing: turn text into vectors (embeddings).

Two interchangeable embedders behind one interface:

  * VoyageEmbedder  — voyage-code-3 via API. Best quality (production).
  * HashEmbedder    — deterministic, offline, free. Lets the whole pipeline
                      run with zero API keys so you can see it work today.

get_embedder() picks Voyage when a key is present, otherwise the hash embedder.
Whatever you index with, you must query with — the vector sizes differ.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")


class Embedder:
    dim: int = 0
    name: str = "base"

    def embed(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        raise NotImplementedError


class HashEmbedder(Embedder):
    """Offline embeddings via a hashing bag-of-subtokens.

    We split identifiers into subtokens (authenticate_user -> authenticate, user)
    so a plain-English query can still match code. Uses a stable hash (md5), so
    vectors are identical across separate runs of `index` and `ask`.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = "hash (offline)"

    def embed(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        vecs: list[list[float]] = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            for tok in _subtokens(text):
                h = _stable_hash(tok)
                v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v /= norm
            vecs.append(v.tolist())
        return vecs


class VoyageEmbedder(Embedder):
    """Production embeddings via voyage-code-3 (first 200M tokens are free)."""

    def __init__(self, model: str = "voyage-code-3", dim: int = 1024, api_key: str | None = None):
        import voyageai  # lazy import so the package runs without it installed
        self.client = voyageai.Client(api_key=api_key) if api_key else voyageai.Client()
        self.model = model
        self.dim = dim
        self.name = model

    def embed(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        out: list[list[float]] = []
        batch = 128
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            try:
                res = self.client.embed(chunk, model=self.model,
                                        input_type=input_type, output_dimension=self.dim)
            except TypeError:
                # older SDKs don't accept output_dimension
                res = self.client.embed(chunk, model=self.model, input_type=input_type)
            out.extend(res.embeddings)
        return out


def get_embedder(settings, offline: bool = False) -> Embedder:
    if not offline and settings.voyage_api_key:
        return VoyageEmbedder(settings.embed_model, settings.embed_dim, settings.voyage_api_key)
    return HashEmbedder(settings.hash_dim)


# --- internals -------------------------------------------------------------

def _subtokens(text: str) -> list[str]:
    toks: list[str] = []
    for t in _TOKEN.findall(text):
        low = t.lower()
        toks.append(low)
        for part in t.split("_"):
            for cc in _CAMEL.findall(part):
                cc = cc.lower()
                if cc and cc != low:
                    toks.append(cc)
    return toks


def _stable_hash(tok: str) -> int:
    return int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")

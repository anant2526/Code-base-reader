"""Step 5 of indexing + retrieval: the vector store (Qdrant).

A thin wrapper so the rest of the app never imports Qdrant directly — swapping
or upgrading later is a one-file change (a production habit worth having early).

Local mode (a folder on disk) needs no server and is great for development.
Set QDRANT_URL to point at a real Qdrant service for production.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .chunker import Chunk

# fixed namespace so a chunk's stable id always maps to the same Qdrant point id
_NS = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


@dataclass
class Hit:
    score: float
    file: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    source: str

    @property
    def location(self) -> str:
        return f"{self.file}:{self.start_line}"


class VectorStore:
    def __init__(self, settings):
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
            self.mode = f"server {settings.qdrant_url}"
        else:
            self.client = QdrantClient(path=settings.qdrant_path)
            self.mode = f"local {settings.qdrant_path}"
        self.collection = settings.collection

    def recreate(self, dim: int) -> None:
        """Drop and recreate the collection sized for `dim`-dimensional vectors."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch: int = 128) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_NS, c.id)),
                vector=vec,
                payload={
                    "file": c.file, "qualified_name": c.qualified_name, "kind": c.kind,
                    "start_line": c.start_line, "end_line": c.end_line,
                    "signature": c.signature, "docstring": c.docstring, "source": c.source,
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        for i in range(0, len(points), batch):
            self.client.upsert(self.collection, points=points[i:i + batch])

    def search(self, vector: list[float], limit: int = 8) -> list[Hit]:
        res = self.client.query_points(self.collection, query=vector, limit=limit)
        hits: list[Hit] = []
        for p in res.points:
            pl = p.payload or {}
            hits.append(Hit(
                score=p.score, file=pl.get("file", "?"),
                qualified_name=pl.get("qualified_name", "?"), kind=pl.get("kind", "?"),
                start_line=pl.get("start_line", 0), end_line=pl.get("end_line", 0),
                signature=pl.get("signature", ""), docstring=pl.get("docstring", ""),
                source=pl.get("source", ""),
            ))
        return hits

    def count(self) -> int:
        return self.client.count(self.collection).count

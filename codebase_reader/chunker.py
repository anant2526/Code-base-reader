"""Step 3 of indexing: turn Symbols into retrievable Chunks.

The golden rule (from AST-aware / "cAST" chunking): never cut a function in
half. One function or method = one chunk. Classes become a light skeleton
(their methods are separate chunks, so we don't store the body twice). A huge
function is split on line boundaries into a few parts, never mid-line.

We also prepend a header (file, qualified name, signature, docstring) to the
text we embed, so a bare function body embeds as *what it is*, which makes
natural-language search work far better.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .parser import Symbol

MAX_CHARS = 1600  # soft cap per chunk before we split a very long function


@dataclass
class Chunk:
    id: str              # stable id derived from file + name + position
    file: str
    qualified_name: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    source: str          # what we show the model / the user
    part: int = 0        # 0 unless a big function was split into parts

    @property
    def embed_text(self) -> str:
        """The text we actually send to the embedder (header + body)."""
        head = f"{self.file} :: {self.qualified_name} {self.signature}".strip()
        doc = f"\n{self.docstring}" if self.docstring else ""
        return f"# {head}{doc}\n\n{self.source}"

    @property
    def location(self) -> str:
        return f"{self.file}:{self.start_line}"


def chunk_symbols(symbols: list[Symbol], max_chars: int = MAX_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in symbols:
        if s.kind == "class":
            skeleton = s.signature + ":"
            if s.docstring:
                skeleton += f'\n    """{s.docstring}"""'
            chunks.append(_chunk(s, skeleton, 0))
            continue

        pieces = _pack_lines(s.source, max_chars)
        for i, piece in enumerate(pieces):
            chunks.append(_chunk(s, piece, i))
    return chunks


# --- internals -------------------------------------------------------------

def _chunk(s: Symbol, source: str, part: int) -> Chunk:
    return Chunk(
        id=_cid(s.file, s.qualified_name, s.start_line, part),
        file=s.file, qualified_name=s.qualified_name, kind=s.kind,
        start_line=s.start_line, end_line=s.end_line,
        signature=s.signature, docstring=s.docstring, source=source, part=part,
    )


def _cid(file: str, qname: str, start: int, part: int) -> str:
    return hashlib.sha1(f"{file}:{qname}:{start}:{part}".encode()).hexdigest()


def _pack_lines(text: str, max_chars: int) -> list[str]:
    """Greedily pack whole lines into pieces of at most `max_chars` characters."""
    lines = text.splitlines(keepends=True)
    parts: list[str] = []
    cur: list[str] = []
    size = 0
    for ln in lines:
        if size + len(ln) > max_chars and cur:
            parts.append("".join(cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln)
    if cur:
        parts.append("".join(cur))
    return parts or [text]

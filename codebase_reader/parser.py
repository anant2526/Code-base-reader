"""Step 2 of indexing: read code structure with tree-sitter.

This is the Phase 0 heart: turn a .py file (just text) into a list of Symbols —
functions, methods, and classes — each with its exact line range, signature,
and docstring. tree-sitter understands Python's grammar, so this is reliable
even on files with syntax errors, and swapping in another language later is
just a different grammar.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser


@lru_cache(maxsize=1)
def _parser() -> Parser:
    """Build the tree-sitter parser once and reuse it."""
    return Parser(Language(tspython.language()))


@dataclass
class Symbol:
    name: str
    kind: str            # "function" | "method" | "class"
    file: str            # repo-relative path, e.g. "auth.py"
    start_line: int      # 1-indexed, inclusive
    end_line: int        # 1-indexed, inclusive
    source: str          # the full source text of this symbol
    signature: str = ""  # e.g. "authenticate_user(email: str, password: str)"
    docstring: str = ""  # first line of the docstring, if any
    parent: str | None = None   # enclosing class name, for methods

    @property
    def qualified_name(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


def extract_symbols(file: str, source: bytes) -> list[Symbol]:
    """Parse `source` (bytes) and return every top-level function/class and method."""
    root = _parser().parse(source).root_node
    out: list[Symbol] = []
    _visit(root, source, file, parent=None, out=out)
    return out


# --- internals -------------------------------------------------------------

def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _visit(node: Node, src: bytes, file: str, parent: str | None, out: list[Symbol]) -> None:
    """Walk direct children, collecting defs. Recurse into classes and decorators."""
    for child in node.named_children:
        if child.type == "decorated_definition":
            # e.g. @staticmethod over a def — look inside for the real definition
            _visit(child, src, file, parent, out)
        elif child.type == "function_definition":
            name = child.child_by_field_name("name")
            body = child.child_by_field_name("body")
            out.append(Symbol(
                name=name.text.decode() if name else "?",
                kind="method" if parent else "function",
                file=file,
                start_line=child.start_point[0] + 1,   # tree-sitter is 0-indexed
                end_line=child.end_point[0] + 1,
                source=_text(child, src),
                signature=_signature(child, src),
                docstring=_docstring(body, src),
                parent=parent,
            ))
        elif child.type == "class_definition":
            name = child.child_by_field_name("name")
            body = child.child_by_field_name("body")
            cname = name.text.decode() if name else "?"
            out.append(Symbol(
                name=cname, kind="class", file=file,
                start_line=child.start_point[0] + 1,
                end_line=child.end_point[0] + 1,
                source=_text(child, src),
                signature=f"class {cname}",
                docstring=_docstring(body, src),
                parent=parent,
            ))
            if body is not None:
                _visit(body, src, file, parent=cname, out=out)  # get the methods


def _signature(fn: Node, src: bytes) -> str:
    name = fn.child_by_field_name("name")
    params = fn.child_by_field_name("parameters")
    ret = fn.child_by_field_name("return_type")
    sig = (name.text.decode() if name else "?") + (_text(params, src) if params else "()")
    if ret is not None:
        sig += " -> " + _text(ret, src)
    return sig


def _docstring(body: Node | None, src: bytes) -> str:
    """Return the first line of the docstring, if the body starts with a string."""
    if body is None:
        return ""
    for stmt in body.named_children:
        if stmt.type == "expression_statement" and stmt.named_children:
            inner = stmt.named_children[0]
            if inner.type == "string":
                raw = _text(inner, src).strip()
                for q in ('"""', "'''", '"', "'"):
                    if raw.startswith(q) and raw.endswith(q) and len(raw) >= 2 * len(q):
                        raw = raw[len(q):-len(q)]
                        break
                lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                return lines[0] if lines else ""
        break  # only the very first statement can be a docstring
    return ""

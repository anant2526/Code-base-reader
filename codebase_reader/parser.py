"""Read code structure with tree-sitter.

Phase 0 gave us Symbols — every function, method, and class with its exact
line range. Phase 2 adds References — every *call site*, tagged with the symbol
it appears inside. Symbols become the graph's nodes; references become its edges
once `resolver.py` works out which definition each call actually points to.

Both come from a single parse (`parse_file`), which is what lets the vector
index and the code graph share one pass over the repo.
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


@dataclass
class Reference:
    """A call site: a name being invoked, and the symbol it sits inside."""
    name: str            # the called name, e.g. "verify_password"
    file: str            # file containing the call site
    line: int            # 1-indexed line of the name (what Jedi wants)
    col: int             # 0-indexed column of the name
    from_symbol: str     # qualified name of the enclosing function/method


def parse_file(file: str, source: bytes) -> tuple[list[Symbol], list[Reference]]:
    """Parse once, return every definition and every call site in the file."""
    root = _parser().parse(source).root_node
    symbols: list[Symbol] = []
    references: list[Reference] = []
    _visit(root, source, file, None, symbols, references)
    return symbols, references


def extract_symbols(file: str, source: bytes) -> list[Symbol]:
    """Definitions only (used by the `symbols` command and the chunker)."""
    return parse_file(file, source)[0]


# --- internals -------------------------------------------------------------

def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _visit(node: Node, src: bytes, file: str, parent: str | None,
           symbols: list[Symbol], references: list[Reference]) -> None:
    """Walk direct children, collecting defs. Recurse into classes and decorators."""
    for child in node.named_children:
        if child.type == "decorated_definition":
            # e.g. @staticmethod over a def — look inside for the real definition
            _visit(child, src, file, parent, symbols, references)

        elif child.type == "function_definition":
            name = child.child_by_field_name("name")
            body = child.child_by_field_name("body")
            sym = Symbol(
                name=name.text.decode() if name else "?",
                kind="method" if parent else "function",
                file=file,
                start_line=child.start_point[0] + 1,   # tree-sitter is 0-indexed
                end_line=child.end_point[0] + 1,
                source=_text(child, src),
                signature=_signature(child, src),
                docstring=_docstring(body, src),
                parent=parent,
            )
            symbols.append(sym)
            # every call inside this function belongs to it (nested defs included,
            # since we don't create separate symbols for them)
            if body is not None:
                references.extend(_calls_in(body, file, sym.qualified_name))

        elif child.type == "class_definition":
            name = child.child_by_field_name("name")
            body = child.child_by_field_name("body")
            cname = name.text.decode() if name else "?"
            symbols.append(Symbol(
                name=cname, kind="class", file=file,
                start_line=child.start_point[0] + 1,
                end_line=child.end_point[0] + 1,
                source=_text(child, src),
                signature=f"class {cname}",
                docstring=_docstring(body, src),
                parent=parent,
            ))
            if body is not None:
                # methods get their own symbols *and* their own references
                _visit(body, src, file, cname, symbols, references)


def _calls_in(node: Node, file: str, from_symbol: str) -> list[Reference]:
    """Every call site in this subtree, positioned on the name being called."""
    out: list[Reference] = []
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type == "call":
            name_node = _call_name_node(n)
            if name_node is not None:
                out.append(Reference(
                    name=name_node.text.decode(),
                    file=file,
                    line=name_node.start_point[0] + 1,  # Jedi lines are 1-indexed
                    col=name_node.start_point[1],       # Jedi columns are 0-indexed
                    from_symbol=from_symbol,
                ))
        stack.extend(n.children)
    return out


def _call_name_node(call_node: Node) -> Node | None:
    """The identifier to point Jedi at: `foo(...)` -> foo, `obj.bar(...)` -> bar."""
    fn = call_node.child_by_field_name("function")
    if fn is None:
        return None
    if fn.type == "identifier":
        return fn
    if fn.type == "attribute":
        return fn.child_by_field_name("attribute")
    return None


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

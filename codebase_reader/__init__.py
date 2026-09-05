"""Codebase Reader — a code-aware RAG tool (Phase 0-1).

Point it at a Python repo and ask what a function does. This package is the
foundation: it parses code with tree-sitter, chunks it on AST boundaries,
embeds the chunks, stores them in Qdrant, and answers questions with an LLM.

Phase 2 (the dependency graph) slots in on top of this without rewrites.
"""

__version__ = "0.1.0"

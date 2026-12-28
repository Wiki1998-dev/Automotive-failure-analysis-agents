"""
Knowledge MCP Server.

Exposes RAG search as MCP tools that agents can call:
  - search_internal_docs
  - find_similar_incidents
  - search_requirements
"""

import threading

from fastmcp import FastMCP
from rag.adapter import KnowledgeAdapter

mcp = FastMCP("knowledge-server")
app = mcp.http_app()  # ASGI app: uvicorn mcp_servers.knowledge_server:app

_adapter: KnowledgeAdapter | None = None
_adapter_lock = threading.Lock()


def set_adapter(adapter: KnowledgeAdapter):
    """Inject the KnowledgeAdapter at startup."""
    global _adapter
    _adapter = adapter


def _require_adapter() -> KnowledgeAdapter:
    """Return the injected adapter, or build it when running standalone."""
    global _adapter
    with _adapter_lock:
        if _adapter is None:
            from rag.setup import build_knowledge_adapter
            _adapter = build_knowledge_adapter()
        return _adapter


def _search(query: str, top_k: int, category: str | None = None) -> list[dict]:
    results = _require_adapter().search(query=query, top_k=top_k, category=category)
    return [
        {"text": r.text, "source": r.source, "score": r.score, "metadata": r.metadata}
        for r in results
    ]


@mcp.tool()
def search_internal_docs(query: str, top_k: int = 5) -> list[dict]:
    """Search all internal documents for relevant evidence."""
    return _search(query, top_k)


@mcp.tool()
def find_similar_incidents(query: str, top_k: int = 5) -> list[dict]:
    """Search specifically for similar incident reports."""
    return _search(query, top_k, category="incidents")


@mcp.tool()
def search_requirements(query: str, top_k: int = 5) -> list[dict]:
    """Search specifically for relevant requirements."""
    return _search(query, top_k, category="requirements")

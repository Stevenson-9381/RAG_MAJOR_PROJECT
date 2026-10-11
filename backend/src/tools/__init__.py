"""
backend/src/tools — Reusable document tool layer for agent and MCP server.
"""

from src.tools.schemas import (
    DocInfo,
    GetDocumentInput,
    GetDocumentOutput,
    ListDocsOutput,
    SearchHit,
    SearchInput,
    SearchOutput,
    SummarizeInput,
    SummarizeOutput,
)
from src.tools.service import (
    DocumentNotFound,
    EmptyLibrary,
    get_document,
    list_docs,
    search_docs,
    summarize_doc,
)

__all__ = [
    "SearchInput",
    "SearchHit",
    "SearchOutput",
    "DocInfo",
    "ListDocsOutput",
    "GetDocumentInput",
    "GetDocumentOutput",
    "SummarizeInput",
    "SummarizeOutput",
    "search_docs",
    "list_docs",
    "get_document",
    "summarize_doc",
    "DocumentNotFound",
    "EmptyLibrary",
]

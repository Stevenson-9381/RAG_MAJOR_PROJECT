from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


def validate_filename(v: str) -> str:
    """Validate filename: reject '/', '\\', '..', and empty strings."""
    if not isinstance(v, str) or not v or not v.strip():
        raise ValueError("Filename cannot be empty")
    if "/" in v or "\\" in v or ".." in v:
        raise ValueError("Filename cannot contain '/', '\\', or '..'")
    return v


# ─── Search Schemas ──────────────────────────────────────────────────────────

class SearchInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)


class SearchHit(BaseModel):
    filename: str
    page: int
    score: float
    text: str
    chunk_index: int

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)


class SearchOutput(BaseModel):
    hits: List[SearchHit] = Field(default_factory=list)
    blocked_by_gate: bool = False


# ─── Document Listing Schemas ────────────────────────────────────────────────

class DocInfo(BaseModel):
    filename: str
    pages: int
    chunks: int
    size_kb: float
    uploaded_at: str

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)


class ListDocsOutput(BaseModel):
    documents: List[DocInfo] = Field(default_factory=list)
    total: int


# ─── Document Retrieval Schemas ──────────────────────────────────────────────

class GetDocumentInput(BaseModel):
    filename: str
    page: Optional[int] = None
    max_chars: int = Field(default=6000, le=20000)

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)


class GetDocumentOutput(BaseModel):
    filename: str
    page: Optional[int] = None
    text: str
    truncated: bool

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)


# ─── Summarization Schemas ───────────────────────────────────────────────────

class SummarizeInput(BaseModel):
    filename: str

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)


class SummarizeOutput(BaseModel):
    filename: str
    summary: str
    chunks_used: int

    @field_validator("filename")
    @classmethod
    def check_filename(cls, v: str) -> str:
        return validate_filename(v)

"""Pydantic v2 models for PolicyLens V2."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryState(str, Enum):
    """Grounded decision states for PolicyLens V2."""

    SUPPORTED = "SUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    AMBIGUOUS_QUESTION = "AMBIGUOUS_QUESTION"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"


class PolicyClause(BaseModel):
    """Fictional policy clause record from policies.json."""

    clause_id: str
    policy_title: str
    version: str
    effective_date: str
    category: str
    status: str = "active"
    text: str


class ExtractedNumber(BaseModel):
    """Structured numerical extraction using Decimal-safe string/numeric fields."""

    raw: str
    value: str
    unit: str
    normalized_value: str


class CitationInfo(BaseModel):
    """Verifiable source clause citation."""

    clause_id: str
    policy_title: str
    version: str
    effective_date: str
    status: str
    supporting_sentence: str


class PolicyQueryResult(BaseModel):
    """Structured response from PolicyLens V2."""

    query_id: str = "Q"
    question: str
    state: QueryState
    answered: bool
    answer_text: str = ""
    decline_reason: str = ""
    clarification_prompt: str = ""
    citation: CitationInfo | None = None
    conflicting_clauses: list[CitationInfo] = Field(default_factory=list)
    preserved_numbers: list[ExtractedNumber] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0)
    margin: float = Field(default=0.0, ge=0.0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float = Field(default=0.0, ge=0.0)
    debug_info: dict[str, Any] = Field(default_factory=dict)

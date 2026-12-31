"""Pydantic v2 schemas for PolicyLens V3."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QueryState(str, Enum):
    """Grounded decision states for PolicyLens V3."""

    SUPPORTED = "SUPPORTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    AMBIGUOUS_QUESTION = "AMBIGUOUS_QUESTION"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"


class PolicyClause(BaseModel):
    """Fictional policy clause record."""

    clause_id: str
    policy_title: str
    version: str
    effective_date: str
    category: str
    status: str = "active"
    text: str


class FinancialQuantity(BaseModel):
    """Structured Decimal-safe financial/numerical quantity."""

    raw: str
    decimal_value: str
    quantity_type: str  # currency, percent, percentage_points, ratio, duration, ordinal, age, count, score, range, other
    unit: str  # INR, USD, percent, percentage_points, x, days, months, years, ordinal, unitless
    currency: str | None = None
    scale: str = "1"  # 1, 1000, 100000, 10000000
    normalized_value: str
    operator: str | None = None  # min, max, exact, range_low, range_high, approx, None
    start_pos: int = 0
    end_pos: int = 0
    attribute: str | None = None


class CitationInfo(BaseModel):
    """Verifiable source clause citation."""

    clause_id: str
    policy_title: str
    version: str
    effective_date: str
    status: str
    supporting_sentence: str


class CitationValidationResult(BaseModel):
    """Independent structural + semantic validation result for a CitationInfo."""

    clause_id_exists: bool
    title_matches: bool
    version_matches: bool
    effective_date_matches: bool
    status_matches: bool
    supporting_sentence_exists: bool
    numerical_claims_match: bool
    requested_attribute_covered: bool
    no_incompatible_policy_mixing: bool
    structural_valid: bool
    semantic_sufficient: bool
    reasons: list[str] = Field(default_factory=list)


class PolicyQueryResult(BaseModel):
    """Structured response from PolicyLens V3."""

    query_id: str = "Q"
    question: str
    state: QueryState
    answered: bool
    answer_text: str = ""
    decline_reason: str = ""
    clarification_prompt: str = ""
    citation: CitationInfo | None = None
    citation_validation: CitationValidationResult | None = None
    conflicting_clauses: list[CitationInfo] = Field(default_factory=list)
    preserved_numbers: list[FinancialQuantity] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0)
    margin: float = Field(default=0.0, ge=0.0)
    retrieval_latency_ms: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float = Field(default=0.0, ge=0.0)
    debug_info: dict[str, Any] = Field(default_factory=dict)

"""Pydantic v2 schemas for PolicyLens policy clauses, query results, and evaluation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class UncertaintyState(str, Enum):
    """Confidence and abstention state for a retrieval response."""

    SUPPORTED = "supported"
    UNCERTAIN_ABSTAINED = "uncertain_abstained"
    UNSUPPORTED_ABSTAINED = "unsupported_abstained"


class PolicyClause(BaseModel):
    """Synthetic lending policy clause with version metadata."""

    clause_id: str = Field(..., min_length=1)
    section_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    effective_date: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)


class QueryItem(BaseModel):
    """Evaluation query with expected support status and target clause."""

    query_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    expected_supported: bool
    expected_clause_id: str | None = None
    expected_numbers: list[str] = Field(default_factory=list)


class QueryResult(BaseModel):
    """Structured output returned by any PolicyLens baseline or retriever."""

    query_id: str
    question: str
    answered: bool
    uncertainty_state: UncertaintyState
    predicted_clause_id: str | None = None
    clause_version: str | None = None
    score: float = Field(..., ge=0.0)
    margin: float = Field(..., ge=0.0)
    answer_text: str = ""
    preserved_numbers: list[str] = Field(default_factory=list)
    citation: str | None = None
    latency_ms: float = Field(..., ge=0.0)


class SystemMetrics(BaseModel):
    """Raw counts and percentages for one evaluated system on one dataset split."""

    system_name: str
    total_queries: int
    supported_queries: int
    unsupported_queries: int
    retrieval_accuracy_count: int
    retrieval_accuracy_pct: float
    citation_correct_count: int
    citation_correct_pct: float
    unsupported_answer_count: int
    unsupported_answer_rate_pct: float
    appropriate_decline_count: int
    appropriate_decline_rate_pct: float
    incorrect_decline_count: int
    incorrect_decline_rate_pct: float
    median_inference_latency_ms: float
    end_to_end_latency_ms: float


class EvaluationReport(BaseModel):
    """Complete evaluation report for a dataset split."""

    dataset_name: str
    results: dict[str, SystemMetrics]

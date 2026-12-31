"""Improved BM25 lexical baseline without contextual polarity/attribute abstention."""

from __future__ import annotations

import time
from typing import Any

from backend.models import CitationInfo, PolicyClause
from backend.retriever import PolicyLensV3Retriever


class ImprovedBm25Baseline:
    """BM25 + TF-IDF lexical retriever with simple score thresholding."""

    name = "Improved_BM25"

    def __init__(self, clauses: list[PolicyClause], threshold: float = 0.23) -> None:
        self._inner = PolicyLensV3Retriever(clauses, min_calibrated_score=threshold)
        self.threshold = threshold

    def query(self, question: str, query_id: str = "Q") -> dict[str, Any]:
        t0 = time.perf_counter()
        ranked = self._inner._score_candidates(question)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        idx, score = ranked[0]
        clause = self._inner.clauses[idx]
        ans = score >= self.threshold
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "answered": ans,
            "state": "SUPPORTED" if ans else "INSUFFICIENT_EVIDENCE",
            "clause_id": clause.clause_id if ans else None,
            "answer_text": clause.text if ans else "",
            "citation": (
                CitationInfo(
                    clause_id=clause.clause_id,
                    policy_title=clause.policy_title,
                    version=clause.version,
                    effective_date=clause.effective_date,
                    status=clause.status,
                    supporting_sentence=clause.text,
                )
                if ans
                else None
            ),
            "retrieval_ms": ret_ms,
            "e2e_ms": e2e_ms,
        }

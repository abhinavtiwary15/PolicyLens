"""PolicyLensRetriever: Hybrid TF-IDF + lexical/numeric overlap with margin abstention."""

from __future__ import annotations

import time

from .baselines import (
    TfidfIndex,
    extract_numeric_tokens,
    format_citation,
    tokenize,
)
from .models import PolicyClause, QueryResult, UncertaintyState


class PolicyLensRetriever:
    """Grounded policy retriever combining TF-IDF, lexical/numeric overlap, and margin gating."""

    name = "PolicyLensRetriever"

    def __init__(
        self,
        clauses: list[PolicyClause],
        *,
        min_score: float = 0.28,
        strong_score: float = 0.42,
        min_margin: float = 0.04,
    ) -> None:
        self.clauses = clauses
        self.index = TfidfIndex(clauses)
        self.min_score = min_score
        self.strong_score = strong_score
        self.min_margin = min_margin

        self._clause_tokens = [
            set(tokenize(f"{c.section_title} {c.category} {c.text}")) for c in clauses
        ]
        self._corpus_vocab: set[str] = set().union(*self._clause_tokens)
        self._clause_numbers = [
            set(extract_numeric_tokens(f"{c.section_title} {c.text}")) for c in clauses
        ]

    def _hybrid_rank(self, question: str) -> list[tuple[int, float]]:
        tfidf_scores = dict(self.index.score_all(question))
        q_tokens = set(tokenize(question))
        q_numbers = set(extract_numeric_tokens(question))
        oov_ratio = (len(q_tokens - self._corpus_vocab) / len(q_tokens)) if q_tokens else 0.0

        combined: list[tuple[int, float]] = []
        for idx in range(len(self.clauses)):
            cos_sim = tfidf_scores.get(idx, 0.0)
            c_tokens = self._clause_tokens[idx]
            lex_cov = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0

            if q_numbers:
                num_overlap = len(q_numbers & self._clause_numbers[idx]) / len(q_numbers)
            else:
                num_overlap = 0.0

            raw_score = (0.55 * cos_sim) + (0.35 * lex_cov) + (0.10 * num_overlap) - (0.35 * oov_ratio)
            combined.append((idx, max(0.0, raw_score)))

        combined.sort(key=lambda item: item[1], reverse=True)
        return combined

    def query(self, question: str, query_id: str = "Q") -> QueryResult:
        """Retrieve a grounded policy clause or abstain when evidence is insufficient/ambiguous."""
        t0 = time.perf_counter()
        ranked = self._hybrid_rank(question)
        top_idx, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        clause = self.clauses[top_idx]

        if top_score < self.min_score:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return QueryResult(
                query_id=query_id,
                question=question,
                answered=False,
                uncertainty_state=UncertaintyState.UNSUPPORTED_ABSTAINED,
                predicted_clause_id=None,
                clause_version=None,
                score=round(top_score, 4),
                margin=round(margin, 4),
                answer_text="",
                preserved_numbers=[],
                citation=None,
                latency_ms=round(latency_ms, 4),
            )

        if top_score < self.strong_score and margin < self.min_margin:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return QueryResult(
                query_id=query_id,
                question=question,
                answered=False,
                uncertainty_state=UncertaintyState.UNCERTAIN_ABSTAINED,
                predicted_clause_id=None,
                clause_version=None,
                score=round(top_score, 4),
                margin=round(margin, 4),
                answer_text="",
                preserved_numbers=[],
                citation=None,
                latency_ms=round(latency_ms, 4),
            )

        citation = format_citation(clause)
        preserved = extract_numeric_tokens(clause.text)
        answer_text = f"{clause.text} {citation}"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return QueryResult(
            query_id=query_id,
            question=question,
            answered=True,
            uncertainty_state=UncertaintyState.SUPPORTED,
            predicted_clause_id=clause.clause_id,
            clause_version=clause.version,
            score=round(top_score, 4),
            margin=round(margin, 4),
            answer_text=answer_text,
            preserved_numbers=preserved,
            citation=citation,
            latency_ms=round(latency_ms, 4),
        )

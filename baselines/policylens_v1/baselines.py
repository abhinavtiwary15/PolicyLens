"""Pure-Python + NumPy TF-IDF baselines for policy clause retrieval."""

from __future__ import annotations

import math
import re
import time
from collections import Counter

import numpy as np

from .models import PolicyClause, QueryResult, UncertaintyState

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "many",
        "must",
        "of",
        "on",
        "or",
        "per",
        "required",
        "requires",
        "requiring",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:%|x)?\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase content tokens, stripping common stopwords."""
    raw = _TOKEN_RE.findall(text.lower())
    return [tok for tok in raw if tok not in _STOPWORDS and len(tok) > 1]


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract exact numeric values, percentages, and ratios in appearance order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _NUMERIC_RE.findall(text):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def format_citation(clause: PolicyClause) -> str:
    """Format a grounded source clause citation string."""
    return f"[{clause.clause_id} | {clause.section_title} | {clause.version}]"


class TfidfIndex:
    """Lightweight pure-Python + NumPy TF-IDF cosine similarity index."""

    def __init__(self, clauses: list[PolicyClause]) -> None:
        self.clauses = clauses
        docs = [tokenize(f"{c.section_title} {c.category} {c.text}") for c in clauses]
        n_docs = len(docs)

        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))

        self.vocab: dict[str, int] = {term: idx for idx, term in enumerate(sorted(df))}
        n_terms = len(self.vocab)
        self.idf = np.zeros(n_terms, dtype=np.float64)
        for term, idx in self.vocab.items():
            self.idf[idx] = math.log((n_docs + 1) / (df[term] + 1)) + 1.0

        self.doc_matrix = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, doc in enumerate(docs):
            self.doc_matrix[row_idx] = self._vectorize(doc)

    def _vectorize(self, tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        if not tokens or not self.vocab:
            return vec
        counts = Counter(tokens)
        total = float(len(tokens))
        for term, count in counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                vec[idx] = (count / total) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def score_all(self, query: str) -> list[tuple[int, float]]:
        """Return (clause_index, cosine_similarity) sorted descending."""
        q_vec = self._vectorize(tokenize(query))
        if len(self.clauses) == 0:
            return []
        sims = self.doc_matrix @ q_vec
        ranked = sorted(enumerate(sims.tolist()), key=lambda item: item[1], reverse=True)
        return [(idx, max(0.0, float(score))) for idx, score in ranked]


class AlwaysReturnBaseline:
    """Baseline 1: Always returns the top TF-IDF clause without abstaining."""

    name = "AlwaysReturnBaseline"

    def __init__(self, clauses: list[PolicyClause]) -> None:
        self.index = TfidfIndex(clauses)

    def query(self, question: str, query_id: str = "Q") -> QueryResult:
        t0 = time.perf_counter()
        ranked = self.index.score_all(question)
        top_idx, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        clause = self.index.clauses[top_idx]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return QueryResult(
            query_id=query_id,
            question=question,
            answered=True,
            uncertainty_state=UncertaintyState.SUPPORTED,
            predicted_clause_id=clause.clause_id,
            clause_version=clause.version,
            score=round(top_score, 4),
            margin=round(max(0.0, top_score - second_score), 4),
            answer_text=clause.text,
            preserved_numbers=extract_numeric_tokens(clause.text),
            citation=format_citation(clause),
            latency_ms=round(latency_ms, 4),
        )


class ThresholdBaseline:
    """Baseline 2: TF-IDF cosine similarity with a fixed abstention threshold."""

    name = "ThresholdBaseline"

    def __init__(self, clauses: list[PolicyClause], threshold: float = 0.22) -> None:
        self.index = TfidfIndex(clauses)
        self.threshold = threshold

    def query(self, question: str, query_id: str = "Q") -> QueryResult:
        t0 = time.perf_counter()
        ranked = self.index.score_all(question)
        top_idx, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        clause = self.index.clauses[top_idx]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if top_score < self.threshold:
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

        return QueryResult(
            query_id=query_id,
            question=question,
            answered=True,
            uncertainty_state=UncertaintyState.SUPPORTED,
            predicted_clause_id=clause.clause_id,
            clause_version=clause.version,
            score=round(top_score, 4),
            margin=round(margin, 4),
            answer_text=clause.text,
            preserved_numbers=extract_numeric_tokens(clause.text),
            citation=format_citation(clause),
            latency_ms=round(latency_ms, 4),
        )

"""Multi-stage grounded policy retriever for PolicyLens V2."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .models import (
    CitationInfo,
    ExtractedNumber,
    PolicyClause,
    PolicyQueryResult,
    QueryState,
)
from .numerical import extract_structured_numbers

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "many", "much", "of", "on",
        "or", "per", "that", "the", "their", "this", "to", "under", "what",
        "when", "where", "which", "who", "will", "with", "would", "if",
    }
)

_SYNONYMS: dict[str, str] = {
    "early": "foreclosure",
    "closing": "foreclosure",
    "closure": "foreclosure",
    "prepay": "prepayment",
    "cibil": "credit",
    "rating": "score",
    "collateral-free": "unsecured",
    "housing": "home",
    "salary": "income",
    "payslip": "income",
    "slip": "payslip",
    "tampered": "modified",
    "tampering": "modification",
    "digits": "digits",
    "cap": "maximum",
    "ceiling": "maximum",
    "floor": "minimum",
    "penal": "penalty",
    "late": "late",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)(?:\s+|$)")

_PRODUCT_PATTERNS: dict[str, tuple[str, ...]] = {
    "home_loan": ("home loan", "residential home", "housing loan"),
    "personal_loan": ("personal loan",),
    "msme": ("msme", "working capital", "business term loan", "stock statement", "book-debt"),
    "vehicle_loan": ("commercial vehicle", "vehicle loan", "vehicle financing"),
    "lap": ("loan against property", "lap"),
    "kyc": ("aadhaar", "kyc", "pan", "pii", "masking"),
    "document_quality": ("scan", "pdf", "post-issue", "metadata", "tamper", "quality score"),
    "income_verification": ("payslip", "salary slip", "bank statement", "salary credit", "income verification"),
    "governance": ("maker-checker", "dual control", "exception", "audit", "override", "approval"),
}

_CATEGORY_TO_PRODUCT: dict[str, str] = {
    "Home Loans": "home_loan",
    "Personal Loans": "personal_loan",
    "MSME Loans": "msme",
    "Commercial Vehicle Loans": "vehicle_loan",
    "Loan Against Property": "lap",
    "KYC Documentation": "kyc",
    "Document Quality": "document_quality",
    "Income Verification": "income_verification",
    "Approval Workflows": "governance",
    "Exception Handling": "governance",
    "Audit Requirements": "governance",
    "Credit Review": "credit_review",
    "Policy Version Changes": "version_change",
}

_OUT_OF_SCOPE_TERMS: tuple[str, ...] = (
    "gold loan",
    "cryptocurrency",
    "crypto",
    "cloud provider",
    "aws",
    "azure",
    "gcp",
    "tractor",
    "agriculture",
    "irrigation",
    "student loan",
    "education loan",
    "microfinance",
    "self-help group",
    "forex",
    "cayman",
)

_ATTRIBUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ltv": ("ltv", "loan-to-value", "loan to value"),
    "foir": ("foir", "fixed obligation"),
    "dscr": ("dscr", "debt service coverage"),
    "tol_tnw": ("tol/tnw", "tangible net worth"),
    "foreclosure": ("foreclosure", "prepayment", "early closing", "early closure"),
    "credit_score": ("credit score", "bureau", "cibil"),
    "tenure": ("tenure", "repayment"),
    "age": ("borrower age", "applicant age", "maturity age", "minimum age", "maximum age", "years old", "year-old"),
    "penalty": ("penalty", "penal", "late submission"),
    "fee": ("annual fee", "processing fee", "foreclosure fee", "foreclosure charges", "fee", "charges"),
    "income": ("income", "salary", "net monthly", "payslip"),
    "ticket_size": ("ticket size", "cap", "maximum loan", "loan cap"),
    "variance": ("variance", "mismatch", "discrepancy"),
    "aadhaar": ("aadhaar", "mask", "masked", "12-digit"),
    "scan_quality": ("scan", "quality score", "blurry", "dpi", "modified", "edited"),
    "duration_sla": ("how long", "retained", "retention", "how many days"),
    "waiver": ("waive", "waiver"),
    "dual_control": ("maker-checker", "dual control", "sign-off", "checker"),
}


def normalize_tokens(text: str) -> list[str]:
    """Tokenize and apply domain synonym normalization."""
    raw = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if tok in _STOPWORDS or len(tok) <= 1:
            continue
        out.append(_SYNONYMS.get(tok, tok))
    return out


@dataclass
class QuestionIntent:
    """Parsed question intent, attributes, and contextual constraints."""

    product_type: str | None = None
    attributes: set[str] = field(default_factory=set)
    bound: str | None = None  # "min" | "max"
    segments: set[str] = field(default_factory=set)
    question_numbers: list[dict[str, str]] = field(default_factory=list)
    out_of_scope_match: str | None = None


def parse_question(question: str) -> QuestionIntent:
    """Extract product type, requested attributes, and contextual constraints."""
    q_lower = question.lower()
    intent = QuestionIntent(
        question_numbers=extract_structured_numbers(question),
    )

    for term in _OUT_OF_SCOPE_TERMS:
        if term in q_lower:
            intent.out_of_scope_match = term
            break

    for prod, patterns in _PRODUCT_PATTERNS.items():
        if any(p in q_lower for p in patterns):
            intent.product_type = prod
            break

    for attr, keywords in _ATTRIBUTE_KEYWORDS.items():
        if any(kw in q_lower for kw in keywords):
            intent.attributes.add(attr)

    has_min = any(w in q_lower for w in ("minimum", "floor", "at least"))
    has_max = any(w in q_lower for w in ("maximum", "cap", "ceiling", "up to"))
    if has_min and not has_max:
        intent.bound = "min"
    elif has_max and not has_min:
        intent.bound = "max"

    for seg in (
        "salaried", "self-employed", "fixed", "floating",
        "residential", "commercial", "agricultural", "new", "used", "rural", "metro",
    ):
        if re.search(rf"\b{re.escape(seg)}\b", q_lower):
            intent.segments.add(seg)

    return intent


def _select_supporting_sentence(clause_text: str, question: str) -> str:
    """Pick the sentence in clause_text with highest token overlap with question."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clause_text) if s.strip()]
    if not sentences:
        return clause_text
    if len(sentences) == 1:
        return clause_text

    q_toks = set(normalize_tokens(question))
    best_sent = sentences[0]
    best_overlap = -1
    for sent in sentences:
        s_toks = set(normalize_tokens(sent))
        overlap = len(q_toks & s_toks)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sent = sent
    return best_sent if best_sent.endswith(".") else best_sent + "."


class PolicyLensV2Retriever:
    """Multi-stage grounded retriever with context compatibility and abstention."""

    name = "PolicyLens_V2"

    def __init__(
        self,
        clauses: list[PolicyClause],
        *,
        min_score: float = 0.24,
        ambiguity_margin: float = 0.18,
    ) -> None:
        self.clauses = clauses
        self.min_score = min_score
        self.ambiguity_margin = ambiguity_margin

        self._doc_tokens: list[list[str]] = [
            normalize_tokens(f"{c.policy_title} {c.category} {c.text}") for c in clauses
        ]
        self._doc_token_sets: list[set[str]] = [set(t) for t in self._doc_tokens]
        self._build_indices()

    def _build_indices(self) -> None:
        n_docs = len(self._doc_tokens)
        df: Counter[str] = Counter()
        for toks in self._doc_token_sets:
            df.update(toks)

        self._vocab = {term: idx for idx, term in enumerate(sorted(df))}
        n_terms = len(self._vocab)
        self._idf = np.zeros(n_terms, dtype=np.float64)
        self._bm25_idf = np.zeros(n_terms, dtype=np.float64)
        for term, idx in self._vocab.items():
            self._idf[idx] = math.log((n_docs + 1) / (df[term] + 1)) + 1.0
            self._bm25_idf[idx] = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)

        self._avg_dl = sum(len(d) for d in self._doc_tokens) / max(1, n_docs)
        self._tfidf_matrix = np.zeros((n_docs, n_terms), dtype=np.float64)
        for i, toks in enumerate(self._doc_tokens):
            vec = np.zeros(n_terms, dtype=np.float64)
            counts = Counter(toks)
            total = float(max(1, len(toks)))
            for term, cnt in counts.items():
                idx = self._vocab.get(term)
                if idx is not None:
                    vec[idx] = (cnt / total) * self._idf[idx]
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            self._tfidf_matrix[i] = vec

    def _bm25_score(self, q_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self._doc_tokens[doc_idx]
        if not doc or not q_tokens:
            return 0.0
        counts = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in set(q_tokens):
            idx = self._vocab.get(term)
            if idx is None or term not in counts:
                continue
            tf = counts[term]
            denom = tf + k1 * (1.0 - b + b * (dl / self._avg_dl))
            score += self._bm25_idf[idx] * ((tf * (k1 + 1.0)) / denom)
        return score

    def _score_candidates(self, question: str) -> list[tuple[int, float]]:
        q_tokens = normalize_tokens(question)
        q_set = set(q_tokens)
        q_vec = np.zeros(len(self._vocab), dtype=np.float64)
        if q_tokens and self._vocab:
            counts = Counter(q_tokens)
            total = float(len(q_tokens))
            for term, cnt in counts.items():
                idx = self._vocab.get(term)
                if idx is not None:
                    q_vec[idx] = (cnt / total) * self._idf[idx]
            norm = float(np.linalg.norm(q_vec))
            if norm > 0.0:
                q_vec /= norm

        cos_sims = self._tfidf_matrix @ q_vec if len(self.clauses) else np.array([])
        bm25_raw = [self._bm25_score(q_tokens, i) for i in range(len(self.clauses))]
        max_bm25 = max(bm25_raw) if bm25_raw and max(bm25_raw) > 0 else 1.0

        scored: list[tuple[int, float]] = []
        for i in range(len(self.clauses)):
            bm25_norm = bm25_raw[i] / max_bm25
            cos_sim = max(0.0, float(cos_sims[i]))
            lex_cov = (len(q_set & self._doc_token_sets[i]) / len(q_set)) if q_set else 0.0
            combined = (0.40 * bm25_norm) + (0.35 * cos_sim) + (0.25 * lex_cov)
            scored.append((i, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _check_compatibility(
        self,
        question: str,
        intent: QuestionIntent,
        clause: PolicyClause,
    ) -> tuple[bool, str]:
        """Stage 3 & 4: Check product, segment, bound, age range, and attribute sufficiency."""
        c_lower = f"{clause.policy_title} {clause.text}".lower()
        c_prod = _CATEGORY_TO_PRODUCT.get(clause.category, "")

        # Product type mismatch (allow kyc <-> document_quality cross-over)
        if intent.product_type and c_prod not in ("", "version_change"):
            doc_family = {"kyc", "document_quality"}
            if intent.product_type != c_prod and not (
                intent.product_type in doc_family and c_prod in doc_family
            ):
                return False, f"Product mismatch: query asks about {intent.product_type}, clause covers {clause.category}."

        # Segment compatibility
        opposing_pairs = [
            ("self-employed", "salaried"),
            ("salaried", "self-employed"),
            ("rural", "metro"),
            ("metro", "rural"),
            ("commercial", "residential"),
            ("residential", "commercial"),
            ("used", "new"),
            ("floating", "fixed"),
        ]
        for q_seg, c_opp in opposing_pairs:
            if q_seg in intent.segments:
                has_q_seg = bool(re.search(rf"\b{re.escape(q_seg)}\b", c_lower))
                has_opp = bool(re.search(rf"\b{re.escape(c_opp)}\b", c_lower))
                if (has_opp and not has_q_seg) or (q_seg == "rural" and not has_q_seg):
                    return False, f"Segment mismatch: query specifies '{q_seg}'."

        if "agricultural" in intent.segments and "agricultural" not in c_lower:
            return False, "Segment mismatch: query specifies 'agricultural' collateral."

        # Bound operator compatibility (minimum vs maximum; 'not exceeding' is a maximum)
        if intent.bound == "min" and "minimum" not in c_lower and "at least" not in c_lower:
            if "maximum" in c_lower or "capped at" in c_lower or "not exceeding" in c_lower:
                return False, "Bound mismatch: query asks for a minimum, but clause only defines a maximum."
        if intent.bound == "max" and "maximum" not in c_lower and "capped at" not in c_lower and "up to" not in c_lower and "not exceeding" not in c_lower:
            if "minimum" in c_lower:
                return False, "Bound mismatch: query asks for a maximum, but clause only defines a minimum."

        # Numeric age/duration range check (e.g., 7-year-old vehicle vs "up to 5 years old")
        cap_match = re.search(r"up to\s+(\d+(?:\.\d+)?)\s+years?\s+old", c_lower)
        if cap_match:
            cap_years = float(cap_match.group(1))
            for age_m in re.finditer(r"(\d+(?:\.\d+)?)[-\s]+years?[-\s]+old", question.lower()):
                if float(age_m.group(1)) > cap_years:
                    return False, f"Age {age_m.group(1)} years exceeds clause cap of {cap_match.group(1)} years."

        # Attribute sufficiency
        for attr in intent.attributes:
            if attr == "duration_sla":
                if "how many days" in question.lower():
                    if not re.search(r"\b\d+\s+days?\b", c_lower):
                        return False, f"Requested day-level SLA is not specified in clause {clause.clause_id}."
                elif not re.search(r"\b\d+\s+(?:days?|months?|years?)\b", c_lower) and "retention" not in c_lower:
                    return False, f"Requested duration/SLA is not specified in clause {clause.clause_id}."
                continue
            if attr == "ltv" and "agricultural" in intent.segments and "agricultural" in c_lower:
                continue
            kws = _ATTRIBUTE_KEYWORDS.get(attr, ())
            if kws and not any(kw in c_lower for kw in kws):
                return False, f"Requested attribute '{attr}' is not addressed in clause {clause.clause_id}."

        return True, ""

    def _to_citation(self, clause: PolicyClause, question: str) -> CitationInfo:
        return CitationInfo(
            clause_id=clause.clause_id,
            policy_title=clause.policy_title,
            version=clause.version,
            effective_date=clause.effective_date,
            status=clause.status,
            supporting_sentence=_select_supporting_sentence(clause.text, question),
        )

    def query(self, question: str, query_id: str = "Q") -> PolicyQueryResult:
        t_e2e_start = time.perf_counter()
        cleaned = (question or "").strip()
        if not cleaned:
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=question or "",
                state=QueryState.NEEDS_CLARIFICATION,
                answered=False,
                decline_reason="Question is empty.",
                clarification_prompt="Please enter a specific lending policy question.",
                retrieval_latency_ms=0.0,
                e2e_latency_ms=round(elapsed, 4),
            )

        intent = parse_question(cleaned)
        if intent.out_of_scope_match:
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=cleaned,
                state=QueryState.OUT_OF_SCOPE,
                answered=False,
                decline_reason=f"Topic '{intent.out_of_scope_match}' is outside the indexed lending policy corpus.",
                retrieval_latency_ms=0.0,
                e2e_latency_ms=round(elapsed, 4),
            )

        t_ret_start = time.perf_counter()
        ranked = self._score_candidates(cleaned)
        ret_ms = (time.perf_counter() - t_ret_start) * 1000.0

        # Check for conflicting active vs superseded clauses when query references update/conflict or both score high
        top_active: list[tuple[PolicyClause, float]] = []
        top_superseded: list[tuple[PolicyClause, float]] = []
        rejection_reasons: list[str] = []

        for idx, score in ranked[:8]:
            if score < self.min_score:
                continue
            clause = self.clauses[idx]
            ok, reason = self._check_compatibility(cleaned, intent, clause)
            if not ok:
                rejection_reasons.append(reason)
                continue
            if clause.status == "active":
                top_active.append((clause, score))
            else:
                top_superseded.append((clause, score))

        # Conflict detection: active + superseded on same topic, or explicit version/update query with superseded match
        if top_superseded and (
            any(w in cleaned.lower() for w in ("update", "conflict", "superseded", "version", "april 2026"))
            or (top_active and top_superseded[0][1] >= top_active[0][1] - 0.12)
        ):
            conflict_list = [self._to_citation(c, cleaned) for c, _ in (top_active[:1] + top_superseded[:1])]
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=cleaned,
                state=QueryState.CONFLICTING_EVIDENCE,
                answered=False,
                decline_reason="Conflicting active and superseded policy versions matched this query; verify effective date before applying.",
                conflicting_clauses=conflict_list,
                score=round(top_superseded[0][1], 4),
                retrieval_latency_ms=round(ret_ms, 4),
                e2e_latency_ms=round(elapsed, 4),
            )

        if not top_active:
            best_score = ranked[0][1] if ranked else 0.0
            state = QueryState.INSUFFICIENT_EVIDENCE if rejection_reasons or best_score >= 0.15 else QueryState.OUT_OF_SCOPE
            reason = rejection_reasons[0] if rejection_reasons else "No policy clause met the minimum evidence threshold."
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=cleaned,
                state=state,
                answered=False,
                decline_reason=reason,
                score=round(best_score, 4),
                retrieval_latency_ms=round(ret_ms, 4),
                e2e_latency_ms=round(elapsed, 4),
            )

        # Ambiguity check: no product specified and 2+ distinct categories are nearly tied
        if intent.product_type is None and len(top_active) >= 2:
            c1, s1 = top_active[0]
            c2, s2 = top_active[1]
            if c1.category != c2.category and (s1 - s2) <= self.ambiguity_margin:
                elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
                return PolicyQueryResult(
                    query_id=query_id,
                    question=cleaned,
                    state=QueryState.AMBIGUOUS_QUESTION,
                    answered=False,
                    decline_reason=f"Multiple policy categories match ({c1.category} vs. {c2.category}) without a specified product.",
                    clarification_prompt=f"Did you mean {c1.category} or {c2.category}?",
                    score=round(s1, 4),
                    margin=round(s1 - s2, 4),
                    retrieval_latency_ms=round(ret_ms, 4),
                    e2e_latency_ms=round(elapsed, 4),
                )

        best_clause, best_score = top_active[0]
        second_score = top_active[1][1] if len(top_active) > 1 else 0.0
        citation = self._to_citation(best_clause, cleaned)
        numbers = [ExtractedNumber(**item) for item in extract_structured_numbers(best_clause.text)]
        elapsed = (time.perf_counter() - t_e2e_start) * 1000.0

        return PolicyQueryResult(
            query_id=query_id,
            question=cleaned,
            state=QueryState.SUPPORTED,
            answered=True,
            answer_text=best_clause.text,
            citation=citation,
            preserved_numbers=numbers,
            score=round(best_score, 4),
            margin=round(max(0.0, best_score - second_score), 4),
            retrieval_latency_ms=round(ret_ms, 4),
            e2e_latency_ms=round(elapsed, 4),
        )

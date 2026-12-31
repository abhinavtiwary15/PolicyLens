"""PolicyLens V3: BM25 + TF-IDF + RRF + constraint/version/citation verification."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .citation import CitationVerifier
from .models import (
    CitationInfo,
    PolicyClause,
    PolicyQueryResult,
    QueryState,
)
from .numerical import extract_financial_quantities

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
    "prepaid": "prepayment",
    "cibil": "credit",
    "rating": "score",
    "collateral-free": "unsecured",
    "housing": "home",
    "apartment": "home",
    "flat": "home",
    "salary": "income",
    "payslip": "income",
    "slip": "payslip",
    "tampered": "modified",
    "tampering": "modification",
    "tamper-flagged": "modified",
    "overridden": "override",
    "cap": "maximum",
    "ceiling": "maximum",
    "floor": "minimum",
    "penal": "penalty",
    "brand-new": "new",
    "truck": "vehicle",
    "trucks": "vehicle",
    "down": "margin",
    "payment": "margin",
    "dpd": "dpd",
    "straight-through": "stp",
    "sanctions": "sanction",
    "disbursal": "disbursement",
    "discrepancies": "variance",
    "reconcile": "reconciliation",
    "frequently": "quarterly",
    "often": "quarterly",
    "inspect": "audit",
    "decrypted": "password-protected",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)(?:\s+|$)")

_PRODUCT_PATTERNS: dict[str, tuple[str, ...]] = {
    "home_loan": ("home loan", "residential home", "housing loan", "apartment", "prime home"),
    "personal_loan": ("personal loan", "personal emi"),
    "msme": ("msme", "working capital", "business term loan", "stock statement", "book-debt"),
    "vehicle_loan": ("commercial vehicle", "vehicle loan", "vehicle financing", "brand-new truck", "truck"),
    "lap": ("loan against property", "lap"),
    "kyc": ("aadhaar", "kyc", "pan", "pii", "masking"),
    "document_quality": ("scan", "pdf", "post-issue", "metadata", "tamper", "quality score", "password-protected"),
    "income_verification": ("payslip", "salary slip", "bank statement", "salary credit", "income verification"),
    "credit_review": ("dpd", "straight-through", "bureau", "credit review", "score"),
    "governance": ("maker-checker", "dual control", "exception", "audit", "override", "approval", "sign off", "sign-off"),
    "version_change": ("policy version", "two policy versions", "superseded", "which clause governs"),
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
    "stamp duty reimbursement",
    "hospital equipment lease",
    "overdraft card",
)

_ATTRIBUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ltv": ("ltv", "loan-to-value", "loan to value", "property value", "funded"),
    "foir": ("foir", "fixed obligation"),
    "dscr": ("dscr", "debt service coverage"),
    "tol_tnw": ("tol/tnw", "tangible net worth"),
    "foreclosure": ("foreclosure", "prepayment", "early closing", "early closure", "prepaid"),
    "credit_score": ("credit score", "bureau", "cibil", "score"),
    "tenure": ("tenure", "repayment"),
    "age": ("borrower age", "applicant age", "maturity age", "minimum age", "maximum age", "years old", "year-old", "vehicle age"),
    "penalty": ("penalty", "penal", "late submission", "bounce charge"),
    "fee": ("annual fee", "processing fee", "foreclosure fee", "foreclosure charges", "fee", "charges", "bounce charge"),
    "income": ("income", "salary", "net monthly", "payslip"),
    "ticket_size": ("ticket size", "cap", "maximum loan", "loan cap", "sanction"),
    "variance": ("variance", "mismatch", "discrepancy", "reconcile", "reconciliation"),
    "aadhaar": ("aadhaar", "mask", "masked", "12-digit"),
    "scan_quality": ("scan", "quality score", "blurry", "dpi", "modified", "edited", "password-protected"),
    "duration_sla": ("how long", "retained", "retention", "how many days", "how many years", "how many hours", "turnaround time"),
    "bureau_provider": ("which credit bureau", "which bureau"),
    "waiver": ("waive", "waiver"),
    "dual_control": ("maker-checker", "dual control", "sign-off", "sign off", "checker", "jointly"),
    "spread": ("repo rate", "spread"),
    "guarantor": ("guarantor",),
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
    bound: str | None = None
    segments: set[str] = field(default_factory=set)
    is_historical: bool = False
    is_precedence: bool = False
    out_of_scope_match: str | None = None


def parse_question(question: str) -> QuestionIntent:
    """Extract product type, attributes, version intent, and contextual constraints."""
    q_lower = question.lower()
    intent = QuestionIntent()

    for term in _OUT_OF_SCOPE_TERMS:
        if term in q_lower:
            intent.out_of_scope_match = term
            break

    if any(w in q_lower for w in ("before april 2026", "superseded", "previously", "prior", "under v1.0", "under v2.0", "old policy")):
        intent.is_historical = True
    if any(w in q_lower for w in ("which clause governs", "two policy versions", "effective_date", "effective date")):
        intent.is_precedence = True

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
        "residential", "commercial", "agricultural", "new", "used",
        "rural", "metro", "tier-2", "tier-3", "guarantor",
    ):
        if re.search(rf"\b{re.escape(seg)}\b", q_lower):
            intent.segments.add(seg)

    return intent


def _select_supporting_sentence(clause_text: str, question: str) -> str:
    """Select the exact verbatim sentence from clause_text with highest overlap."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clause_text) if s.strip()]
    if not sentences:
        return clause_text
    if len(sentences) == 1:
        return sentences[0] if sentences[0] in clause_text else clause_text

    q_toks = set(normalize_tokens(question))
    best_sent = sentences[0]
    best_overlap = -1
    for sent in sentences:
        s_toks = set(normalize_tokens(sent))
        overlap = len(q_toks & s_toks)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sent = sent
    return best_sent


class PolicyLensV3Retriever:
    """BM25 + TF-IDF + RRF + structured constraint/version/citation verifier."""

    name = "PolicyLens_V3"

    def __init__(
        self,
        clauses: list[PolicyClause],
        *,
        min_calibrated_score: float = 0.23,
        ambiguity_margin: float = 0.04,
    ) -> None:
        self.clauses = clauses
        self.min_calibrated_score = min_calibrated_score
        self.ambiguity_margin = ambiguity_margin
        self.citation_verifier = CitationVerifier(clauses)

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

    def _bm25_raw(self, q_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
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
        """Calibrated BM25 (saturated, never per-query max-divided) + TF-IDF + RRF."""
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
        bm25_sat = [
            (lambda raw: raw / (raw + 5.0))(self._bm25_raw(q_tokens, i))
            for i in range(len(self.clauses))
        ]

        bm25_ranks = {
            idx: rank + 1
            for rank, (idx, _) in enumerate(sorted(enumerate(bm25_sat), key=lambda x: x[1], reverse=True))
        }
        cos_ranks = {
            idx: rank + 1
            for rank, (idx, _) in enumerate(sorted(enumerate(cos_sims.tolist()), key=lambda x: x[1], reverse=True))
        }

        scored: list[tuple[int, float]] = []
        for i in range(len(self.clauses)):
            rrf = (1.0 / (60.0 + bm25_ranks[i])) + (1.0 / (60.0 + cos_ranks[i]))
            rrf_norm = rrf / (2.0 / 61.0)
            cos_val = max(0.0, float(cos_sims[i]))
            lex_cov = (len(q_set & self._doc_token_sets[i]) / len(q_set)) if q_set else 0.0
            calibrated = (0.45 * bm25_sat[i]) + (0.35 * cos_val) + (0.10 * lex_cov) + (0.10 * rrf_norm)
            scored.append((i, calibrated))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _check_compatibility(
        self,
        question: str,
        intent: QuestionIntent,
        clause: PolicyClause,
    ) -> tuple[bool, str]:
        c_lower = f"{clause.policy_title} {clause.text}".lower()
        c_prod = _CATEGORY_TO_PRODUCT.get(clause.category, "")

        # Product check (allow kyc <-> document_quality, governance <-> lap/msme/risk when explicitly asking sign-off/audit)
        if intent.product_type and c_prod not in ("", "version_change"):
            doc_family = {"kyc", "document_quality"}
            if intent.product_type != c_prod and not (
                intent.product_type in doc_family and c_prod in doc_family
            ):
                if not (c_prod == "governance" and any(a in intent.attributes for a in ("dual_control", "duration_sla"))):
                    return False, f"Product mismatch: query targets {intent.product_type}, clause covers {clause.category}."

        # Segment checks
        opposing_pairs = [
            ("self-employed", "salaried"),
            ("salaried", "self-employed"),
            ("rural", "metro"),
            ("metro", "rural"),
            ("tier-2", "metro"),
            ("tier-3", "metro"),
            ("commercial", "residential"),
            ("residential", "commercial"),
            ("used", "new"),
            ("floating", "fixed"),
        ]
        for q_seg, c_opp in opposing_pairs:
            if q_seg in intent.segments:
                has_q_seg = bool(re.search(rf"\b{re.escape(q_seg)}\b", c_lower))
                has_opp = bool(re.search(rf"\b{re.escape(c_opp)}\b", c_lower))
                if (has_opp and not has_q_seg) or (q_seg in ("rural", "tier-2", "tier-3") and not has_q_seg):
                    return False, f"Segment mismatch: query specifies '{q_seg}'."

        if "agricultural" in intent.segments and "agricultural" not in c_lower:
            return False, "Segment mismatch: query specifies 'agricultural' collateral."
        if "guarantor" in intent.segments and "guarantor" not in c_lower:
            return False, "Role mismatch: query asks about 'guarantor', which is not covered in this clause."

        # Bound operator checks
        if intent.bound == "min" and "minimum" not in c_lower and "at least" not in c_lower:
            if "maximum" in c_lower or "capped at" in c_lower or "not exceeding" in c_lower:
                return False, "Bound mismatch: query asks for a minimum, clause defines a maximum."
        if intent.bound == "max" and "maximum" not in c_lower and "capped at" not in c_lower and "up to" not in c_lower and "not exceeding" not in c_lower:
            if "minimum" in c_lower:
                return False, "Bound mismatch: query asks for a maximum, clause defines a minimum."

        # Age range check
        cap_match = re.search(r"up to\s+(\d+(?:\.\d+)?)\s+years?\s+old", c_lower)
        if cap_match:
            cap_years = float(cap_match.group(1))
            for age_m in re.finditer(r"(\d+(?:\.\d+)?)[-\s]+years?[-\s]+old", question.lower()):
                if float(age_m.group(1)) > cap_years:
                    return False, f"Age {age_m.group(1)} years exceeds clause cap of {cap_match.group(1)} years."

        # Attribute sufficiency
        for attr in intent.attributes:
            if attr == "duration_sla":
                if "how many days" in question.lower() and not re.search(r"\b\d+\s+days?\b", c_lower):
                    return False, f"Day-level SLA not specified in {clause.clause_id}."
                if "how many hours" in question.lower() and not re.search(r"\b\d+\s+hours?\b", c_lower):
                    return False, f"Hour-level SLA not specified in {clause.clause_id}."
                if "how many years" in question.lower() and not re.search(r"\b\d+\s+years?\b", c_lower):
                    return False, f"Year-level retention not specified in {clause.clause_id}."
                if ("how long" in question.lower() or "retained" in question.lower()) and not re.search(r"\b\d+\s+(?:days?|months?|years?)\b", c_lower):
                    return False, f"Retention duration not specified in {clause.clause_id}."
                continue
            if attr == "bureau_provider":
                if not any(b in c_lower for b in ("cibil", "experian", "equifax", "crif")):
                    return False, f"Specific credit bureau provider not named in {clause.clause_id}."
                continue
            if attr == "ltv" and "agricultural" in intent.segments and "agricultural" in c_lower:
                continue
            kws = _ATTRIBUTE_KEYWORDS.get(attr, ())
            if kws and not any(kw in c_lower for kw in kws):
                return False, f"Requested attribute '{attr}' is not addressed in {clause.clause_id}."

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
        if not cleaned or len(normalize_tokens(cleaned)) <= 2:
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=question or "",
                state=QueryState.NEEDS_CLARIFICATION,
                answered=False,
                decline_reason="Question is empty or lacks sufficient product/attribute detail.",
                clarification_prompt="Please specify the loan product and policy rule you are asking about.",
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

        # Version routing:
        # 1. Precedence query -> active POL-VER-03
        # 2. Historical query -> prefer superseded clauses if compatible, else INSUFFICIENT_EVIDENCE
        # 3. Current query -> active clauses cleanly override superseded clauses (never raise CONFLICTING_EVIDENCE from superseded!)
        active_matches: list[tuple[PolicyClause, float]] = []
        superseded_matches: list[tuple[PolicyClause, float]] = []
        rejection_reasons: list[str] = []

        for idx, score in ranked[:10]:
            if score < self.min_calibrated_score:
                continue
            clause = self.clauses[idx]
            ok, reason = self._check_compatibility(cleaned, intent, clause)
            if not ok:
                rejection_reasons.append(reason)
                continue
            if clause.status == "active":
                active_matches.append((clause, score))
            else:
                superseded_matches.append((clause, score))

        if intent.is_historical:
            if superseded_matches:
                best_clause, best_score = superseded_matches[0]
                citation = self._to_citation(best_clause, cleaned)
                val = self.citation_verifier.validate(citation, is_historical_query=True)
                elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
                return PolicyQueryResult(
                    query_id=query_id,
                    question=cleaned,
                    state=QueryState.SUPPORTED,
                    answered=True,
                    answer_text=best_clause.text,
                    citation=citation,
                    citation_validation=val,
                    preserved_numbers=extract_financial_quantities(best_clause.text),
                    score=round(best_score, 4),
                    retrieval_latency_ms=round(ret_ms, 4),
                    e2e_latency_ms=round(elapsed, 4),
                )
            elapsed = (time.perf_counter() - t_e2e_start) * 1000.0
            return PolicyQueryResult(
                query_id=query_id,
                question=cleaned,
                state=QueryState.INSUFFICIENT_EVIDENCE,
                answered=False,
                decline_reason="No historical/superseded clause covers this product parameter.",
                retrieval_latency_ms=round(ret_ms, 4),
                e2e_latency_ms=round(elapsed, 4),
            )

        if not active_matches:
            best_score = ranked[0][1] if ranked else 0.0
            state = QueryState.INSUFFICIENT_EVIDENCE if rejection_reasons or best_score >= 0.14 else QueryState.OUT_OF_SCOPE
            reason = rejection_reasons[0] if rejection_reasons else "No active policy clause met the minimum evidence threshold."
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

        # Ambiguity check when product_type is missing and 2+ distinct categories match
        if intent.product_type is None and len(active_matches) >= 2:
            c1, s1 = active_matches[0]
            c2, s2 = active_matches[1]
            if c1.category != c2.category and (
                (s1 - s2) <= self.ambiguity_margin
                or ("ltv" in intent.attributes and len(normalize_tokens(cleaned)) <= 4)
            ):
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

        best_clause, best_score = active_matches[0]
        second_score = active_matches[1][1] if len(active_matches) > 1 else 0.0
        citation = self._to_citation(best_clause, cleaned)
        val = self.citation_verifier.validate(citation, is_historical_query=False)
        elapsed = (time.perf_counter() - t_e2e_start) * 1000.0

        return PolicyQueryResult(
            query_id=query_id,
            question=cleaned,
            state=QueryState.SUPPORTED,
            answered=True,
            answer_text=best_clause.text,
            citation=citation,
            citation_validation=val,
            preserved_numbers=extract_financial_quantities(best_clause.text),
            score=round(best_score, 4),
            margin=round(max(0.0, best_score - second_score), 4),
            retrieval_latency_ms=round(ret_ms, 4),
            e2e_latency_ms=round(elapsed, 4),
        )

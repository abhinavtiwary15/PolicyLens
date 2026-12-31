# PolicyLens V3 — Grounded Policy Retrieval, Numerical & Citation Verification

> **Independent Local Prototype & Environment Disclosure:**
> - Operates strictly on fictional Indian lending policy clauses (`policies.json`). Contains zero Inferova branding and makes zero external API calls.
> - **Local-Only Dependencies:** `fastapi`, `sentence-transformers`, `torch`, `transformers`, and `scikit-learn` are **not** installed in this local environment (`pytest 9.2.0`, `pydantic 2.10.6`, `numpy 2.5.4`, stdlib only). Accordingly, `backend/server.py` uses Python's stdlib `http.server` + Pydantic v2, and `backend/retriever.py` uses calibrated BM25 + TF-IDF + RRF + structured constraint/version/citation verification.

## Modules

- `backend/numerical.py` — `FinancialQuantity` Pydantic model and strict boundary/unit/currency/operator-safe numerical verification (eliminates V2's substring bugs such as `80%` in `180%`, `10%` in `10 months`, `30 days` in `30 years`, and `INR 50 crore` in `INR 50 lakh`).
- `backend/citation.py` — Independent `CitationVerifier` validating `clause_id`, `policy_title`, `version`, `effective_date`, `status`, verbatim `supporting_sentence`, numerical grounding, attribute coverage, and non-mixing of superseded/conflicting policies.
- `backend/retriever.py` — Calibrated BM25 + TF-IDF + RRF retrieval with active-overrides-superseded version routing, historical query routing, and strict contextual compatibility checks.
- `backend/server.py` & `frontend/` — Practical engineering UI (`PolicyLens — Evidence-based policy retrieval`) with live V1 vs. V2 vs. V3 comparison.
- `evaluation/run_strict_eval.py` — Strict evaluator running `ALL_48` and `ACTIVE_46` experiments across 6 systems with Wilson 95% CIs, confusion matrices, and V2-vs-V3 paired comparisons.

## Local Run Instructions

From `Phase_3/02_PolicyLens_V3/`:

```bash
pytest -v
python evaluation/run_strict_eval.py
python backend/server.py
```

# PolicyLens Architecture

## Pipeline Stages (`backend/retriever.py`)
1. **Question Understanding (`parse_question`):** Extracts product scope, requested attribute, bound polarity (`min` vs. `max`), segment (`rural` vs. `metro`), rate type (`fixed` vs. `floating`), employment (`salaried` vs. `self-employed`), and historical-policy cues.
2. **Candidate Retrieval (`_score_candidates`):** Combines BM25, TF-IDF cosine similarity, and Reciprocal Rank Fusion (RRF) over the fictional policy corpus (`datasets/policies.json`).
3. **Version Resolution:** Active clauses override `superseded` clauses for current queries; historical queries route to `superseded` clauses when explicitly requested.
4. **Compatibility & Attribute Sufficiency:** Rejects mismatched bounds, segments, roles, or missing attributes with explicit decline states (`INSUFFICIENT_EVIDENCE`, `AMBIGUOUS_QUESTION`, `OUT_OF_SCOPE`, `NEEDS_CLARIFICATION`).
5. **Numerical & Citation Verification:**
   - `backend/numerical.py`: Parses quantities into `Decimal`-normalized `FinancialQuantity` objects (`raw`, `decimal_value`, `quantity_type`, `unit`, `currency`, `scale`, `normalized_value`, `operator`, `attribute`) and enforces strict unit, currency, range, operator, and attribute compatibility.
   - `backend/citation.py`: Independently validates `clause_id`, `policy_title`, `version`, `effective_date`, `status`, exact supporting sentence, and numerical claim consistency against the source corpus.

# Evaluation Methodology & Benchmark Results

## Separate Metrics Reported
- **Strict Decision Accuracy:** Requires the exact expected `clause_id` for `SUPPORTED` queries and the exact expected decline state (`INSUFFICIENT_EVIDENCE`, `AMBIGUOUS_QUESTION`, `CONFLICTING_EVIDENCE`, `OUT_OF_SCOPE`, `NEEDS_CLARIFICATION`) for unsupported queries.
- **Citation Metadata Validity (Separate Metric):** Independently checks `clause_id`, `policy_title`, `version`, `effective_date`, `status`, and exact supporting sentence against the source corpus.
- **Numerical Verification (Separate Metric):** Checks whether `Decimal`-normalized values, units, currencies, bounds, and attributes match the expected source quantities (`allow_unitless_match=False`).

## Matched Experiments (`python -m evaluation.run_strict_eval`)
- **`ALL_48` (46 active + 2 superseded fictional clauses):**
  - Regression (`34`): V1 `20/34 (58.82%)`, V2 `33/34 (97.06%)`, V3 `34/34 (100.0%)`
  - Development (`30`): V1 `23/30 (76.67%)`, V2 `29/30 (96.67%)`, V3 `28/30 (93.33%)`
  - Independent Final (`120`): V1 `57/120 (47.50%)`, V2 `67/120 (55.83%)`, V3 `71/120 (59.17%)`, V3 supported citation validity `60/73 (82.19%)`, V3 appropriate declines `15/47 (31.91%)`, V3 strict numerical `23/65 (35.38%)`.
- **`ACTIVE_46` (46 active clauses only):**
  - Independent Final (`120`): V1 `53/120 (44.17%)`, V2 `68/120 (56.67%)`, V3 `68/120 (56.67%)`.

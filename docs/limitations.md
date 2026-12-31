# Known Limitations

1. **Lexical Generalization Ceiling:** Because `torch`, `transformers`, and `sentence-transformers` are not installed in this environment, retrieval relies on BM25 + TF-IDF + hand-authored synonym/attribute rules. On the 120-query `independent_final.json` set, appropriate decline recall is `15/47 (31.91%)` and strict accuracy is `71/120 (59.17%)`.
2. **Mixed-Bound Clauses:** Clauses containing both a maximum rule and a minimum rule (e.g., `POL-HL-02`: max FOIR `55%` and minimum income `INR 35,000`) can confuse clause-level `min`/`max` checks.
3. **Unreachable `CONFLICTING_EVIDENCE` State:** `PolicyLensV3Retriever.query()` resolves active vs. superseded clauses via precedence and does not currently detect contradictions between two active clauses at runtime.
4. **Unitless Expected Labels in Legacy Splits:** `regression.json` and `independent_final.json` store several unitless `expected_numbers` strings (e.g., `"30"`, `"10"`) that are rejected by strict unit-aware matching (`allow_unitless_match=False`), yielding `3/10 (30.0%)` on regression and `23/65 (35.38%)` on `independent_final`.
5. **Fictional Corpus Only:** All 48 policy clauses are synthetic Indian lending examples created for local testing.

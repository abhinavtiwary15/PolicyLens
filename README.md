# PolicyLens

A Python-based policy retrieval and evidence verification prototype that combines lexical search, financial quantity validation, source citations and explicit abstention.

> **Disclaimer:** All 48 lending and compliance policies in `datasets/policies.json` are **fictional** and created solely for independent local testing.

---

## 1. Overview
PolicyLens evaluates how a grounded policy question-answering system behaves when questions are supported, partially covered, unit-mismatched, ambiguous, or refer to superseded policy versions. It pairs a multi-stage BM25 + TF-IDF + RRF retriever with `Decimal`-based numerical verification, an independent citation verifier, and a minimal web UI comparing V1, V2, and V3 side-by-side.

## 2. Problem
In regulated financial workflows, returning the highest-similarity policy paragraph is often wrong:
- **A related clause may not answer a question:** A clause defining a *maximum* Loan-to-Value (LTV) ratio of `75%` does not answer a question asking for the *minimum* LTV ratio.
- **Why `10 months` cannot establish `10%`:** Substring or unitless numeric matching treats `"10"` as valid in both, even though duration and percentage are incompatible dimensions.
- **Why `50 lakh` and `50 crore` must remain distinct:** Scale matters by 100x (`5,000,000` vs. `500,000,000` INR); matching on `"50"` alone produces severe financial errors.
- **Why unsupported questions should be declined:** Guessing from an adjacent rule (e.g., returning a metro income floor for a rural applicant) is worse than returning `INSUFFICIENT_EVIDENCE` with an explicit reason.
- **Why high regression accuracy may not generalize:** Small regression sets (`34` queries) test known patterns (`100.0%` in V3), whereas unseen paraphrases and unseen negative phrasings (`120` queries) expose lexical coverage limits (`59.17%`).

## 3. Example Question and Response
- **Supported Query:** `"What is the minimum DSCR and maximum TOL/TNW ratio for MSME working capital facilities?"` -> `SUPPORTED` (`POL-MSME-01`, `v3.0`, `2026-04-01`, extracted `1.25x` and `3.0x`, `Structural + Semantic Verified`).
- **Unsupported Query:** `"How long must masked Aadhaar numbers be retained?"` -> `INSUFFICIENT_EVIDENCE` (`Retention duration not specified in POL-KYC-01.`).

![PolicyLens V3 Supported Answer](docs/screenshots/V3_02_scenario1_supported_msme_dscr.png)
![PolicyLens V3 Honest Decline](docs/screenshots/V3_03_scenario2_missing_evidence.png)

## 4. Features
- **Decimal Financial Quantity Verification (`backend/numerical.py`):** Structured `FinancialQuantity` extraction (`raw`, `decimal_value`, `quantity_type`, `unit`, `currency`, `scale`, `normalized_value`, `operator`, `attribute`) rejecting unit, currency, range-endpoint, operator (`under` vs. `above`), and attribute (`fee` vs. `interest`) mismatches.
- **Independent Citation Verification (`backend/citation.py`):** Validates `clause_id`, `policy_title`, `version`, `effective_date`, `status`, exact supporting sentence, and numerical claims against `datasets/policies.json`.
- **Policy Version Precedence (`backend/retriever.py`):** Active clauses override superseded clauses for current questions; historical queries route to superseded versions when explicitly requested.
- **Local Web UI (`frontend/`):** White-background engineering interface with yellow `<mark>` evidence highlighting, V1/V2/V3 comparison, evaluation dashboard loaded from `results/evaluation_results.json`, and searchable 48-clause library.

## 5. Architecture
```mermaid
flowchart LR
    Q[Policy Question] --> P[Intent, Bound & Attribute Parser]
    P --> R[BM25 + TF-IDF + RRF Retrieval]
    R --> V[Version Resolution: Active vs Superseded]
    V --> C[Context & Attribute Compatibility]
    C -->|Missing / Mismatch / Ambiguous| D[Honest Decline State + Reason]
    C -->|Compatible| N[Decimal Numerical & Citation Verifier]
    N --> A[Supported Answer + Highlighted Sentence]
```

## 6. Technology Stack
- **Language & Runtime:** Python 3.14 (tested; CI targets 3.11–3.13)
- **Libraries:** `pydantic` (2.10.6), `numpy` (2.5.4), `pytest` (9.2.0), Python standard library (`http.server`, `decimal`, `re`, `json`)
- **Frontend:** Vanilla HTML, CSS, JavaScript

## 7. Installation
```bash
git clone https://github.com/abhinavtiwary15/PolicyLens.git
cd PolicyLens
python -m pip install -r requirements.txt
```

## 8. Running the Demonstration
```bash
python -m backend.server
```
Open `http://127.0.0.1:8000/` in a browser (or run `run_demo.bat` on Windows).

## 9. Running Automated Tests
```bash
python -m pytest -v
```

## 10. Reproducing Benchmarks
```bash
python -m evaluation.run_strict_eval
```
Writes `results/evaluation_results.json` and `results/model_comparison.csv` across both `ALL_48` (all 48 clauses) and `ACTIVE_46` (46 active clauses).

## 11. Evaluation Results
Strict decision accuracy checks exact `clause_id` on supported queries and exact decline state on unsupported queries. Citation metadata validity and strict numerical verification are reported as separate metrics.

| Experiment | Dataset (N) | PolicyLens V1 | PolicyLens V2 | PolicyLens V3 |
|---|---|---|---|---|
| `ALL_48` | Regression (34) | `20/34 (58.82%)` | `33/34 (97.06%)` | `34/34 (100.0%)` |
| `ALL_48` | Development (30) | `23/30 (76.67%)` | `29/30 (96.67%)` | `28/30 (93.33%)` |
| `ALL_48` | Independent Final (120) | `57/120 (47.50%)` | `67/120 (55.83%)` | `71/120 (59.17%)` |
| `ACTIVE_46` | Independent Final (120) | `53/120 (44.17%)` | `68/120 (56.67%)` | `68/120 (56.67%)` |

On `ALL_48` `independent_final` (`120` queries), V3 achieved `60/73 (82.19%)` supported citation validity (up from `69.86%` in V2), `15/47 (31.91%)` appropriate decline rate, and `23/65 (35.38%)` strict numerical metric.

## 12. Failure Analysis
- False declines on active clauses dropped from `20/73 (27.40%)` in V2 to `6/73 (8.22%)` in V3 after fixing version precedence.
- Remaining errors on `independent_final.json` stem from unseen paraphrases, unseen negative phrasings, mixed-bound clauses (`POL-HL-02`), and unitless expected tokens in legacy test fixtures.

## 13. Limitations
See [docs/limitations.md](docs/limitations.md). Retrieval uses lexical BM25 + TF-IDF rather than dense transformer embeddings (`torch` and `sentence-transformers` were not installed in the local environment).

## 14. Future Improvements
- Add local dense sentence embeddings + NLI entailment verification for unseen paraphrases.
- Scope `min`/`max` bound extraction to specific attributes inside multi-rule clauses.
- Add runtime contradiction detection between two active clauses.

## 15. AI-Assisted Development Disclosure
Portions of the code, synthetic datasets, test scaffolding, and documentation were developed with AI coding assistance, with all benchmarks, unit/integration tests, and localhost browser checks executed and verified locally.

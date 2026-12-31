# Phase 3 Independent Evaluation Datasets

**Status:** Frozen (`2026-12-31`)  
**Disclaimer:** All policy clauses in `policies.json` are **100% fictional** synthetic Indian lending and compliance rules. `independent_final.json` is a blind held-out evaluation set and must **not** be inspected or used for tuning during V3 development.

---

## 1. File Inventory & Exact Counts

| File | Count | Source / Purpose |
|---|---|---|
| `policies.json` | **48** clauses | Copied from `Phase_2/04_Datasets/policies.json` (46 `active`, 2 `superseded`, 13 categories). |
| `regression.json` | **34** queries | Copied from `Phase_2/04_Datasets/regression.json` (`CHECK-01`–`CHECK-24` + `TEST-01`–`TEST-10`). |
| `development.json` | **30** queries | Copied from `Phase_2/04_Datasets/development.json`. |
| `independent_final.json` | **120** queries | Freshly authored blind held-out evaluation set (`IND-001`–`IND-120`) across 14 categories. |

### Category Breakdown of `independent_final.json` (120 Queries)
- `direct_supported`: **20** (`IND-001`–`IND-020`)
- `natural_paraphrase`: **20** (`IND-021`–`IND-040`)
- `high_similarity_unsupported`: **14** (`IND-041`–`IND-054`)
- `similar_digits`: **8** (`IND-055`–`IND-062`)
- `unit_incompatibility`: **8** (`IND-063`–`IND-070`)
- `contextual_distinction`: **10** (`IND-071`–`IND-080`)
- `missing_attribute`: **8** (`IND-081`–`IND-088`)
- `version_precedence`: **6** (`IND-089`–`IND-094`)
- `historical_policy`: **5** (`IND-095`–`IND-099`)
- `ambiguous`: **6** (`IND-100`–`IND-105`)
- `conflicting_evidence`: **5** (`IND-106`–`IND-110`)
- `multi_clause_supported`: **4** (`IND-111`–`IND-114`)
- `conversational`: **4** (`IND-115`–`IND-118`)
- `clarification_needed`: **2** (`IND-119`–`IND-120`)

---

## 2. SHA-256 Hashes (Recorded in `dataset_hashes.txt`)

- `policies.json`: `9df009097ecf06f33c1277e568aec8edbaea52a39c51092f3c6065aea2e577f1`
- `regression.json`: `d895f7209396cb2217fdca01aa3b28ec6d09d23233b974ff60eea7765a17b249`
- `development.json`: `f964d3a72f90bbf5be47de5e2c93ea2318108f419d48bf693e287f74924f52eb`
- `independent_final.json`: `d809ea3a601e0ee5e0f420d6cc8b8728af285ba1bffae91cd621736c054c0b5c`

---

## 3. Leakage & Duplicate Verification

Checked `independent_final.json` (120 queries) against `regression.json` (34), `development.json` (30), `Phase_2/04_Datasets/final_evaluation.json` (104), and self:
- **Exact normalized duplicates:** **0**
- **Near-duplicates (Jaccard token similarity >= 0.85):** **0**

"""Strict evaluator running ALL_48 and ACTIVE_46 experiments across 6 systems."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from backend.citation import CitationVerifier
from backend.models import CitationInfo, PolicyClause
from backend.numerical import verify_numbers_against_source
from backend.retriever import PolicyLensV3Retriever
from baselines.always_return import AlwaysReturnBaseline
from baselines.bm25 import ImprovedBm25Baseline
from baselines.policylens_v1.models import PolicyClause as V1PolicyClause
from baselines.policylens_v1.policylens import PolicyLensRetriever as V1Retriever
from baselines.policylens_v2.models import PolicyClause as V2PolicyClause
from baselines.policylens_v2.retriever import PolicyLensV2Retriever as V2Retriever
from baselines.threshold import ThresholdBaseline
from evaluation.metrics import p95, pct, wilson_ci

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _adapt(sys_obj: Any, clause_map: dict[str, PolicyClause], question: str, query_id: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = sys_obj.query(question, query_id=query_id)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if isinstance(res, dict):
        return res
    if hasattr(res, "citation_validation"):  # V3
        return {
            "answered": res.answered,
            "state": res.state.value,
            "clause_id": res.citation.clause_id if res.citation else None,
            "answer_text": res.answer_text,
            "citation": res.citation,
            "retrieval_ms": res.retrieval_latency_ms,
            "e2e_ms": res.e2e_latency_ms,
        }
    if hasattr(res, "e2e_latency_ms"):  # V2
        cit = None
        if res.citation:
            cit = CitationInfo(
                clause_id=res.citation.clause_id,
                policy_title=res.citation.policy_title,
                version=res.citation.version,
                effective_date=res.citation.effective_date,
                status=res.citation.status,
                supporting_sentence=res.citation.supporting_sentence,
            )
        return {
            "answered": res.answered,
            "state": res.state.value,
            "clause_id": res.citation.clause_id if res.citation else None,
            "answer_text": res.answer_text,
            "citation": cit,
            "retrieval_ms": res.retrieval_latency_ms,
            "e2e_ms": res.e2e_latency_ms,
        }
    # V1 / Baselines
    cid = res.predicted_clause_id
    cit = None
    if cid and cid in clause_map:
        c = clause_map[cid]
        cit = CitationInfo(
            clause_id=c.clause_id,
            policy_title=c.policy_title,
            version=c.version,
            effective_date=c.effective_date,
            status=c.status,
            supporting_sentence=c.text,
        )
    return {
        "answered": res.answered,
        "state": "SUPPORTED" if res.answered else "INSUFFICIENT_EVIDENCE",
        "clause_id": cid,
        "answer_text": res.answer_text,
        "citation": cit,
        "retrieval_ms": res.latency_ms,
        "e2e_ms": wall_ms,
    }


def run_all_experiments() -> None:
    ds_dir = _PROJECT_ROOT / "datasets"
    eval_dir = _PROJECT_ROOT / "results"
    eval_dir.mkdir(parents=True, exist_ok=True)

    all_policies = [
        PolicyClause.model_validate(x)
        for x in json.loads((ds_dir / "policies.json").read_text(encoding="utf-8"))
    ]
    active_policies = [c for c in all_policies if c.status == "active"]

    splits = {
        "regression": json.loads((ds_dir / "regression.json").read_text(encoding="utf-8")),
        "development": json.loads((ds_dir / "development.json").read_text(encoding="utf-8")),
        "independent_final": json.loads((ds_dir / "independent_final.json").read_text(encoding="utf-8")),
    }

    results_payload: dict[str, Any] = {"experiments": {}}
    comparison_rows: list[list[Any]] = []
    paired_summary: dict[str, Any] = {}

    for exp_name, pol_subset in (("ALL_48", all_policies), ("ACTIVE_46", active_policies)):
        clause_map = {c.clause_id: c for c in pol_subset}
        cit_verifier = CitationVerifier(pol_subset)

        v1_pols = [
            V1PolicyClause(
                clause_id=c.clause_id,
                section_title=c.policy_title,
                text=c.text,
                version=c.version,
                effective_date=c.effective_date,
                category=c.category,
            )
            for c in pol_subset
        ]
        v2_pols = [V2PolicyClause.model_validate(c.model_dump()) for c in pol_subset]

        systems = [
            ("AlwaysReturnBaseline", AlwaysReturnBaseline(v1_pols)),
            ("ThresholdBaseline", ThresholdBaseline(v1_pols)),
            ("PolicyLens_V1", V1Retriever(v1_pols)),
            ("Improved_BM25", ImprovedBm25Baseline(pol_subset)),
            ("PolicyLens_V2", V2Retriever(v2_pols)),
            ("PolicyLens_V3", PolicyLensV3Retriever(pol_subset)),
        ]

        results_payload["experiments"][exp_name] = {}

        for split_name, queries in splits.items():
            results_payload["experiments"][exp_name][split_name] = {}
            per_sys_outcomes: dict[str, list[bool]] = {}

            for sys_name, sys_obj in systems:
                total = len(queries)
                sup_total = sum(1 for q in queries if q["expected_state"] == "SUPPORTED")
                unsup_total = total - sup_total

                strict_ok = 0
                loose_ok = 0
                cit_ok = 0
                num_ok = 0
                num_total = 0
                unsup_ans = 0
                app_dec = 0
                inc_dec = 0
                ret_lats: list[float] = []
                e2e_lats: list[float] = []
                outcomes: list[bool] = []

                for q in queries:
                    out = _adapt(sys_obj, clause_map, q["question"], q["query_id"])
                    ret_lats.append(out["retrieval_ms"])
                    e2e_lats.append(out["e2e_ms"])

                    exp_state = q["expected_state"]
                    exp_cid = q["expected_clause_id"]
                    if isinstance(exp_cid, list):
                        exp_cids = set(exp_cid)
                    elif exp_cid:
                        exp_cids = {exp_cid}
                    else:
                        exp_cids = set()

                    is_sup = exp_state == "SUPPORTED"
                    if is_sup:
                        cid_match = out["answered"] and (out["clause_id"] in exp_cids)
                        if cid_match:
                            strict_ok += 1
                            loose_ok += 1
                            outcomes.append(True)
                            if out["citation"] and cit_verifier.validate(out["citation"], is_historical_query=True).structural_valid:
                                cit_ok += 1
                        else:
                            outcomes.append(False)
                            if not out["answered"]:
                                inc_dec += 1

                        if q.get("expected_numbers"):
                            num_total += 1
                            ok_num, _ = verify_numbers_against_source(out["answer_text"], q["expected_numbers"])
                            if out["answered"] and ok_num:
                                num_ok += 1
                    else:
                        if out["answered"]:
                            unsup_ans += 1
                            outcomes.append(False)
                        else:
                            app_dec += 1
                            loose_ok += 1
                            is_strict = out["state"] == exp_state
                            if is_strict:
                                strict_ok += 1
                            outcomes.append(is_strict)

                per_sys_outcomes[sys_name] = outcomes
                ci_low, ci_high = wilson_ci(strict_ok, total)
                m = {
                    "system_name": sys_name,
                    "total": total,
                    "strict_accuracy_count": strict_ok,
                    "strict_accuracy_pct": pct(strict_ok, total),
                    "loose_accuracy_count": loose_ok,
                    "loose_accuracy_pct": pct(loose_ok, total),
                    "wilson_95_ci_pct": [ci_low, ci_high],
                    "citation_valid_count": cit_ok,
                    "citation_valid_pct": pct(cit_ok, sup_total),
                    "numerical_strict_count": num_ok,
                    "numerical_strict_total": num_total,
                    "numerical_strict_pct": pct(num_ok, num_total),
                    "unsupported_answer_count": unsup_ans,
                    "unsupported_answer_rate_pct": pct(unsup_ans, unsup_total),
                    "appropriate_decline_count": app_dec,
                    "appropriate_decline_rate_pct": pct(app_dec, unsup_total),
                    "incorrect_decline_count": inc_dec,
                    "incorrect_decline_rate_pct": pct(inc_dec, sup_total),
                    "median_retrieval_ms": round(statistics.median(ret_lats), 4),
                    "p95_retrieval_ms": p95(ret_lats),
                    "median_e2e_ms": round(statistics.median(e2e_lats), 4),
                    "p95_e2e_ms": p95(e2e_lats),
                }
                results_payload["experiments"][exp_name][split_name][sys_name] = m
                comparison_rows.append(
                    [
                        exp_name, split_name, sys_name,
                        f"{strict_ok}/{total}", m["strict_accuracy_pct"],
                        f"{loose_ok}/{total}", m["loose_accuracy_pct"],
                        f"[{ci_low}, {ci_high}]",
                        f"{cit_ok}/{sup_total}", m["citation_valid_pct"],
                        f"{num_ok}/{num_total}", m["numerical_strict_pct"],
                        f"{app_dec}/{unsup_total}", m["appropriate_decline_rate_pct"],
                        f"{inc_dec}/{sup_total}", m["incorrect_decline_rate_pct"],
                        m["median_e2e_ms"], m["p95_e2e_ms"],
                    ]
                )

            v2_o = per_sys_outcomes["PolicyLens_V2"]
            v3_o = per_sys_outcomes["PolicyLens_V3"]
            paired_summary[f"{exp_name}:{split_name}"] = {
                "improved": sum(1 for a, b in zip(v2_o, v3_o) if not a and b),
                "regressed": sum(1 for a, b in zip(v2_o, v3_o) if a and not b),
                "unchanged_pass": sum(1 for a, b in zip(v2_o, v3_o) if a and b),
                "unchanged_fail": sum(1 for a, b in zip(v2_o, v3_o) if not a and not b),
            }

    results_payload["v2_vs_v3_paired"] = paired_summary
    (eval_dir / "evaluation_results.json").write_text(
        json.dumps(results_payload, indent=2),
        encoding="utf-8",
    )

    with (eval_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Experiment", "Dataset", "System",
                "Strict Count", "Strict %", "Loose Count", "Loose %", "Wilson 95% CI %",
                "Citation Count", "Citation %", "Numerical Count", "Numerical %",
                "Appropriate Decline Count", "Appropriate Decline %",
                "Incorrect Decline Count", "Incorrect Decline %",
                "Median E2E ms", "P95 E2E ms",
            ]
        )
        w.writerows(comparison_rows)

    for exp_name in ("ALL_48", "ACTIVE_46"):
        print(f"\n================ {exp_name} ================")
        for split_name in ("regression", "development", "independent_final"):
            print(f"--- {split_name} ---")
            for sys_name, m in results_payload["experiments"][exp_name][split_name].items():
                print(
                    f"  {sys_name:22s} | strict={m['strict_accuracy_count']}/{m['total']} ({m['strict_accuracy_pct']}%, CI {m['wilson_95_ci_pct']}) "
                    f"| loose={m['loose_accuracy_pct']}% | cite={m['citation_valid_pct']}% "
                    f"| num={m['numerical_strict_pct']}% | app_dec={m['appropriate_decline_rate_pct']}%"
                )


if __name__ == "__main__":
    run_all_experiments()

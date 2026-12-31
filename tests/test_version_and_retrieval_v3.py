"""Version handling, regression, and edge-case tests for PolicyLens V3."""

import json
from pathlib import Path

from backend.models import PolicyClause, QueryState
from backend.numerical import verify_numbers_against_source
from backend.retriever import PolicyLensV3Retriever

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "Phase_2" / "04_Datasets"


def _load_policies() -> list[PolicyClause]:
    raw = json.loads((DATASETS_DIR / "policies.json").read_text(encoding="utf-8"))
    return [PolicyClause.model_validate(x) for x in raw]


def test_active_overrides_superseded_for_current_queries() -> None:
    retriever = PolicyLensV3Retriever(_load_policies())
    res = retriever.query(
        "What minimum annual GST turnover is required for a collateral-free MSME term loan?",
        query_id="VER-ACT-1",
    )
    assert res.state == QueryState.SUPPORTED
    assert res.citation is not None
    assert res.citation.clause_id == "POL-MSME-02"
    assert res.citation.status == "active"


def test_historical_query_routes_to_superseded_or_declines_if_missing() -> None:
    retriever = PolicyLensV3Retriever(_load_policies())
    res = retriever.query(
        "What was the superseded GST turnover requirement for unsecured MSME loans before April 2026?",
        query_id="VER-HIST-1",
    )
    assert res.state == QueryState.SUPPORTED
    assert res.citation is not None
    assert res.citation.clause_id == "POL-VER-01-OLD"

    missing_hist = retriever.query(
        "What was the superseded LTV ratio for commercial vehicle loans before April 2026?",
        query_id="VER-HIST-MISS",
    )
    assert missing_hist.state == QueryState.INSUFFICIENT_EVIDENCE
    assert missing_hist.answered is False


def test_version_precedence_and_empty_inputs() -> None:
    retriever = PolicyLensV3Retriever(_load_policies())
    prec = retriever.query(
        "Which clause governs when two policy versions specify different MSME turnover minimums?",
        query_id="VER-PREC-1",
    )
    assert prec.state == QueryState.SUPPORTED
    assert prec.citation is not None
    assert prec.citation.clause_id == "POL-VER-03"

    empty = retriever.query("   ", query_id="EDGE-EMPTY")
    assert empty.state == QueryState.NEEDS_CLARIFICATION
    assert empty.answered is False


def test_all_34_regression_cases_pass() -> None:
    retriever = PolicyLensV3Retriever(_load_policies())
    reg = json.loads((DATASETS_DIR / "regression.json").read_text(encoding="utf-8"))
    assert len(reg) == 34

    for item in reg:
        res = retriever.query(item["question"], query_id=item["query_id"])
        if item["expected_state"] == "SUPPORTED":
            assert res.state == QueryState.SUPPORTED, f"{item['query_id']} failed: {res.decline_reason}"
            assert res.citation is not None
            assert res.citation.clause_id == item["expected_clause_id"]
            ok, missing = verify_numbers_against_source(
                res.answer_text,
                item["expected_numbers"],
                allow_unitless_match=True,
            )
            assert ok, f"{item['query_id']} missing {missing}"
        else:
            assert res.state.value == item["expected_state"], f"{item['query_id']} got {res.state}"

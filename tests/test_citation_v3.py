"""Negative citation corruption tests for CitationVerifier."""

import json
from pathlib import Path

from backend.citation import CitationVerifier
from backend.models import CitationInfo, PolicyClause

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent.parent / "Phase_2" / "04_Datasets"


def _load_policies() -> list[PolicyClause]:
    raw = json.loads((DATASETS_DIR / "policies.json").read_text(encoding="utf-8"))
    return [PolicyClause.model_validate(x) for x in raw]


def _valid_msme_citation(clauses: list[PolicyClause]) -> CitationInfo:
    c = next(x for x in clauses if x.clause_id == "POL-MSME-01")
    return CitationInfo(
        clause_id=c.clause_id,
        policy_title=c.policy_title,
        version=c.version,
        effective_date=c.effective_date,
        status=c.status,
        supporting_sentence=c.text,
    )


def test_valid_citation_passes_structural_and_semantic() -> None:
    clauses = _load_policies()
    verifier = CitationVerifier(clauses)
    res = verifier.validate(_valid_msme_citation(clauses), expected_attribute_keywords=("dscr",))
    assert res.structural_valid is True
    assert res.semantic_sufficient is True
    assert res.reasons == []


def test_8_negative_citation_corruptions() -> None:
    clauses = _load_policies()
    verifier = CitationVerifier(clauses)
    base = _valid_msme_citation(clauses)

    # 1. Bad title
    r1 = verifier.validate(base.model_copy(update={"policy_title": "Wrong Title"}))
    assert r1.title_matches is False and r1.structural_valid is False

    # 2. Bad version
    r2 = verifier.validate(base.model_copy(update={"version": "v9.9"}))
    assert r2.version_matches is False and r2.structural_valid is False

    # 3. Bad effective_date
    r3 = verifier.validate(base.model_copy(update={"effective_date": "2099-01-01"}))
    assert r3.effective_date_matches is False and r3.structural_valid is False

    # 4. Fabricated supporting_sentence
    r4 = verifier.validate(base.model_copy(update={"supporting_sentence": "Fabricated policy sentence."}))
    assert r4.supporting_sentence_exists is False and r4.structural_valid is False

    # 5. Altered number (structural valid=False because sentence changed, and numerical_claims_match=False)
    r5 = verifier.validate(base, expected_numbers=["9.99x"])
    assert r5.numerical_claims_match is False and r5.semantic_sufficient is False

    # 6. Wrong unit
    r6 = verifier.validate(base, expected_numbers=["1.25%"])
    assert r6.numerical_claims_match is False and r6.semantic_sufficient is False

    # 7. Wrong attribute
    r7 = verifier.validate(base, expected_attribute_keywords=("gold loan",))
    assert r7.requested_attribute_covered is False and r7.semantic_sufficient is False

    # 8. Superseded cited as current
    sup = next(x for x in clauses if x.clause_id == "POL-VER-01-OLD")
    sup_cit = CitationInfo(
        clause_id=sup.clause_id,
        policy_title=sup.policy_title,
        version=sup.version,
        effective_date=sup.effective_date,
        status=sup.status,
        supporting_sentence=sup.text,
    )
    r8 = verifier.validate(sup_cit, is_historical_query=False)
    assert r8.no_incompatible_policy_mixing is False and r8.semantic_sufficient is False

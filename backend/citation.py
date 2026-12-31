"""Independent CitationVerifier for PolicyLens V3."""

from __future__ import annotations

from .models import CitationInfo, CitationValidationResult, PolicyClause
from .numerical import extract_financial_quantities, quantities_match


class CitationVerifier:
    """Independently validates CitationInfo against the raw policies collection."""

    def __init__(self, policies: list[PolicyClause]) -> None:
        self._by_id: dict[str, PolicyClause] = {c.clause_id: c for c in policies}

    def validate(
        self,
        citation: CitationInfo | None,
        *,
        expected_attribute_keywords: tuple[str, ...] = (),
        expected_numbers: list[str] | None = None,
        is_historical_query: bool = False,
        conflicting_clause_ids: list[str] | None = None,
    ) -> CitationValidationResult:
        if citation is None:
            return CitationValidationResult(
                clause_id_exists=False,
                title_matches=False,
                version_matches=False,
                effective_date_matches=False,
                status_matches=False,
                supporting_sentence_exists=False,
                numerical_claims_match=False,
                requested_attribute_covered=False,
                no_incompatible_policy_mixing=False,
                structural_valid=False,
                semantic_sufficient=False,
                reasons=["Citation is None."],
            )

        reasons: list[str] = []
        source = self._by_id.get(citation.clause_id)
        if source is None:
            reasons.append(f"clause_id '{citation.clause_id}' does not exist in policy store.")
            return CitationValidationResult(
                clause_id_exists=False,
                title_matches=False,
                version_matches=False,
                effective_date_matches=False,
                status_matches=False,
                supporting_sentence_exists=False,
                numerical_claims_match=False,
                requested_attribute_covered=False,
                no_incompatible_policy_mixing=False,
                structural_valid=False,
                semantic_sufficient=False,
                reasons=reasons,
            )

        title_matches = citation.policy_title == source.policy_title
        if not title_matches:
            reasons.append("policy_title mismatch.")

        version_matches = citation.version == source.version
        if not version_matches:
            reasons.append("version mismatch.")

        effective_date_matches = citation.effective_date == source.effective_date
        if not effective_date_matches:
            reasons.append("effective_date mismatch.")

        status_matches = citation.status == source.status
        if not status_matches:
            reasons.append("status mismatch.")

        sent = citation.supporting_sentence.strip()
        sent_no_dot = sent.rstrip(".")
        supporting_sentence_exists = bool(sent) and (
            sent in source.text or sent_no_dot in source.text
        )
        if not supporting_sentence_exists:
            reasons.append("supporting_sentence not found verbatim in source clause text.")

        # Verify all numerical claims in the supporting sentence (and optional expected_numbers)
        src_quantities = extract_financial_quantities(source.text)
        sent_quantities = extract_financial_quantities(sent)
        numerical_claims_match = True
        for sq in sent_quantities:
            if not any(quantities_match(sq, src_q) for src_q in src_quantities):
                numerical_claims_match = False
                reasons.append(f"Numerical claim '{sq.raw}' in supporting sentence not grounded in source.")
                break

        if numerical_claims_match and expected_numbers:
            for raw_exp in expected_numbers:
                exp_qs = extract_financial_quantities(raw_exp)
                if not exp_qs:
                    numerical_claims_match = False
                    reasons.append(f"Unparseable expected number '{raw_exp}'.")
                    break
                if not any(quantities_match(exp_qs[0], src_q) for src_q in src_quantities):
                    numerical_claims_match = False
                    reasons.append(f"Expected number '{raw_exp}' not strictly matched in source.")
                    break

        # Semantic attribute coverage
        source_lower = f"{source.policy_title} {source.text}".lower()
        if expected_attribute_keywords:
            requested_attribute_covered = any(kw in source_lower for kw in expected_attribute_keywords)
            if not requested_attribute_covered:
                reasons.append("Requested attribute keywords not covered in cited clause.")
        else:
            requested_attribute_covered = True

        # Incompatible policy mixing / superseded-as-current check
        no_incompatible_policy_mixing = True
        if source.status == "superseded" and not is_historical_query:
            no_incompatible_policy_mixing = False
            reasons.append("Superseded clause cited for a current-policy query.")
        if conflicting_clause_ids and len(set(conflicting_clause_ids)) > 1:
            no_incompatible_policy_mixing = False
            reasons.append("Multiple incompatible clauses mixed.")

        structural_valid = all(
            [
                True,  # clause_id_exists
                title_matches,
                version_matches,
                effective_date_matches,
                status_matches,
                supporting_sentence_exists,
            ]
        )
        semantic_sufficient = all(
            [
                structural_valid,
                numerical_claims_match,
                requested_attribute_covered,
                no_incompatible_policy_mixing,
            ]
        )

        return CitationValidationResult(
            clause_id_exists=True,
            title_matches=title_matches,
            version_matches=version_matches,
            effective_date_matches=effective_date_matches,
            status_matches=status_matches,
            supporting_sentence_exists=supporting_sentence_exists,
            numerical_claims_match=numerical_claims_match,
            requested_attribute_covered=requested_attribute_covered,
            no_incompatible_policy_mixing=no_incompatible_policy_mixing,
            structural_valid=structural_valid,
            semantic_sufficient=semantic_sufficient,
            reasons=reasons,
        )

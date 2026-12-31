"""60+ numerical extraction and strict verification tests for PolicyLens V3."""

import pytest

from backend.numerical import extract_financial_quantities, verify_numbers_against_source


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Cap is INR 50 lakh.", ["INR 50 lakh"]),
        ("Cap is INR 50 lakh.", ["INR 50,00,000"]),
        ("Cap is INR 50 lakh.", ["₹50,00,000"]),
        ("Cap is INR 1 crore.", ["INR 100 lakh"]),
        ("Cap is INR 1.50 crore.", ["INR 150 lakh"]),
        ("Rate is 1.50%.", ["1.5%"]),
        ("Rate is 1.50%.", ["1.50%"]),
        ("Minimum income is ₹35,000.", ["INR 35000"]),
        ("Minimum income is INR 35,000.", ["₹35,000"]),
        ("DSCR must be 1.25x.", ["1.250x"]),
        ("DSCR must be 1.25x.", ["1.25x"]),
        ("TOL/TNW max 3.0x.", ["3x"]),
        ("Tenure is 24 months.", ["24 months"]),
        ("Tenure is 5 years.", ["5 years"]),
        ("Submit by the 10th.", ["10th"]),
        ("Spread is 2.50 percentage points.", ["2.50 percentage points"]),
        ("Delta is -10%.", ["-10%"]),
        ("Limit is USD 50,000.", ["USD 50000"]),
        ("Scan score >= 0.70.", ["0.7"]),
        ("Max LTV 80%.", ["80%"]),
    ],
)
def test_valid_numerical_equivalences(source: str, expected: list[str]) -> None:
    ok, missing = verify_numbers_against_source(source, expected)
    assert ok is True, f"Expected match for {expected} in {source!r}, missing={missing}"


@pytest.mark.parametrize(
    ("source", "bad_expected"),
    [
        # 4 mandatory Phase 2 audit counterexamples
        ("Notice period is 10 months.", ["10%"]),
        ("Max limit is 180%.", ["80%"]),
        ("Retention is 30 years.", ["30 days"]),
        ("Cap is INR 50 lakh.", ["INR 50 crore"]),
        # Additional strict boundary/unit/currency/sign/operator rejections
        ("Rate is 1.5%.", ["15%"]),
        ("Rate is 15%.", ["1.5%"]),
        ("Delta is -10%.", ["10%"]),
        ("Delta is 10%.", ["-10%"]),
        ("Spread is 2.5 percentage points.", ["2.5%"]),
        ("LTV is 80%.", ["80x"]),
        ("DSCR is 1.25x.", ["1.25%"]),
        ("Amount is INR 50,000.", ["USD 50,000"]),
        ("Amount is USD 50,000.", ["INR 50,000"]),
        ("Due on the 10th.", ["10%"]),
        ("Due on the 10th.", ["10 days"]),
        ("Tenure 24 months.", ["24 years"]),
        ("Tenure 24 days.", ["24 months"]),
        ("Minimum DSCR is 1.25x.", ["maximum 1.25x"]),
        ("Maximum LTV is 80%.", ["minimum 80%"]),
        ("LTV is 80%.", ["80"]),  # unitful vs unitless rejected by default
        ("Score is 720.", ["720%"]),
        ("Income is INR 35,000.", ["INR 3,50,000"]),
        ("Cap is INR 75 lakh.", ["INR 7.5 crore"]),
        ("Age up to 5 years old.", ["5 months"]),
        ("Fee is 4.00%.", ["40%"]),
        # Problem D counterexamples: ranges, directional bounds, fee vs interest
        ("10%", ["10% to 20%"]),
        ("10% fee, 20% interest", ["20% fee"]),
        ("under 10%", ["above 10%"]),
        ("below 25%", ["above 25%"]),
        ("not exceeding 55%", ["minimum 55%"]),
        ("10% interest, 20% fee", ["10% fee"]),
    ],
)
def test_incompatible_numerical_claims_rejected(source: str, bad_expected: list[str]) -> None:
    ok, missing = verify_numbers_against_source(source, bad_expected)
    assert ok is False, f"Should have rejected {bad_expected} against {source!r}"
    assert missing == bad_expected


@pytest.mark.parametrize(
    ("text", "expected_count", "first_unit"),
    [
        ("", 0, None),
        ("No numbers here.", 0, None),
        ("INR 75 lakh", 1, "INR"),
        ("₹9,40,000", 1, "INR"),
        ("USD 1,200.50", 1, "USD"),
        ("12.75%", 1, "percent"),
        ("2.50 percentage points", 1, "percentage_points"),
        ("1.35x", 1, "x"),
        ("36 months", 1, "months"),
        ("7 years", 1, "years"),
        ("15 days", 1, "days"),
        ("1st", 1, "ordinal"),
        ("2nd", 1, "ordinal"),
        ("3rd", 1, "ordinal"),
        ("10th", 1, "ordinal"),
        ("-0.5", 1, "unitless"),
        ("Between INR 30 lakh and INR 75 lakh, max 80%.", 3, "INR"),
        ("Malformed INR abc and 12..34", 1, "unitless"),
    ],
)
def test_structured_extraction_and_malformed_inputs(
    text: str,
    expected_count: int,
    first_unit: str | None,
) -> None:
    extracted = extract_financial_quantities(text)
    assert len(extracted) == expected_count
    if first_unit is not None:
        assert extracted[0].unit == first_unit

"""Structured Decimal-safe numerical extraction and strict verification for PolicyLens V3."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from .models import FinancialQuantity

_SCALE_MAP: dict[str, Decimal] = {
    "": Decimal("1"),
    "thousand": Decimal("1000"),
    "k": Decimal("1000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
}

_CURRENCY_RE = re.compile(
    r"(?:(INR|Rs\.?|₹|USD|\$)\s*)(-?\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(crores?|lakhs?|thousand|k)\b)?",
    re.IGNORECASE,
)
_PERCENT_POINTS_RE = re.compile(
    r"(-?\d+(?:,\d+)*(?:\.\d+)?)\s*(?:percentage\s+points?|bps|basis\s+points?)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(-?\d+(?:,\d+)*(?:\.\d+)?)\s*%")
_RATIO_RE = re.compile(r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)x\b", re.IGNORECASE)
_DURATION_RE = re.compile(r"(-?\d+(?:\.\d+)?)[-\s]+(days?|months?|years?)(?:-old)?\b", re.IGNORECASE)
_ORDINAL_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_PLAIN_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])(-?\d+(?:,\d+)*(?:\.\d+)?)(?![A-Za-z0-9%x]|\.\d)")


def _to_decimal(num_str: str) -> Decimal | None:
    try:
        return Decimal(num_str.replace(",", "").strip())
    except InvalidOperation:
        return None


def _fmt(d: Decimal) -> str:
    fixed = format(d, "f")
    if "." in fixed:
        fixed = fixed.rstrip("0").rstrip(".")
    return fixed or "0"


def _infer_operator(text: str, start: int) -> str | None:
    # Restrict prefix to the current clause segment so prior clauses don't leak operators
    raw_prefix = text[max(0, start - 35):start]
    for sep in (",", ";", "."):
        if sep in raw_prefix:
            raw_prefix = raw_prefix.rsplit(sep, 1)[-1]
    prefix = raw_prefix.lower()
    if any(
        w in prefix
        for w in (
            "not exceeding",
            "no more than",
            "maximum",
            "up to",
            "capped at",
            "at most",
            "under",
            "below",
            "less than",
            "<=",
            "<",
        )
    ):
        return "max"
    if any(
        w in prefix
        for w in (
            "minimum",
            "at least",
            "floor",
            "above",
            "over",
            "exceeding",
            "more than",
            "greater than",
            ">=",
            ">",
        )
    ):
        return "min"
    if "between" in prefix:
        return "range_low"
    if prefix.strip().endswith(("to", "and", "-")):
        return "range_high"
    if any(w in prefix for w in ("approx", "approximately", "around")):
        return "approx"
    return None


def _infer_attribute(text: str, start: int, end: int) -> str | None:
    # Restrict context to the local clause segment so comma-separated attributes don't bleed
    left = text[max(0, start - 45):start]
    for sep in (",", ";", "."):
        if sep in left:
            left = left.rsplit(sep, 1)[-1]
    right = text[end:min(len(text), end + 35)]
    for sep in (",", ";", "."):
        if sep in right:
            right = right.split(sep, 1)[0]
    window = f"{left} {right}".lower()
    for attr, kws in (
        ("ltv", ("ltv", "loan-to-value")),
        ("foir", ("foir", "fixed obligation")),
        ("dscr", ("dscr",)),
        ("tol_tnw", ("tol/tnw",)),
        ("credit_score", ("credit score", "bureau score", "score")),
        ("interest_rate", ("interest", "penal interest")),
        ("fee", ("foreclosure", "prepayment", "fee", "charge", "penalty")),
        ("tenure", ("tenure", "maturity", "repayment")),
        ("income", ("income", "salary", "net pay")),
        ("ticket_size", ("ticket size", "loan", "cap", "sanction", "limit")),
        ("scan_quality", ("quality score", "scan")),
    ):
        if any(kw in window for kw in kws):
            return attr
    return None


def _norm_currency_code(token: str) -> str:
    t = token.upper().strip(".")
    if t in ("INR", "RS", "₹"):
        return "INR"
    if t in ("USD", "$"):
        return "USD"
    return t


def extract_financial_quantities(text: str | None) -> list[FinancialQuantity]:
    """Extract all structured FinancialQuantity records using Decimal arithmetic."""
    if not text:
        return []

    items: list[FinancialQuantity] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def _push(
        s: int,
        e: int,
        raw: str,
        dec: Decimal,
        qtype: str,
        unit: str,
        currency: str | None,
        scale: Decimal,
        norm: Decimal,
    ) -> None:
        occupied.append((s, e))
        items.append(
            FinancialQuantity(
                raw=raw.strip(),
                decimal_value=_fmt(dec),
                quantity_type=qtype,
                unit=unit,
                currency=currency,
                scale=_fmt(scale),
                normalized_value=_fmt(norm),
                operator=_infer_operator(text, s),
                start_pos=s,
                end_pos=e,
                attribute=_infer_attribute(text, s, e),
            )
        )

    for m in _CURRENCY_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(2))
        if dec is None:
            continue
        ccy = _norm_currency_code(m.group(1))
        scale = _SCALE_MAP.get((m.group(3) or "").lower(), Decimal("1"))
        _push(m.start(), m.end(), m.group(0), dec, "currency", ccy, ccy, scale, dec * scale)

    for m in _PERCENT_POINTS_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _push(m.start(), m.end(), m.group(0), dec, "percentage_points", "percentage_points", None, Decimal("1"), dec)

    for m in _PERCENT_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _push(m.start(), m.end(), m.group(0), dec, "percent", "percent", None, Decimal("1"), dec)

    for m in _RATIO_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _push(m.start(), m.end(), m.group(0), dec, "ratio", "x", None, Decimal("1"), dec)

    for m in _DURATION_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        u_raw = m.group(2).lower()
        unit = "days" if u_raw.startswith("day") else ("months" if u_raw.startswith("month") else "years")
        qtype = "age" if "old" in m.group(0).lower() else "duration"
        _push(m.start(), m.end(), m.group(0), dec, qtype, unit, None, Decimal("1"), dec)

    for m in _ORDINAL_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _push(m.start(), m.end(), m.group(0), dec, "ordinal", "ordinal", None, Decimal("1"), dec)

    for m in _PLAIN_NUM_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _push(m.start(), m.end(), m.group(0), dec, "other", "unitless", None, Decimal("1"), dec)

    items.sort(key=lambda x: x.start_pos)
    return items


def quantities_match(
    expected: FinancialQuantity,
    candidate: FinancialQuantity,
    *,
    allow_unitless_match: bool = False,
) -> bool:
    """Strict boundary-safe, unit-safe, currency-safe, operator-safe comparison."""
    exp_val = Decimal(expected.normalized_value)
    cand_val = Decimal(candidate.normalized_value)
    cand_raw_val = Decimal(candidate.decimal_value)

    if exp_val != cand_val:
        if not (allow_unitless_match and expected.unit == "unitless" and exp_val == cand_raw_val):
            return False

    # Currency check
    if expected.currency != candidate.currency:
        if not (allow_unitless_match and (expected.unit == "unitless" or candidate.unit == "unitless")):
            return False

    # Unit check (strictly rejects percent vs percentage_points vs x, days vs months vs years, unitless vs unitful)
    if expected.unit != candidate.unit:
        if not (allow_unitless_match and (expected.unit == "unitless" or candidate.unit == "unitless")):
            return False

    # Operator conflict check (e.g. explicit min vs explicit max)
    if expected.operator and candidate.operator:
        if {expected.operator, candidate.operator} == {"min", "max"}:
            return False

    # Attribute compatibility check (e.g. fee vs interest)
    if expected.attribute and candidate.attribute:
        if expected.attribute != candidate.attribute:
            return False

    return True


def verify_numbers_against_source(
    source_text: str,
    expected_numbers: list[str],
    *,
    allow_unitless_match: bool = False,
) -> tuple[bool, list[str]]:
    """Verify every expected numerical claim is strictly supported in source_text.

    Never uses raw substring matching (fixes '80%' in '180%', '10%' in '10 months',
    '30 days' in '30 years', and 'INR 50 crore' in 'INR 50 lakh').
    """
    if not expected_numbers:
        return True, []

    source_quantities = extract_financial_quantities(source_text)
    missing: list[str] = []

    for raw_expected in expected_numbers:
        cleaned = raw_expected.strip()
        if not cleaned:
            continue
        exp_quantities = extract_financial_quantities(cleaned)
        if not exp_quantities:
            missing.append(raw_expected)
            continue

        all_matched = all(
            any(
                quantities_match(exp_q, src_q, allow_unitless_match=allow_unitless_match)
                for src_q in source_quantities
            )
            for exp_q in exp_quantities
        )
        if not all_matched:
            missing.append(raw_expected)

    return len(missing) == 0, missing

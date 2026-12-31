"""Structured Decimal-safe numerical extractor for Indian lending policies."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

# Indian currency & unit multipliers for normalized_value (in base INR or base unit)
_UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
    "thousand": Decimal("1000"),
    "k": Decimal("1000"),
    "months": Decimal("1"),
    "month": Decimal("1"),
    "years": Decimal("12"),
    "year": Decimal("12"),
    "days": Decimal("1"),
    "day": Decimal("1"),
}

# Ordered patterns from most specific (currency/ranges/ratios/units) to plain numbers.
_CURRENCY_UNIT_RE = re.compile(
    r"(?:(?:INR|Rs\.?)\s*|₹\s*)(-?\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(crores?|lakhs?|thousand)\b)?",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(-?\d+(?:,\d+)*(?:\.\d+)?)\s*%")
_RATIO_RE = re.compile(r"(-?\d+(?:\.\d+)?)x\b", re.IGNORECASE)
_DURATION_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s+(months?|years?|days?)\b", re.IGNORECASE)
_ORDINAL_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_PLAIN_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])(-?\d+(?:,\d+)*(?:\.\d+)?)(?![A-Za-z0-9%x]|\.\d)")


def _to_decimal(num_str: str) -> Decimal | None:
    cleaned = num_str.replace(",", "").strip()
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _format_decimal(d: Decimal) -> str:
    """Format Decimal without scientific notation or trailing fractional zeros."""
    fixed = format(d, "f")
    if "." in fixed:
        fixed = fixed.rstrip("0").rstrip(".")
    return fixed or "0"


def extract_structured_numbers(text: str | None) -> list[dict[str, str]]:
    """Extract structured numerical values with Decimal normalization.

    Returns a list of dicts:
    `{"raw": ..., "value": ..., "unit": ..., "normalized_value": ...}`
    """
    if not text:
        return []

    results: list[dict[str, str]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    def _add(start: int, end: int, raw: str, value: Decimal, unit: str, norm: Decimal) -> None:
        occupied.append((start, end))
        results.append(
            {
                "raw": raw.strip(),
                "value": str(value),
                "unit": unit,
                "normalized_value": _format_decimal(norm),
            }
        )

    # 1. Currency amounts (INR / Rs. / ₹ with optional lakh/crore)
    for m in _CURRENCY_UNIT_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        scale_word = (m.group(2) or "").lower()
        mult = _UNIT_MULTIPLIERS.get(scale_word, Decimal("1"))
        unit = f"INR_{scale_word}" if scale_word else "INR"
        _add(m.start(), m.end(), m.group(0), dec, unit, dec * mult)

    # 2. Percentages
    for m in _PERCENT_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _add(m.start(), m.end(), m.group(0), dec, "%", dec)

    # 3. Financial ratios (e.g., 1.25x, 3.0x)
    for m in _RATIO_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _add(m.start(), m.end(), m.group(0), dec, "x", dec)

    # 4. Durations (months, years, days) -> normalized to months (for month/year) or days
    for m in _DURATION_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        unit_word = m.group(2).lower()
        mult = _UNIT_MULTIPLIERS.get(unit_word, Decimal("1"))
        norm_unit = "months" if unit_word.startswith(("month", "year")) else "days"
        _add(m.start(), m.end(), m.group(0), dec, norm_unit, dec * mult)

    # 5. Ordinals (e.g., 10th)
    for m in _ORDINAL_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _add(m.start(), m.end(), m.group(0), dec, "ordinal", dec)

    # 6. Plain integers, decimals, and negative numbers
    for m in _PLAIN_NUM_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        dec = _to_decimal(m.group(1))
        if dec is None:
            continue
        _add(m.start(), m.end(), m.group(0), dec, "number", dec)

    return results


def verify_numbers_against_source(
    source_text: str,
    expected_numbers: list[str],
) -> tuple[bool, list[str]]:
    """Check that every expected numerical string is preserved in source_text.

    Matches either exact substring or normalized numeric value + compatible unit.
    Returns `(all_preserved, missing_numbers)`.
    """
    if not expected_numbers:
        return True, []

    source_extracted = extract_structured_numbers(source_text)
    source_raw_lower = {item["raw"].lower() for item in source_extracted}
    source_norm_values = {item["normalized_value"] for item in source_extracted}
    source_values = {item["value"] for item in source_extracted}

    missing: list[str] = []
    for target in expected_numbers:
        t_clean = target.strip()
        if not t_clean:
            continue
        if t_clean.lower() in source_text.lower() or t_clean.lower() in source_raw_lower:
            continue
        target_extracted = extract_structured_numbers(t_clean)
        if target_extracted:
            t_item = target_extracted[0]
            if (
                t_item["normalized_value"] in source_norm_values
                or t_item["value"] in source_values
            ):
                continue
        missing.append(target)

    return len(missing) == 0, missing

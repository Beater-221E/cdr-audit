"""Check explicit calendar-date claims without treating formatting as truth.

Future writers can call validate_summary_dates after their existing JSON/source-ID
parser. Only status='contradicted' establishes a date-support failure; needs_review
is unresolved, not a false date. Neither verified nor no_explicit_date establishes
overall semantic fidelity, event ordering, or item-date association. Bare years
are deliberately not interpreted because product titles/model numbers contain them.
This module is NOT installed into the frozen v3 experiment.
"""
from datetime import date, datetime, timezone
import re

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH = "(?:" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + ")"
_PATTERNS = (
    ("day", re.compile(r"(?<!\d)(?P<year>\d{4})-(?P<month>\d{1,2})-(?P<day>\d{1,2})(?!\d)")),
    ("day", re.compile(r"\b(?P<month>" + _MONTH + r")\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:\s*,\s*|\s+)(?P<year>\d{4})\b", re.I)),
    ("day", re.compile(r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<month>" + _MONTH + r")\.?(?:\s*,\s*|\s+)(?P<year>\d{4})\b", re.I)),
    ("month", re.compile(r"\b(?P<month>" + _MONTH + r")\.?\s+(?P<year>\d{4})\b", re.I)),
)
_UNRESOLVED = re.compile(
    r"(?<!\d)\d{1,2}[/-]\d{1,2}[/-]\d{4}(?!\d)"
    + r"|\b" + _MONTH + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I)


def validate_summary_dates(text, facts):
    """Return verified/contradicted/needs_review/no_explicit_date plus evidence.

    Exact dates must occur in the source UTC dates. Month-level claims must occur
    in source UTC months, so 'July 2017 to July 2019' validates both endpoints.
    Recognized dates are normalized for checking only; generated text is untouched.
    Numeric slash dates are unresolved because month/day convention is unspecified.
    Date-like product-title expressions and temporal relationships still need review.
    """
    if not isinstance(text, str):
        raise TypeError("summary text must be a string")
    day_sources, month_sources = {}, {}
    for fact in facts:
        moment = datetime.fromtimestamp(fact["timestamp"], timezone.utc)
        day = moment.date().isoformat()
        month = day[:7]
        day_sources.setdefault(day, []).append(fact.get("fact_id"))
        month_sources.setdefault(month, []).append(fact.get("fact_id"))
    remaining = text
    claims = []
    for granularity, pattern in _PATTERNS:
        matches = list(pattern.finditer(remaining))
        for match in matches:
            raw_month = match.group("month")
            month = int(raw_month) if raw_month.isdigit() else _MONTHS[raw_month.lower()]
            year = int(match.group("year"))
            try:
                normalized = date(year, month, int(match.group("day")) if granularity == "day" else 1).isoformat()
                if granularity == "month":
                    normalized = normalized[:7]
                sources = (day_sources if granularity == "day" else month_sources).get(normalized, [])
                reason = "supported_by_source_calendar_units" if sources else "absent_from_source_calendar_units"
            except ValueError:
                normalized, sources, reason = None, [], "invalid_calendar_date"
            claims.append({"text": text[match.start():match.end()], "start": match.start(),
                           "end": match.end(), "granularity": granularity, "normalized": normalized,
                           "supported": bool(sources), "supporting_fact_ids": sources, "reason": reason})
        for match in reversed(matches):
            remaining = remaining[:match.start()] + " " * (match.end() - match.start()) + remaining[match.end():]
    unresolved = [{"text": text[m.start():m.end()], "reason": "date_form_ambiguous_or_incomplete"}
                  for m in _UNRESOLVED.finditer(remaining)]
    status = ("contradicted" if any(not c["supported"] for c in claims) else
              "needs_review" if unresolved else "verified" if claims else "no_explicit_date")
    return {"status": status, "claims": sorted(claims, key=lambda c: c["start"]),
            "unresolved": unresolved, "text_rewritten": False,
            "limitation": "Calendar-unit membership only: not item-date binding, chronology, bare years, or overall factuality."}

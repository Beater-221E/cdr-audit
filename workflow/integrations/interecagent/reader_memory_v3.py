"""Independent date-grounded writer repair; frozen v2 reader and facts stay unchanged."""
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path
import re
import traceback

import reader_memory_run as r

_summary_messages = r.summary_messages
_strict_summary = r.strict_summary
_make_manifest = r.make_manifest
SUMMARY_CAP = 1024
DATE_POLICY = "writer-only copy: epoch timestamp -> timestamp_utc ISO seconds and date_utc YYYY-MM-DD; reader LF and fixture unchanged"
_ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_NON_ISO_DATE = re.compile(
    r"(?<!\d)(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}/\d{1,2}/\d{1,2}|\d{4}-\d{1,2}-\d{1,2})(?!\d)"
    + r"|\b" + _MONTH + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"
    + r"|\b\d{1,2}(?:st|nd|rd|th)?\s+" + _MONTH + r"\.?(?:,?\s+\d{4})?\b"
    + r"|\b" + _MONTH + r"\.?\s+\d{4}\b", re.IGNORECASE)


def utc_time(fact):
    return datetime.fromtimestamp(fact["timestamp"], timezone.utc)


def rendered_facts(facts):
    result = []
    for fact in facts:
        copied = dict(fact)
        copied.pop("timestamp")
        moment = utc_time(fact)
        copied["timestamp_utc"] = moment.isoformat(timespec="seconds")
        copied["date_utc"] = moment.date().isoformat()
        result.append(copied)
    return result


def summary_messages(facts):
    messages = _summary_messages(rendered_facts(facts))
    messages[0]["content"] += (
        " All supplied facts concern this one user, not multiple users or customers."
        " Dates have already been converted deterministically to UTC. If mentioning a date,"
        " copy its supplied date_utc exactly in YYYY-MM-DD format; otherwise omit dates."
        " Do not convert dates or timestamps mentally, introduce other dates, or use named-month"
        " or slash-separated date formats. Keep product-title years separate from interaction dates."
        " Preserve each item's own rating when grouping products: never include a 4.0-rated item"
        " in a group described as all rated 5.0. A deterministic rating histogram is provided;"
        " use it for any total or rating-count claim, and omit counts if they are unnecessary."
    )
    histogram = dict(sorted(Counter(str(float(f["rating"])) for f in facts).items()))
    messages[1]["content"] += "\nDeterministic rating histogram (counts of history interactions, not distinct products):\n" + r.canonical(histogram)
    return messages


def strict_summary(text, facts, finish_reason):
    result = _strict_summary(text, facts, finish_reason)
    value = result.get("value")
    if not isinstance(value, dict) or not isinstance(value.get("summary_text"), str):
        return result
    summary = value["summary_text"]
    allowed = {utc_time(f).date().isoformat() for f in facts}
    dates = _ISO_DATE.findall(summary)
    if any(day not in allowed for day in dates):
        result["errors"].append("unsupported_iso_date")
    without_iso = _ISO_DATE.sub(" ", summary)
    if _NON_ISO_DATE.search(without_iso):
        result["errors"].append("unsupported_date_format")
    result["valid"] = not result["errors"]
    result["date_validation"] = {
        "mode": "ISO calendar-date membership; non-ISO explicit dates rejected",
        "dates_found": dates,
        "limitation": "Does not verify date-to-product association or bare product/interaction years; semantic review still required",
    }
    return result


def make_manifest(args, rows):
    value = _make_manifest(args, rows)
    path = Path(__file__).resolve()
    value["schema"] = "controlled_reader_memory_v3_date_grounded_writer"
    value["source_hashes"][str(path.relative_to(r.ROOT))] = r.file_hash(path)
    value["writer_repair"] = {
        "date_rendering": DATE_POLICY,
        "rating_support": "Deterministic interaction-rating histogram; instruct item-rating correspondence; no claim of automatic semantic verification",
        "summary_max_tokens": SUMMARY_CAP,
        "date_validation": "ISO date must occur in source dates; explicit non-ISO dates rejected; bare years are not rejected",
        "original_v2_results": "preserved; new output directories required",
        "reader_prompt_and_parsers": "unchanged",
        "reason": "Observed timestamp conversion factual errors and 512-token source-ID-list truncation; not recommendation quality",
    }
    return value


def install():
    r.summary_messages = summary_messages
    r.strict_summary = strict_summary
    r.make_manifest = make_manifest
    r.SUMMARY_CAP = SUMMARY_CAP


if __name__ == "__main__":
    install()
    args = r.parser().parse_args()
    try:
        r.run(args)
    except Exception as exc:
        if args.output_dir.exists():
            r.append(args.output_dir / "statuses.jsonl", {
                "status": "shard_stopped", "error_type": type(exc).__name__, "error": str(exc),
                "finished_utc": r.now(), "traceback": traceback.format_exc(),
            })
        print(r.canonical({"status": "shard_stopped", "error_type": type(exc).__name__, "error": str(exc)}), flush=True)
        raise SystemExit(2)

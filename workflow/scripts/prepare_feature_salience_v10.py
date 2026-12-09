#!/usr/bin/env python3
"""Prepare a label-blind, development-only feature-salience technical pilot.

No model calls. Feature extraction sees only the already rendered history and
candidate title/category strings. Labels are written separately after selection.
The output is exploratory development data, not a new confirmation cohort.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = "feature-salience-v10-dev-pilot-20261109"
WORD = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{4,}(?![A-Za-z0-9])")
# Fixed before observing pilot responses or target labels. A word occurring in
# a displayed title is permitted even when it happens to name a manufacturer;
# separate brand/description/full unrendered category fields are never read.
STOPWORDS = frozenset("""
about above after again against also among another around back been before
being below between both could does doing down during each either else even
every from further have having here hers herself himself into itself just
like made make many more most much must myself near never next only other
ours ourselves over same should some such than that their theirs them
themselves then there these they this those through under until upon used
using very want were what when where which while whom will with without
would your yours yourself yourselves title category categories unknown
electronics electronic accessories accessory clothing shoes jewelry sports
outdoors automotive beauty personal care home kitchen office products
product item items music movies books games toys entertainment industrial
scientific computers computer supplies tools improvement garden patio
standard quality premium original official genuine brand brands package
pack packs piece pieces count counts inch inches millimeter millimeters
centimeter centimeters meter meters ounce ounces pound pounds size sizes
model models edition version series number numbers feature features
""".split())


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_key(*parts: object) -> str:
    return sha_bytes("|".join([SEED, *map(str, parts)]).encode())


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load(path: Path):
    return json.loads(path.read_text())


def visible_word_matches(text: str):
    """Exclude words ending at the renderer's title/category hard-cut boundary.

    Only the visible string is inspected. Conservatively discard even a complete
    word when it touches a saturated field boundary; never recover hidden text.
    """
    saturated_ends = set()
    title, sep, category = text.rpartition(" [")
    if sep and category.endswith("]"):
        category = category[:-1]
        if len(title) >= 90:
            saturated_ends.add(len(title))
        if len(category) >= 50:
            saturated_ends.add(len(text) - 1)
    elif len(text) >= 90:
        saturated_ends.add(len(text))
    return [m for m in WORD.finditer(text)
            if m.group().lower() not in STOPWORDS and m.end() not in saturated_ends]


def words(text: str) -> set[str]:
    return {m.group().lower() for m in visible_word_matches(text)}


def rid(row: dict) -> str:
    return str(row.get("request_id", row.get("id")))


def pair_features(features: list[dict]) -> tuple[dict, dict] | None:
    """No outcomes or labels accepted. Preserve support/hash ordering."""
    if not features:
        return None
    a = features[0]
    for b in features[1:]:
        if set(a["candidate_match_ids"]) != set(b["candidate_match_ids"]):
            return a, b
    return None


def prepare_case(request_id: str, user_id: str, domain: str,
                 history: list[dict], cutoff: float, candidates: list[str],
                 aliases: dict[str, str], occurrence: dict,
                 text_index: dict[str, str], full_scores: dict) -> tuple[dict, dict]:
    """Arguments intentionally omit target identity and all recommendation outcomes."""
    assert len(candidates) == 50 and len(set(candidates)) == 50, request_id
    assert set(aliases) == set(candidates), request_id
    assert len(set(aliases.values())) == 50, request_id
    assert set(occurrence["candidate_text_keys"]) == set(candidates), request_id
    candidate_text = {i: text_index[occurrence["candidate_text_keys"][i]]
                      for i in candidates}
    candidate_terms = {i: words(t) for i, t in candidate_text.items()}
    events = occurrence["events"]
    facts = "\n".join(e["line"] for e in events)
    metadata_spans, positive_spans, provenance = [], [], []
    support: dict[str, set[str]] = collections.defaultdict(set)
    term_spans: dict[str, list[list[int]]] = collections.defaultdict(list)
    cursor = 0
    seen_event_indices = set()
    for event in events:
        index = int(event["history_event_index"])
        assert index not in seen_event_indices, (request_id, index)
        seen_event_indices.add(index)
        raw = history[index]
        assert str(raw["item_id"]) == str(event["item_id"]), request_id
        assert float(raw["timestamp"]) < float(cutoff), request_id
        line, metadata = event["line"], event["visible_metadata"]
        assert isinstance(line, str) and isinstance(metadata, str), request_id
        # Do not guess a mapping from altered/normalized metadata to prompt text.
        local_start = line.find(metadata)
        assert metadata and local_start >= 0, (request_id, index, "metadata_not_literal")
        assert line.find(metadata, local_start + 1) < 0, (request_id, index, "ambiguous_metadata")
        start, end = cursor + local_start, cursor + local_start + len(metadata)
        assert facts[start:end] == metadata
        metadata_spans.append([start, end])
        positive = float(raw["rating"]) >= 4
        if positive:
            positive_spans.append([start, end])
            for match in visible_word_matches(metadata):
                term = match.group().lower()
                if term in STOPWORDS:
                    continue
                support[term].add(str(raw["item_id"]))
                term_spans[term].append([start + match.start(), start + match.end()])
        provenance.append({"history_event_index": index, "item_id": str(raw["item_id"]),
                           "rating": float(raw["rating"]), "positive": positive,
                           "metadata_span": [start, end],
                           "line_sha256": sha_bytes(line.encode())})
        cursor += len(line) + 1

    all_features = []
    for term, ids in support.items():
        matches = [i for i in candidates if term in candidate_terms[i]]
        if not 2 <= len(matches) <= 25:
            continue
        all_features.append({"term": term, "positive_support": len(ids),
                             "positive_item_ids": sorted(ids),
                             "spans": term_spans[term],
                             "candidate_match_ids": matches,
                             "candidate_match_aliases": [aliases[i] for i in matches],
                             "selection_hash": stable_key(request_id, term)})
    all_features.sort(key=lambda f: (-f["positive_support"], f["selection_hash"]))
    supported = [f for f in all_features if f["positive_support"] >= 2]
    pair = pair_features(supported)
    support1_pair = pair_features(all_features)
    overlap = None
    if pair:
        am, bm = set(pair[0]["candidate_match_ids"]), set(pair[1]["candidate_match_ids"])
        overlap = {"both": sorted(am & bm), "only_A": sorted(am - bm),
                   "only_B": sorted(bm - am), "neither": sorted(set(candidates) - am - bm)}
    if not support:
        reason = "no_positive_visible_feature"
    elif not any(len(v) >= 2 for v in support.values()):
        reason = "no_feature_with_two_positive_unique_items"
    elif not supported:
        reason = "no_supported_feature_with_candidate_match_count_2_to_25"
    elif pair is None:
        reason = "no_two_supported_features_with_different_candidate_match_sets"
    else:
        reason = "eligible"
    direct = full_scores["ranking"]
    raw_scores = full_scores["raw_scores"]
    display_scores = full_scores["display_scores"]
    assert set(raw_scores) == set(candidates), request_id
    assert set(display_scores) == set(candidates), request_id
    assert set(direct) == set(candidates), request_id
    case = {"request_id": request_id, "user_id": user_id, "domain": domain,
            "phase": "development_technical_pilot", "history_text": facts,
            "history_text_sha256": sha_bytes(facts.encode()),
            "history_event_count": len(history), "visible_event_count": len(events),
            "visible_positive_unique_items": len({p["item_id"] for p in provenance if p["positive"]}),
            "positive_history_metadata_spans": positive_spans,
            "all_history_metadata_spans": metadata_spans,
            "span_coordinate_system": "zero_based_unicode_codepoints_end_exclusive_relative_to_history_text",
            "history_provenance": provenance,
            "features": {"A": pair[0], "B": pair[1]} if pair else {},
            "candidate_feature_overlap": overlap,
            "candidates": candidates, "candidate_aliases": aliases,
            "candidate_text": candidate_text, "full_raw_scores": raw_scores,
            "full_display_scores": display_scores, "direct_ranking": direct,
            "candidate_order_sha256": sha_bytes(json.dumps(candidates).encode()),
            "selection_hash": stable_key(request_id), "selection_reason": reason}
    census = {"request_id": request_id, "domain": domain,
              "history_length": len(history), "visible_event_count": len(events),
              "positive_unique_items": case["visible_positive_unique_items"],
              "positive_feature_count": len(support),
              "candidate_distinct_feature_count_support1": len(all_features),
              "candidate_distinct_feature_count_support2": len(supported),
              "eligible_support1": support1_pair is not None,
              "eligible_support2": pair is not None, "reason": reason,
              "selected_features": case["features"],
              "candidate_feature_overlap_counts": {k: len(v) for k, v in overlap.items()} if overlap else None,
              "candidate_eligible_features": [{k: v for k, v in f.items()
                                                if k not in {"spans", "positive_item_ids"}}
                                               for f in all_features]}
    return case, census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("runs/feature_salience_v10/prepared"))
    parser.add_argument("--pilot-size", type=int, default=16)
    parser.add_argument("--census-only", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.pilot_size <= 96
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    paths = {"requests": root / "runs/evidence_coverage_v7/prepared/development/requests.json",
             "scores": root / "runs/evidence_coverage_v7/scored/development/scores.json",
             "occurrences": root / "runs/evidence_complement_v8/matched_dense/occurrences.json",
             "texts": root / "runs/evidence_complement_v8/matched_dense/texts.json"}
    requests = load(paths["requests"])
    assert isinstance(requests, list) and len(requests) == 96
    request_ids = {rid(r) for r in requests}
    assert len(request_ids) == len(requests)
    occurrence_rows = load(paths["occurrences"])
    occurrences = {rid(o): o for o in occurrence_rows if rid(o) in request_ids}
    assert set(occurrences) == request_ids
    texts = {t["key"]: t["text"] for t in load(paths["texts"])}
    scores = load(paths["scores"])
    cases, census = [], []
    for row in requests:
        request_id = rid(row)
        case, record = prepare_case(
            request_id=request_id, user_id=str(row["user_id"]),
            domain=str(row.get("domain", row.get("target_domain"))),
            history=row["history"], cutoff=float(row["target_timestamp"]),
            candidates=row["candidates"], aliases=row["candidate_aliases"],
            occurrence=occurrences[request_id], text_index=texts,
            full_scores=scores[request_id]["full"])
        cases.append(case)
        census.append(record)
    eligible = sorted([c for c in cases if c["selection_reason"] == "eligible"],
                      key=lambda c: c["selection_hash"])
    selected = eligible[:args.pilot_size]
    domains = sorted({r["domain"] for r in census})
    summary = {"status": "development_census_complete", "total": len(census),
               "eligible_support1": sum(r["eligible_support1"] for r in census),
               "eligible_support2": len(eligible), "requested_pilot_size": args.pilot_size,
               "selected_pilot_size": len(selected),
               "reason_counts": dict(collections.Counter(r["reason"] for r in census)),
               "domain_counts": {d: {"total": sum(r["domain"] == d for r in census),
                                      "eligible_support1": sum(r["domain"] == d and r["eligible_support1"] for r in census),
                                      "eligible_support2": sum(r["domain"] == d and r["eligible_support2"] for r in census),
                                      "pilot": sum(r["domain"] == d for r in selected)} for d in domains}}
    history_bins = {"1_to_5": (1, 5), "6_to_10": (6, 10),
                    "11_to_20": (11, 20), "21_plus": (21, float("inf"))}
    summary["history_length_counts"] = {
        name: {"total": sum(lo <= r["history_length"] <= hi for r in census),
               "eligible_support1": sum(lo <= r["history_length"] <= hi and r["eligible_support1"] for r in census),
               "eligible_support2": sum(lo <= r["history_length"] <= hi and r["eligible_support2"] for r in census)}
        for name, (lo, hi) in history_bins.items()}
    protocol = {"schema": "feature_salience_v10_preparation_v1",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": "development_only_exploratory_technical_pilot",
                "seed": SEED, "pilot_size_requested": args.pilot_size,
                "selector": "visible ASCII unigram, length>=4, saturated title90/category50 boundary tokens excluded; positive unique-item support descending, SHA tie; A first, B first differing candidate-match set",
                "pre_inference_rendering_correction": "Initial metadata audit found truncated category fragments such as 'writi'; generic saturated-field boundary exclusion added before any model responses or target evaluation. Original artifacts retained in initial_rendering_audit/.",
                "minimum_positive_rating": 4, "minimum_unique_positive_support": 2,
                "candidate_match_count": [2, 25], "pilot_sampling": "request SHA ascending among eligible",
                "feature_sources": ["already visible history title/category metadata", "already visible candidate title/category metadata"],
                "forbidden_sources": ["target identity", "target outcome", "reserve labels/predictions", "unrendered metadata", "independent brand/description fields"],
                "history_rendering": "all exact matched_dense occurrence event lines, original order, newline join; no new history truncation",
                "steering_spans": "feature occurrences only inside rating>=4 history metadata; never candidate text or CF scores",
                "lexical_features_are_not_validated_semantic_factors": True,
                "no_confirmation_claim": True, "stopwords": sorted(STOPWORDS),
                "input_sha256": {k: sha_bytes(p.read_bytes()) for k, p in paths.items()},
                "script_sha256": sha_bytes(Path(__file__).read_bytes())}
    dump(output / "census.json", {"summary": summary, "requests": census})
    dump(output / "protocol.json", protocol)
    if not args.census_only:
        # Outcomes are accessed only after the outcome-free selector has finished.
        selected_ids = {c["request_id"] for c in selected}
        labels = {rid(r): {"target_id": r["target_id"],
                           "target_alias": r["candidate_aliases"][r["target_id"]]}
                  for r in requests if rid(r) in selected_ids}
        assert len(labels) == len(selected)
        dump(output / "requests.json", selected)
        dump(output / "labels.json", labels)
        dump(output / "eligible_requests.json", eligible)
        dump(output / "manifest.json", {
            **summary, "status": "prepared_development_technical_pilot",
            "selected_request_ids": [c["request_id"] for c in selected],
            "artifacts_sha256": {name: sha_bytes((output / name).read_bytes())
                                 for name in ["census.json", "protocol.json", "requests.json", "labels.json", "eligible_requests.json"]},
            "new_model_calls": 0, "reserve_labels_read": False,
            "selection_does_not_receive_target_identity": True})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

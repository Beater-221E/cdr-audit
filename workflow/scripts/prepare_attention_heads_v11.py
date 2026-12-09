#!/usr/bin/env python3
"""Prepare v11 head-selection development and previously used v8 validation data.

No LLM calls. This reuses the v10 visible lexical parser without changing its
source or artifacts. Target identity is excluded from the feature selector.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = "attention-heads-v11-validation-20261109"


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def key(*parts) -> str:
    return sha("|".join([SEED, *map(str, parts)]).encode())


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")


def inflection_equivalent(a, b):
    """Conservative lexical singular/plural exclusion, not semantic equivalence."""
    def variants(term):
        return {term, term+"s", term+"es", term[:-1]+"ies" if term.endswith("y") else term}
    return a in variants(b) or b in variants(a)


def pair_features(features):
    if not features:
        return None
    a = features[0]
    for b in features[1:]:
        if (not inflection_equivalent(a["term"], b["term"])
                and set(a["candidate_match_ids"]) != set(b["candidate_match_ids"])):
            return a, b
    return None


def make_view(case, kind):
    view = copy.deepcopy(case)
    source_id = case["request_id"]
    candidates = list(case["candidates"])
    if kind == "hash_permuted":
        candidates.sort(key=lambda item: key("candidate_order", source_id, item))
        assert candidates != case["candidates"]
    aliases = {item: f"C{index+1:02d}" for index, item in enumerate(candidates)}
    view.update({"request_id": source_id+"::"+kind, "source_request_id": source_id,
                 "candidate_view": kind, "candidates": candidates,
                 "candidate_aliases": aliases,
                 "candidate_order_sha256": sha(json.dumps(candidates).encode())})
    for feature in view["features"].values():
        members = set(feature["candidate_match_ids"])
        feature["candidate_match_ids"] = [item for item in candidates if item in members]
        feature["candidate_match_aliases"] = [aliases[item] for item in feature["candidate_match_ids"]]
    assert view["history_text_sha256"] == case["history_text_sha256"]
    assert view["full_raw_scores"] == case["full_raw_scores"]
    assert view["full_display_scores"] == case["full_display_scores"]
    assert view["direct_ranking"] == case["direct_ranking"]
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("runs/attention_heads_v11/prepared"))
    parser.add_argument("--validation-size", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int, default=6144)
    parser.add_argument("--census-only", action="store_true")
    args = parser.parse_args()
    assert 1 <= args.validation_size <= 64
    assert args.max_input_tokens == 6144, "Length eligibility is frozen before selection"
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root/args.output
    paths = {
        "v10_parser": root/"scripts/prepare_feature_salience_v10.py",
        "v10_development_cases": root/"runs/feature_salience_v10/prepared/requests.json",
        "v7_development_requests": root/"runs/evidence_coverage_v7/prepared/development/requests.json",
        "v8_reserve_membership": root/"runs/evidence_complement_v8/prepared/confirmation_reserve.json",
        "pool_requests": root/"runs/evidence_coverage_v7/prepared/confirmation_pool/requests.json",
        "pool_scores": root/"runs/evidence_coverage_v7/scored/confirmation_pool/scores.json",
        "occurrences": root/"runs/evidence_complement_v8/matched_dense/occurrences.json",
        "texts": root/"runs/evidence_complement_v8/matched_dense/texts.json",
        "v10_prompt_renderer": root/"scripts/run_feature_salience_v10.py",
        "tokenizer": root/"data/models/Qwen2.5-7B-Instruct/tokenizer.json",
        "tokenizer_config": root/"data/models/Qwen2.5-7B-Instruct/tokenizer_config.json",
    }
    if (output/"manifest.json").exists():
        frozen = load(output/"manifest.json")
        for name, expected in frozen["artifacts_sha256"].items():
            assert sha((output/name).read_bytes()) == expected, ("frozen_artifact_changed", name)
        frozen_protocol = load(output/"protocol.json")
        assert frozen_protocol["script_sha256"] == sha(Path(__file__).read_bytes()), "Preparer changed after freeze; use a new output directory"
        assert frozen_protocol["input_sha256"] == {name: sha(path.read_bytes()) for name, path in paths.items()}, "Source changed after freeze"
        print(json.dumps({"status": "already_prepared_integrity_verified", "validation_selected_users": frozen["validation_selected_users"]}, indent=2))
        return
    spec = importlib.util.spec_from_file_location("v10_frozen_visible_parser", paths["v10_parser"])
    v10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v10)
    # Explicit, process-local dependency injection. No v10 source is modified.
    v10.pair_features = pair_features
    renderer_spec = importlib.util.spec_from_file_location("v10_frozen_prompt_renderer", paths["v10_prompt_renderer"])
    renderer = importlib.util.module_from_spec(renderer_spec)
    renderer_spec.loader.exec_module(renderer)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(paths["tokenizer"].parent, local_files_only=True)
    def token_counts(case):
        counts = {}
        for kind in ["original", "hash_permuted"]:
            view = make_view(case, kind)
            for arm in ["sham", "repeat_A", "repeat_B"]:
                user, _ = renderer.prompt(view, arm)
                text = tokenizer.apply_chat_template(
                    [{"role": "system", "content": renderer.SYSTEM}, {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True)
                counts[kind+"/"+arm] = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        return counts
    development = load(paths["v10_development_cases"])
    assert len(development) == 16
    dev_users = {case["user_id"] for case in development}
    assert len(dev_users) == 16
    for case in development:
        assert not inflection_equivalent(case["features"]["A"]["term"], case["features"]["B"]["term"])
        assert case["visible_event_count"] == case["history_event_count"]
        case["phase"] = "development_head_selection"
        case["prompt_token_counts"] = token_counts(case)
        case["maximum_prompt_tokens"] = max(case["prompt_token_counts"].values())
        assert case["maximum_prompt_tokens"] <= args.max_input_tokens
    reserve_rows = load(paths["v8_reserve_membership"])
    reserve_ids = {row["request_id"] for row in reserve_rows}
    assert len(reserve_rows) == len(reserve_ids) == 563
    pool = {v10.rid(row): row for row in load(paths["pool_requests"])}
    scores = load(paths["pool_scores"])
    occurrences = {v10.rid(row): row for row in load(paths["occurrences"]) if v10.rid(row) in reserve_ids}
    texts = {row["key"]: row["text"] for row in load(paths["texts"])}
    census, eligible = [], []
    for request_id in sorted(reserve_ids):
        if request_id not in pool or request_id not in scores or request_id not in occurrences:
            census.append({"request_id": request_id, "eligible": False, "reason": "missing_frozen_asset"})
            continue
        row = pool[request_id]
        case, record = v10.prepare_case(
            request_id=request_id, user_id=str(row["user_id"]),
            domain=str(row.get("domain", row.get("target_domain"))),
            history=row["history"], cutoff=float(row["target_timestamp"]),
            candidates=row["candidates"], aliases=row["candidate_aliases"],
            occurrence=occurrences[request_id], text_index=texts,
            full_scores=scores[request_id]["full"])
        reason = record["reason"]
        lexical_eligible = reason == "eligible"
        if reason == "no_two_supported_features_with_different_candidate_match_sets":
            reason = "no_two_supported_distinct_noninflection_features"
        if case["user_id"] in dev_users:
            reason = "user_overlaps_development"
        elif case["visible_event_count"] != case["history_event_count"]:
            reason = "visible_history_incomplete"
        counts = token_counts(case) if reason == "eligible" else {}
        maximum_tokens = max(counts.values()) if counts else None
        if maximum_tokens is not None and maximum_tokens > args.max_input_tokens:
            reason = "prompt_exceeds_6144_tokens_no_truncation"
        record.update({"eligible": reason == "eligible", "reason": reason,
                       "lexical_eligible": lexical_eligible,
                       "maximum_prompt_tokens": maximum_tokens, "prompt_token_counts": counts,
                       "user_id": case["user_id"], "selection_hash_v11": key("request", request_id)})
        census.append(record)
        if reason == "eligible":
            case["phase"] = "validation_previously_used_v8_reserve"
            case["prompt_token_counts"] = counts
            case["maximum_prompt_tokens"] = maximum_tokens
            case["selection_hash_v11"] = record["selection_hash_v11"]
            eligible.append(case)
    eligible.sort(key=lambda case: case["selection_hash_v11"])
    one_per_user = {}
    for case in eligible:
        one_per_user.setdefault(case["user_id"], case)
    ordered_users = sorted(one_per_user, key=lambda user: key("user", user))
    selected = [one_per_user[user] for user in ordered_users[:args.validation_size]]
    selected_users = {case["user_id"] for case in selected}
    assert not selected_users & dev_users
    assert len(selected_users) == len(selected)
    summary = {
        "total_reserve_requests": len(census), "eligible_requests": len(eligible),
        "total_reserve_users": len({str(pool[r]["user_id"]) for r in reserve_ids if r in pool}),
        "lexical_eligible_requests": sum(r.get("lexical_eligible", False) for r in census),
        "lexical_eligible_users": len({r["user_id"] for r in census if r.get("lexical_eligible", False)}),
        "token_limit_eligible_requests": len(eligible),
        "maximum_input_tokens_limit": args.max_input_tokens,
        "eligible_unique_users": len({c["user_id"] for c in eligible}),
        "development_requests": len(development), "development_unique_users": len(dev_users),
        "validation_selected_requests": len(selected), "validation_selected_users": len(selected_users),
        "user_overlap": 0, "reason_counts": dict(Counter(r["reason"] for r in census)),
        "reason_unique_user_counts": {reason: len({r["user_id"] for r in census if r["reason"] == reason and "user_id" in r})
                                      for reason in sorted({r["reason"] for r in census})},
        "development_overlap_excluded_requests": sum(r["reason"] == "user_overlaps_development" for r in census),
        "development_overlap_excluded_users": len({r["user_id"] for r in census if r["reason"] == "user_overlaps_development"}),
        "eligible_duplicate_user_requests_not_taken": len(eligible)-len(one_per_user),
        "eligible_users_not_selected_by_hash": len(one_per_user)-len(selected),
        "domains": {d: {"total": sum(r.get("domain") == d for r in census),
                         "eligible": sum(c["domain"] == d for c in eligible),
                         "lexical_eligible": sum(r.get("domain") == d and r.get("lexical_eligible", False) for r in census),
                         "selected": sum(c["domain"] == d for c in selected)}
                    for d in sorted({c["domain"] for c in eligible})},
        "history_length": {name: {"n": len(values), "mean": statistics.mean(values) if values else None,
                                   "median": statistics.median(values) if values else None}
                           for name, values in {
                               "reserve_all": [r["history_length"] for r in census if "history_length" in r],
                               "reserve_eligible": [c["history_event_count"] for c in eligible],
                               "validation_selected": [c["history_event_count"] for c in selected],
                               "development": [c["history_event_count"] for c in development]}.items()},
    }
    protocol = {
        "schema": "attention_heads_v11_preparation_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "development_and_reused_v8_validation_prepared", "seed": SEED,
        "development": "Frozen v10 selected 16; A/B and all visible facts unchanged",
        "validation": "From563 previously used v8 reserve requests: apply lexical/full-history/user-disjoint/token-length eligibility; take lowest request hash per user; then take up to64 users by independent user hash. No outcome-dependent selection.",
        "validation_is_new_final_holdout": False,
        "feature_rules": "Same v10 visible lexical parsing, positive rating>=4 unique-item support>=2, candidate matches2..25, different A/B sets, exclude title90/category50 boundary fragments",
        "predeclared_v11_clarification": "Exclude simple A/B singular-plural variants (s, es, y-to-ies); frozen development16 already satisfy. No semantic orthogonality claim.",
        "feature_tie_hash": v10.SEED, "candidate_views": ["original", "hash_permuted"],
        "candidate_alias_rule": "Reassign C01..C50 according to each view's display order; identical view shared by all intervention arms",
        "scores_and_item_content_unchanged_across_views": True,
        "time_check": "Every visible event timestamp strictly before prediction cutoff; require all history events visible",
        "token_eligibility_before_hash_selection": "For both original and permuted views, use exact v10 prompt and Qwen2.5-7B chat template to count sham/repeat_A/repeat_B tokens; maximum<=6144; do not truncate history",
        "forbidden_selection_inputs": ["target identity", "recommendation outputs", "quality metrics"],
        "new_model_calls": 0,
        "input_sha256": {name: sha(path.read_bytes()) for name, path in paths.items()},
        "script_sha256": sha(Path(__file__).read_bytes()),
    }
    write(output/"census.json", {"summary": summary, "requests": census})
    write(output/"protocol.json", protocol)
    if not args.census_only:
        dev_views = [make_view(case, kind) for case in development for kind in ["original", "hash_permuted"]]
        val_views = [make_view(case, kind) for case in selected for kind in ["original", "hash_permuted"]]
        # Label identity is first accessed here, after eligibility and sampling.
        dev_raw = {v10.rid(row): row for row in load(paths["v7_development_requests"])}
        case_labels = {case["request_id"]: {"target_id": (dev_raw if case["request_id"] in dev_raw else pool)[case["request_id"]]["target_id"]}
                       for case in development+selected}
        labels = {view["request_id"]: {"target_id": case_labels[view["source_request_id"]]["target_id"],
                                      "target_alias": view["candidate_aliases"][case_labels[view["source_request_id"]]["target_id"]]}
                  for view in dev_views+val_views}
        payloads = {"development_requests.json": development, "validation_requests.json": selected,
                    "development_views.json": dev_views, "validation_views.json": val_views,
                    "case_labels.json": case_labels, "labels.json": labels}
        for name, value in payloads.items():
            write(output/name, value)
        write(output/"manifest.json", {"status": "prepared_no_model_calls", **summary,
                                      "selected_validation_request_ids": [c["request_id"] for c in selected],
                                      "artifacts_sha256": {name: sha((output/name).read_bytes())
                                                           for name in list(payloads)+["census.json", "protocol.json"]}})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

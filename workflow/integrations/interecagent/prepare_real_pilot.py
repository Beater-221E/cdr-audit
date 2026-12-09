#!/usr/bin/env python3
"""Freeze an outcome-blind 16-user exploratory adapter pilot from real v7 data.

This copies existing frozen SVD scores. It does not run a recommender, LLM or GPU,
and does not reproduce the official Beauty checkpoint's quality metrics.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
SEED = "interecagent-real-pilot-v1"
PER_DOMAIN = 8


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def select_ids(identity_rows):
    """The selection function receives only request_id and domain, never labels."""
    assert all(set(row) == {"request_id", "domain"} for row in identity_rows)
    selected = []
    for domain in sorted({row["domain"] for row in identity_rows}):
        group = [row for row in identity_rows if row["domain"] == domain]
        assert len(group) >= PER_DOMAIN
        group.sort(key=lambda row: hashlib.sha256(
            (SEED + "|" + row["request_id"]).encode()).hexdigest())
        selected.extend(row["request_id"] for row in group[:PER_DOMAIN])
    assert len(selected) == 16 and len(set(selected)) == 16
    return selected


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def average(rows):
    return {
        "requests": len(rows),
        "ndcg_at_10": statistics.mean(row["ndcg_at_10"] for row in rows),
        "recall_at_10": statistics.mean(row["recall_at_10"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/interecagent_reproduction/real_pilot_v1")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty frozen pilot: {out}")

    base = ROOT / "runs/evidence_coverage_v7"
    paths = {
        "requests": base / "prepared/development/requests.json",
        "items": base / "prepared/items.json",
        "catalog_first_seen": base / "prepared/catalog_first_seen.json",
        "preparation_manifest": base / "prepared/manifest.json",
        "scores": base / "scored/development/scores.json",
        "backend_manifest": base / "backend/manifest.json",
        "backend_checkpoint": base / "backend/cf.npz",
    }
    source_requests = read(paths["requests"])
    identity_rows = [{"request_id": row["request_id"], "domain": row["domain"]}
                     for row in source_requests]
    selected_ids = select_ids(identity_rows)
    by_id = {row["request_id"]: row for row in source_requests}
    selected = [by_id[rid] for rid in selected_ids]
    assert len({row["user_id"] for row in selected}) == 16
    # Labels and scores are inspected only after the ID-only selection is fixed.
    scores = read(paths["scores"])
    items = read(paths["items"])
    first_seen = read(paths["catalog_first_seen"])
    preparation = read(paths["preparation_manifest"])
    backend_manifest = read(paths["backend_manifest"])
    assert preparation["max_train_timestamp"] < preparation["cutoff"]
    assert preparation["training_query_user_overlap"] == 0

    inputs, labels, states, checks, metrics = [], {}, {}, [], []
    for row in selected:
        rid = row["request_id"]
        candidates = row["candidates"]
        candidate_set = set(candidates)
        timestamp = row["target_timestamp"]
        history, source_history = row["history"], row["source_history"]
        full = scores[rid]["full"]
        assert len(candidates) == len(candidate_set) == 50, rid
        assert scores[rid]["candidates"] == candidates, rid
        assert len(full["ranking"]) == 50 and set(full["ranking"]) == candidate_set, rid
        assert set(full["raw_scores"]) == set(full["display_scores"]) == candidate_set, rid
        assert all(math.isfinite(float(v)) for v in full["raw_scores"].values()), rid
        assert all(math.isfinite(float(v)) for v in full["display_scores"].values()), rid
        assert all(event["timestamp"] < timestamp for event in history + source_history), rid
        assert all(item in items and item in first_seen for item in candidates), rid
        assert all(first_seen[item] <= timestamp for item in candidates), rid
        assert row["target_id"] in candidate_set, rid
        assert row["target_id"] not in {e["item_id"] for e in history}, rid
        assert set(row["candidate_aliases"]) == candidate_set, rid
        assert len(set(row["candidate_aliases"].values())) == 50, rid
        history_ids = sorted({e["item_id"] for e in history + source_history})
        missing_history_metadata = [i for i in history_ids if i not in items]

        inputs.append({
            "request_id": rid, "user_id": row["user_id"], "domain": row["domain"],
            "request": row["request"], "prediction_timestamp": timestamp,
            "history": history, "source_history": source_history,
            "default_history_scope": "target_domain_only",
            "candidates": candidates, "candidate_aliases": row["candidate_aliases"],
            "candidate_metadata": {i: items[i] for i in candidates},
            "history_metadata": {i: items[i] for i in history_ids if i in items},
            "missing_history_metadata_ids": missing_history_metadata,
            "history_sha256": row["history_sha256"],
            "candidate_pool_sha256": row["candidate_pool_sha256"],
        })
        labels[rid] = {"target_id": row["target_id"],
                       "target_timestamp": timestamp, "target_rating": row["target_rating"]}
        states[rid] = {
            "request_id": rid, "user_id": row["user_id"], "domain": row["domain"],
            "backend": "frozen_v7_SVD_offline_collaborative_prior",
            "history_scope": "full_target_domain_history",
            "candidates": candidates, "history_sha256": row["history_sha256"],
            "candidate_pool_sha256": row["candidate_pool_sha256"], "full": full,
            "source_score_path": str(paths["scores"]),
        }
        checks.append({
            "request_id": rid, "domain": row["domain"],
            "history_n": len(history), "source_history_n": len(source_history),
            "max_history_timestamp": max(e["timestamp"] for e in history),
            "max_source_timestamp": max((e["timestamp"] for e in source_history), default=None),
            "prediction_timestamp": timestamp,
            "max_candidate_first_seen": max(first_seen[i] for i in candidates),
            "candidate_n": len(candidates), "missing_history_metadata_ids": missing_history_metadata,
            "strict_history_prefix_passed": True,
            "candidate_first_seen_passed": True, "candidate_score_alignment_passed": True,
        })
        rank = full["ranking"].index(row["target_id"]) + 1
        metrics.append({"request_id": rid, "domain": row["domain"],
                        "target_rank": rank, "recall_at_10": int(rank <= 10),
                        "ndcg_at_10": 1 / math.log2(rank + 1) if rank <= 10 else 0.0})

    assert all("target_id" not in row and "target" not in row for row in inputs)
    baseline = {
        "method": "cached_frozen_v7_SVD_direct",
        "status": "Exploratory real-data cached-score evaluation; not native Agent or SASRec results.",
        "metric_definition": "One heldout positive per fixed 50-item pool; Recall@10=I(rank<=10), NDCG@10=I(rank<=10)/log2(rank+1).",
        "overall": average(metrics),
        "by_domain": {d: average([m for m in metrics if m["domain"] == d])
                      for d in sorted({m["domain"] for m in metrics})},
        "per_request": metrics, "new_llm_calls": 0, "new_model_forward_passes": 0,
        "query_llm_input_tokens": 0, "query_llm_output_tokens": 0,
        "cost_scope": "Direct cached-score evaluation uses no LLM. Prior model fitting, score construction and future Agent calls are separate costs.",
        "selection_after_scores_or_labels": False,
    }
    manifest = {
        "schema": "interecagent_real_adapter_pilot_v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "data_kind": "real_Amazon23_frozen_existing_development_requests",
        "synthetic_users_or_events": False,
        "purpose": "Exploratory migration of the official Agent/ToolBox architecture onto an auditable local tool backend.",
        "not_a_native_Beauty_checkpoint_or_paper_metric_reproduction": True,
        "selection": {"seed": SEED, "rule": "Within each domain, sort SHA256(seed+'|'+request_id), take 8; selector receives only request_id and domain.",
                      "source_requests": len(source_requests), "selected_requests": 16,
                      "selected_unique_users": 16, "selected_request_ids": selected_ids,
                      "per_domain": dict(collections.Counter(row["domain"] for row in selected)),
                      "source_cohort": "v7 development96, previously used for exploration"},
        "reuse_boundary": "All 16 users come from the previously explored development cohort. This is not an independent confirmation set; no confirmatory claim or new-holdout label is justified.",
        "history_policy": "Preserve complete target and source histories separately. Frozen full SVD scores use the target-domain history only; adding source history to the LLM is a separate condition and must be declared.",
        "training_provenance": {"global_cutoff": preparation["cutoff"],
                                "global_cutoff_utc": dt.datetime.fromtimestamp(preparation["cutoff"], dt.timezone.utc).isoformat(),
                                "max_train_timestamp": preparation["max_train_timestamp"],
                                "training_events": preparation["training_events"],
                                "training_users": preparation["training_users"],
                                "heldout_bank_users": preparation["heldout_bank_users"],
                                "training_query_user_overlap": preparation["training_query_user_overlap"],
                                "evidence_scope": "Existing frozen preparation manifest; this script additionally rechecks selected request prefixes and candidate first-seen times, but does not reread all training events."},
        "backend_manifest": backend_manifest,
        "input_files": {name: {"path": str(path), "sha256": sha256(path)}
                        for name, path in paths.items()},
        "preparer": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
        "label_isolation": {"agent_input": "requests.json", "tool_input": "tool_states.json",
                            "evaluation_only": ["labels.json", "source_requests.json", "baseline_report.json"],
                            "warning": "Never send evaluation-only files or whole original v7 request objects to the planner. Use explicit input whitelists."},
        "metadata_boundary": "Metadata are existing catalog snapshots, not independently timestamped historical snapshots. Missing metadata are recorded, never fabricated. Raw ID mappings must remain exact; no fuzzy-title identity reconstruction.",
        "frozen_candidate_policy": "Exactly the original ordered 50-item pool and aliases for every arm; repair or bypass the native buffer range omission explicitly. Do not silently regenerate negatives.",
        "per_request_audit": checks,
        "new_llm_calls": 0, "new_model_forward_passes": 0,
    }
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {"requests.json": inputs, "source_requests.json": selected,
                 "labels.json": labels, "tool_states.json": states,
                 "baseline_report.json": baseline}
    for name, value in artifacts.items():
        write(out / name, value)
    manifest["output_files"] = {name: {"path": str(out / name), "sha256": sha256(out / name)}
                                for name in artifacts}
    write(out / "manifest.json", manifest)
    print(json.dumps({"output": str(out), "users": 16,
                      "baseline": baseline["overall"], "audit": "passed"}))


if __name__ == "__main__":
    main()

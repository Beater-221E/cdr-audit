#!/usr/bin/env python3
"""Prepare an outcome-blind, genuinely unused IO confirmation cohort.

This script makes no model calls and never modifies earlier studies.  The new
selection seed was fixed before the inventory was examined.  Candidate sampling,
metadata formatting, temporal eligibility, and CF checkpoints are inherited.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from audit_cross_domain_transfer_users_v1 import (
    DOMAINS, CUTOFF, HISTORY_FILES, digest, sha,
    native_users, eligible_request,
)
from prepare_cross_domain_memory_use import item_text, SEED as CANDIDATE_SEED
from personal_rec.cf import RankingTool

SELECTION_SEED = 20261117
OUT = ROOT / "runs/memory_independent_confirmation_v1"
DATA = ROOT.parent / "llm4rec-bias-Integrated/data/processed/amazon23"
BACKEND = ROOT / "runs/cross_domain_memory_use_v1/backend"
EXCLUDED_AS_DATA = {
    "heldout_users.json", "train_events.json", "items.json", "labels.json",
    "item_meta.json", "observed_items.json", "histories.json", "states.json",
    "metadata.json", "all_interactions.json", "catalog.json",
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def discover_identity_files(output):
    """Input manifests, never inference outcomes or backend training users."""
    paths = set()
    prune = {"backend", "backend_cf", "models", "__pycache__", ".git",
             "reader", "readers", "writer", "writers", "reader_records",
             "writer_records", "logs", "log", "server_logs", "physical_logs",
             "responses", "results", "records", "cache", "encoder", "encoders",
             "embeddings", "events", "receipts", "raw_responses", "checkpoints"}
    for directory, subdirs, names in os.walk(ROOT / "runs"):
        folder = Path(directory)
        rel = folder.relative_to(ROOT / "runs")
        in_inputs = any(part.startswith("prepared") or part == "fixture"
                        for part in rel.parts)
        subdirs[:] = [name for name in subdirs
                      if name not in prune
                      and not any(token in name.lower() for token in (
                          "reader", "writer", "record", "receipt", "response",
                          "logs", "cache", "embedding", "checkpoint", "epoch"))
                      and not (folder / name == output)
                      and (len(rel.parts) < 3 or in_inputs or
                           name.startswith("prepared") or name == "fixture")]
        for name in names:
            path = folder / name
            if path.suffix not in (".json", ".jsonl") or name in EXCLUDED_AS_DATA:
                continue
            named_manifest = any(word in path.stem.lower() for word in (
                "request", "selection", "cohort", "input_manifest", "frozen_input",
            ))
            if in_inputs or named_manifest:
                paths.add(path)
    paths.update(ROOT / p for p in HISTORY_FILES if (ROOT / p).is_file())
    paths.update(p for p in [
        ROOT / "runs/cross_domain_transfer_v1/fixture/selection.json",
        ROOT / "runs/history_budget_v1/feasibility/selection.json",
        ROOT / "runs/memory_mechanism_full_v1/evaluation_labels.json",
        ROOT / "runs/memory_mechanism_full_v1/sample_manifest.csv",
        ROOT / "runs/memory_summary_replication_v1/users.json",
    ] if p.is_file())
    return sorted(paths)


def users_in(value):
    result = set(native_users(value))
    # A few frozen manifests use explicit identity lists rather than row objects.
    def visit(obj):
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in {"user_ids", "excluded_user_ids", "prior_user_ids"}:
                    if isinstance(val, list):
                        result.update(x for x in val if isinstance(x, str))
                if key in {"donor_user_id", "recipient_user_id", "native_user_id"}:
                    if isinstance(val, str):
                        result.add(val)
                if key not in {"items", "candidate_text", "scores", "states"}:
                    visit(val)
        elif isinstance(obj, list):
            for val in obj:
                visit(val)
    visit(value)
    return result


def historical_identity_inventory(output, corrected=False):
    # Stream only identity tokens: old request manifests can be enormous because
    # they embed every candidate's metadata.  Native Amazon IDs are unescaped
    # uppercase alphanumeric strings; no recommendation outcomes are parsed.
    patterns = [
        re.compile(rb'"(?:user_id|native_user_id|recipient_user_id|donor_user_id)"\s*:\s*"([^"\\]+)"'),
        re.compile(rb'A[A-Z0-9]{12,40}(?![A-Z0-9])'),
    ]
    used, records = set(), {}
    errors = []
    if corrected:
        old = json.loads((output / "prepared/inventory.json").read_text())
        paths = [Path(row["path"]) for row in old["exclusion_sources"]]
    else:
        paths = discover_identity_files(output)
    total_bytes = sum(path.stat().st_size for path in paths)
    print("IDENTITY_INPUT_MANIFESTS", len(paths), "TOTAL_BYTES", total_bytes, flush=True)
    omitted, per_source_users = [], {}
    for position, path in enumerate(paths):
        absolute = str(path.resolve())
        if corrected and (path.name in {"domain_assignments.json", "additional_heldout_users.json"}
                          or path.name.lower() == "manifest.json"):
            omitted.append({"path": absolute, "sha256": sha(path),
                "reason": "Inventory/CF-heldout metadata is not evidence of evaluation exposure; actual frozen request/cohort members are retained via their request sources."})
            continue
        try:
            identities = set()
            hasher, carry = hashlib.sha256(), b""
            with path.open("rb") as handle:
                while chunk := handle.read(1048576):
                    hasher.update(chunk)
                    data = carry + chunk
                    for pattern in patterns:
                        identities.update(match.decode("utf-8") for match in pattern.findall(data))
                    carry = data[-4096:]
            records[absolute] = {
                "path": absolute, "sha256": hasher.hexdigest(),
                "native_users": len(identities),
                "identity_set_sha256": digest(sorted(identities)),
                "identity_extraction": "streamed explicit user-id fields plus conservative native-Amazon-id tokens",
            }
            per_source_users[absolute] = sorted(identities)
            used.update(identities)
            if (position + 1) % 10 == 0:
                print("SCANNED_INPUT_MANIFESTS", position + 1, flush=True)
        except (ValueError, OSError) as exc:
            errors.append({"path": absolute, "error": str(exc)})
    if errors:
        raise RuntimeError("Cannot certify historical exclusions: " + repr(errors[:8]))
    if corrected:
        save(output / "prepared/source_identity_sets_corrected.json", per_source_users)
        save(output / "prepared/exposure_source_correction.json", {
            "created_utc": now(), "original_inventory_sha256": sha(output / "prepared/inventory.json"),
            "original_inventory_preserved": True,
            "correction": "The initial conservative token scan conflated complete heldout/domain-assignment banks with actual experiment members. Only those inventory metadata sources are removed; actual frozen requests, prepared research cohorts, development/technical inputs and actual donor members remain excluded.",
            "omitted_inventory_only_sources": omitted,
            "retained_source_count": len(records),
            "selection_seed_unchanged": SELECTION_SEED,
            "eligibility_rule_unchanged": True, "model_calls_before_correction": 0,
        })
    return used, sorted(records.values(), key=lambda x: x["path"])


def load_inputs(data, backend):
    user_sets, input_hashes, raw_counts = {}, {}, {}
    for domain in DOMAINS:
        path = data / domain / "interactions.jsonl"
        input_hashes[str(path.resolve())] = sha(path)
        users, count = set(), 0
        with path.open() as handle:
            for line in handle:
                value = json.loads(line)
                users.add(value["user_id"])
                count += 1
        user_sets[domain], raw_counts[domain] = users, count
    shared = set.intersection(*user_sets.values())
    histories = defaultdict(dict)
    models, warm, model_hashes, metas = {}, {}, {}, {}
    for domain in DOMAINS:
        checkpoint = backend / domain / "cf.npz"
        manifest_path = backend / domain / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        checkpoint_sha = sha(checkpoint)
        if manifest["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("Frozen CF checkpoint digest mismatch: " + domain)
        if manifest["evaluation_shared_users_excluded"] != len(shared):
            raise ValueError("Raw shared-user membership changed: " + domain)
        models[domain] = RankingTool.load(checkpoint)
        warm[domain] = set(models[domain].item_ids)
        model_hashes[domain] = {
            "checkpoint": str(checkpoint), "sha256": checkpoint_sha,
            "manifest_sha256": sha(manifest_path), "training": manifest["training"],
        }
        with (data / domain / "interactions.jsonl").open() as handle:
            for line in handle:
                value = json.loads(line)
                if value["user_id"] not in shared:
                    continue
                if not 4 <= float(value["rating"]) <= 5:
                    raise ValueError("Inherited positive-rating filter changed")
                event = {k: value[k] for k in ("user_id", "item_id", "timestamp", "rating")}
                event["domain"] = domain
                key = (value["item_id"], value["timestamp"])
                slot = histories[value["user_id"], domain]
                if key not in slot or event["rating"] > slot[key]["rating"]:
                    slot[key] = event
        meta_path = data / domain / "item_meta.json"
        input_hashes[str(meta_path.resolve())] = sha(meta_path)
        metas[domain] = json.loads(meta_path.read_text())
    histories = {key: sorted(values.values(), key=lambda x: (x["timestamp"], x["item_id"]))
                 for key, values in histories.items()}
    original = json.loads((ROOT / "runs/cross_domain_memory_use_v1/prepared/selection.json").read_text())
    for path, value in input_hashes.items():
        if original["input_sha256"].get(path) != value:
            raise ValueError("Input differs from frozen original study: " + path)
    return shared, histories, warm, models, metas, input_hashes, raw_counts, model_hashes


def select_eligible(shared, used, histories, warm):
    pools = {d: [] for d in DOMAINS}
    assigned = Counter()
    for user in sorted(shared - used):
        domain = DOMAINS[int(digest([SELECTION_SEED, "domain", user]), 16) % 2]
        assigned[domain] += 1
        request = eligible_request(user, domain, histories, warm)
        if request is not None:
            pools[domain].append(request)
    for domain in DOMAINS:
        pools[domain].sort(key=lambda q: digest([SELECTION_SEED, "cohort", q["user_id"]]))
    return pools, dict(assigned)


def compatible_pair(left, right):
    return (left["domain"] == right["domain"] and
            max(e["timestamp"] for e in left["source_history"][-6:] +
                right["source_history"][-6:]) <
            min(left["target_timestamp"], right["target_timestamp"]))


def pair_selected(rows):
    """Deterministic earliest-end matching of source-to-target time intervals.

    Each interval is (latest supplied source timestamp, target timestamp).
    Overlap is exactly the condition that both supplied histories predate both
    targets.  This is applied to all fresh eligible users BEFORE hash-sampling
    complete pairs.  No outcomes or CF scores enter pairing or pair sampling.
    """
    pending = sorted(rows, key=lambda q: (
        q["target_timestamp"], digest([SELECTION_SEED, "pair", q["user_id"]])))
    pairs, unpaired = [], []
    while pending:
        left = pending.pop(0)
        position = next((i for i, right in enumerate(pending)
                         if compatible_pair(left, right)), None)
        if position is None:
            unpaired.append(left["user_id"])
            continue
        right = pending.pop(position)
        members = sorted([left["user_id"], right["user_id"]])
        pairs.append({
            "component_id": "pair-" + digest([SELECTION_SEED, members])[:20],
            "user_ids": members, "target_domain": left["domain"],
            "source_domain": left["source_domain"],
            "latest_source_timestamp": max(e["timestamp"] for e in
                left["source_history"][-6:] + right["source_history"][-6:]),
            "earliest_target_timestamp": min(left["target_timestamp"], right["target_timestamp"]),
            "strict_mutual_temporal_compatibility": True,
        })
    return pairs, unpaired


def materialize(pools, histories, warm, models, metas, out, per_domain, excluded):
    if per_domain != 98:
        raise ValueError("Only the explicitly amended 98+98 feasibility design is authorized")
    pairs, unpaired = [], []
    for domain in DOMAINS:
        these, missing = pair_selected(pools[domain])
        these.sort(key=lambda pair: digest([SELECTION_SEED, "pair_selection", pair["component_id"]]))
        if len(these) < per_domain // 2:
            raise RuntimeError("STOP_INSUFFICIENT_TIME_COMPATIBLE_PAIRS: " + domain)
        pairs.extend(these[:per_domain // 2]); unpaired.extend(missing)
    selected_ids = {user for pair in pairs for user in pair["user_ids"]}
    selected = [q for domain in DOMAINS for q in pools[domain] if q["user_id"] in selected_ids]
    assert not selected_ids.intersection(excluded)
    save(out / "prepared/selection.json", {
        "created_utc": now(), "selection_seed": SELECTION_SEED,
        "scores_used_for_selection": False,
        "rule": "Explicit feasibility amendment after original 400-user gate failed: form the unchanged deterministic mutually time-compatible pairs from all fresh eligible users, then take first 49 pairs per target domain by the unchanged fixed pair hash; pairing precedes sampling and scoring",
        "phases": {"confirmation": [{"user_id": q["user_id"],
            "target_domain": q["domain"], "target_timestamp": q["target_timestamp"]}
            for q in selected]}, "eligible_but_unpaired_user_ids": unpaired,
    })
    save(out / "prepared/donor_pairs.json", pairs)
    donor, component = {}, {}
    for pair in pairs:
        a, b = pair["user_ids"]
        donor[a], donor[b] = b, a
        component[a] = component[b] = pair["component_id"]
    repeat_users = set(selected_ids)
    save(out / "prepared/repeat_users.json", sorted(repeat_users))
    prepared = []
    for q in selected:
        user, domain, sd = q["user_id"], q["domain"], q["source_domain"]
        model = models[domain]
        source = []
        for index, event in enumerate(q["source_history"][-6:]):
            source.append({"fact_id": "F" + str(index + 1),
                "timestamp": event["timestamp"],
                "date": datetime.fromtimestamp(event["timestamp"], timezone.utc).strftime("%Y-%m-%d"),
                "rating": float(event["rating"]), "item_id": event["item_id"],
                "text": item_text(metas[sd].get(event["item_id"], {}))})
        source_text = "Source domain: " + sd + "\n" + "\n".join(
            f"{e['fact_id']}: date={e['date']}; rating={e['rating']:g}/5; {e['text']}"
            for e in source)
        all_observed = {e["item_id"] for e in histories[user, domain]}
        negatives = sorted(warm[domain] - all_observed,
            key=lambda item: digest([CANDIDATE_SEED, "negative", user, item]))[:49]
        if len(negatives) != 49:
            raise ValueError("Insufficient warm unobserved candidates")
        candidates = negatives + [q["target_id"]]
        state = model.user_state(q["history"])
        scores = {item: float(np.dot(state, model.embeddings[model.index[item]]))
                  for item in candidates}
        ordered = sorted(candidates, key=lambda item: (-scores[item], item))
        alias_order = sorted(candidates,
            key=lambda item: digest([CANDIDATE_SEED, "alias", user, item]))
        aliases = {item: f"X{i + 1:03d}" for i, item in enumerate(alias_order)}
        pool = [{"alias": aliases[item], "item_id": item, "cf_score": scores[item],
                 "cf_rank": i + 1, "text": item_text(metas[domain].get(item, {}))}
                for i, item in enumerate(ordered)]
        seen_before = {e["item_id"] for e in q["history"]}
        valid_items = [item for item in model.item_ids if item not in seen_before]
        values = model.embeddings @ state
        natural = sorted(valid_items,
            key=lambda item: (-float(values[model.index[item]]), item))[:50]
        prepared.append({
            "user_id": user, "request_id": "mic1-" + digest([SELECTION_SEED, user, domain])[:20],
            "target_domain": domain, "source_domain": sd,
            "target_item_id": q["target_id"], "target_timestamp": q["target_timestamp"],
            "source_text": source_text, "source_evidence": source, "candidates": pool,
            "cf_ranking": [aliases[item] for item in ordered[:10]],
            "donor_user_id": donor[user], "donor_component_id": component[user],
            "repeat_selected": user in repeat_users,
            "metadata": {"target_history_count": len(q["history"]),
                "source_history_count": len(q["source_history"]),
                "selected_source_count": len(source), "source_text_sha256": digest(source_text),
                "natural_cf_top50_contains_target": q["target_id"] in natural,
                "target_history_sha256": digest(q["history"]),
                "target_history_max_timestamp": max(e["timestamp"] for e in q["history"]),
                "all_observed_target_items_sha256": digest(sorted(all_observed))},
        })
    by_user = {row["user_id"]: row for row in prepared}
    violations = sum(any(e["timestamp"] >= row["target_timestamp"]
        for e in row["source_evidence"] + by_user[row["donor_user_id"]]["source_evidence"])
        for row in prepared)
    repeat_per_domain = {domain: sum(row["repeat_selected"] for row in prepared
        if row["target_domain"] == domain) for domain in DOMAINS}
    assert len(by_user) == 196 and len(pairs) == 98
    assert violations == 0
    assert all(count == 98 for count in repeat_per_domain.values())
    assert len(repeat_users) == 196
    assert all(row["repeat_selected"] == by_user[row["donor_user_id"]]["repeat_selected"]
               for row in prepared)
    for row in prepared:
        assert len(row["candidates"]) == len({c["alias"] for c in row["candidates"]}) == 50
        assert len({c["item_id"] for c in row["candidates"]}) == 50
        assert sum(c["item_id"] == row["target_item_id"] for c in row["candidates"]) == 1
        assert row["user_id"] != row["donor_user_id"]
        assert by_user[row["donor_user_id"]]["donor_user_id"] == row["user_id"]
        assert row["metadata"]["target_history_max_timestamp"] < row["target_timestamp"]
    save(out / "prepared/confirmation.json", prepared)
    coverage = {domain: {"n": per_domain, "target_in_natural_cf_top50": sum(
        row["metadata"]["natural_cf_top50_contains_target"] for row in prepared
        if row["target_domain"] == domain)} for domain in DOMAINS}
    validation = {
        "users": len(prepared), "unique_users": len({q["user_id"] for q in prepared}),
        "donor_pairs": len(pairs), "repeat_users": len(repeat_users),
        "excluded_identity_overlap": len(selected_ids.intersection(excluded)),
        "original_400_user_gate_failed": True,
        "design_status": "sample-size-limited independent replication; explicit 196-user feasibility amendment",
        "mutual_donor_time_violations": violations, "candidates_per_user": 50,
        "repeat_users_per_domain": repeat_per_domain,
        "repeat_donor_pairs": len(repeat_users) // 2,
        "positives_per_user": 1, "source_count_range": [min(len(r["source_evidence"]) for r in prepared),
            max(len(r["source_evidence"]) for r in prepared)],
        "natural_cf_top50_coverage": coverage,
        "selection_frozen_before_cf_scoring": True,
        "llm_calls": 0,
    }
    save(out / "prepared/validation.json", validation)
    save(out / "prepared/DONE.json", {
        "created_utc": now(), "code_sha256": sha(__file__),
        "files": {p.name: sha(p) for p in sorted((out / "prepared").glob("*.json"))},
        "users": len(prepared), "llm_calls": 0})
    print("PREPARED", json.dumps(validation), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--backend", type=Path, default=BACKEND)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--materialize-from-inventory", action="store_true")
    parser.add_argument("--correct-exposure-inventory", action="store_true")
    parser.add_argument("--per-domain", type=int, default=98)
    args = parser.parse_args()
    out = args.output.resolve()
    if (out / "prepared/DONE.json").exists():
        raise FileExistsError("Prepared inputs are immutable")
    if args.materialize_from_inventory:
        inventory_name = "inventory_corrected.json" if (out / "prepared/inventory_corrected.json").exists() else "inventory.json"
        excluded_name = "excluded_user_ids_corrected.json" if inventory_name == "inventory_corrected.json" else "excluded_user_ids.json"
        frozen_inventory = json.loads((out / "prepared" / inventory_name).read_text())
        used = set(json.loads((out / "prepared" / excluded_name).read_text()))
        exclusion_files = frozen_inventory["exclusion_sources"]
        if digest(sorted(used)) != frozen_inventory["historical_identity_union_sha256"]:
            raise ValueError("Historical exclusion union changed")
    else:
        frozen_inventory = None
        used, exclusion_files = historical_identity_inventory(out, corrected=args.correct_exposure_inventory)
    print("HISTORICAL_IDENTITIES", len(used), "FILES", len(exclusion_files), flush=True)
    shared, histories, warm, models, metas, hashes, counts, checkpoints = load_inputs(
        args.data, args.backend)
    pools, assigned = select_eligible(shared, used, histories, warm)
    pair_pools = {domain: pair_selected(pools[domain])[0] for domain in DOMAINS}
    inventory = {
        "created_utc": now(), "selection_seed": SELECTION_SEED,
        "candidate_seed": CANDIDATE_SEED, "shared_users": len(shared),
        "previously_prepared_shared_users": len(shared & used),
        "unused_shared_users": len(shared - used), "unused_assigned": assigned,
        "eligible_per_domain": {d: len(pools[d]) for d in DOMAINS},
        "time_compatible_pairs_per_domain": {d: len(pair_pools[d]) for d in DOMAINS},
        "required_per_domain": args.per_domain,
        "enough_for_requested_cohort": all(len(pair_pools[d]) >= args.per_domain // 2 for d in DOMAINS),
        "eligible_identity_sha256": {d: digest([q["user_id"] for q in pools[d]]) for d in DOMAINS},
        "historical_identity_union_sha256": digest(sorted(used)),
        "raw_counts": counts, "input_sha256": hashes, "frozen_checkpoints": checkpoints,
        "exclusion_sources": exclusion_files, "code_sha256": sha(__file__),
        "selection_uses_cf_scores_or_outcomes": False, "llm_calls": 0,
        "rule": "New fixed domain assignment before eligibility; mutually time-compatible pair formation before pair-hash sampling; no alternate-domain rescue, seed search, outcome-based selection, or previous-user reuse.",
    }
    if frozen_inventory is not None:
        for key in ("selection_seed", "candidate_seed", "input_sha256",
                    "eligible_identity_sha256", "historical_identity_union_sha256"):
            if inventory[key] != frozen_inventory[key]:
                raise ValueError("Frozen inventory mismatch: " + key)
    else:
        suffix = "_corrected" if args.correct_exposure_inventory else ""
        save(out / "prepared" / f"inventory{suffix}.json", inventory)
        save(out / "prepared" / f"excluded_user_ids{suffix}.json", sorted(used))
    if args.correct_exposure_inventory:
        source_users = json.loads((out / "prepared/source_identity_sets_corrected.json").read_text())
        seen, contributions = set(), []
        for path, identities in source_users.items():
            these = shared & set(identities)
            contributions.append({"path": path, "io_shared_users": len(these),
                "new_io_shared_users_in_lexicographic_order": len(these - seen)})
            seen.update(these)
        assert seen == shared & used
        save(out / "prepared/exposure_io_intersection_audit.json", {
            "total_previously_exposed_io_shared_users": len(seen),
            "source_order": "lexicographic absolute path; marginal counts depend on this documented order",
            "top10_by_incremental_io_users": sorted(contributions,
                key=lambda x: -x["new_io_shared_users_in_lexicographic_order"])[:10],
            "per_source": contributions,
        })
    print(json.dumps({k: v for k, v in inventory.items() if k not in {
        "exclusion_sources", "frozen_checkpoints", "input_sha256"}}, indent=2), flush=True)
    if not inventory["enough_for_requested_cohort"]:
        print("STOP_INSUFFICIENT_FRESH_ELIGIBLE_USERS", flush=True)
        return
    if args.inventory_only:
        return
    materialize(pools, histories, warm, models, metas, out, args.per_domain, used)


if __name__ == "__main__":
    main()

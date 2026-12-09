#!/usr/bin/env python3
"""Independent structural/provenance checks; no model calls or prepared writes."""
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/memory_independent_confirmation_v1"
PREP = RUN / "prepared"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    done = read(PREP / "DONE.json")
    rows = read(PREP / "confirmation.json")
    pairs = read(PREP / "donor_pairs.json")
    repeats = read(PREP / "repeat_users.json")
    excluded = set(read(PREP / "excluded_user_ids_corrected.json"))
    original = read(PREP / "inventory.json")
    corrected = read(PREP / "inventory_corrected.json")
    by_user = {row["user_id"]: row for row in rows}
    counts = Counter(row["target_domain"] for row in rows)
    assert len(rows) == len(by_user) == 196
    assert counts == {"Industrial_and_Scientific": 98, "Office_Products": 98}
    assert not (set(by_user) & excluded)
    assert len(pairs) == 98
    assert len(repeats) == len(set(repeats)) == 196
    assert set(repeats) == set(by_user)
    assert original["required_per_domain"] == corrected["required_per_domain"] == 200
    assert not original["enough_for_requested_cohort"]
    assert not corrected["enough_for_requested_cohort"]
    assert original["selection_seed"] == corrected["selection_seed"] == 20261117
    assert done["code_sha256"] == sha(ROOT / "scripts/prepare_memory_independent_v1.py")
    assert all(sha(PREP / name) == value for name, value in done["files"].items())
    snapshots = RUN / "audit/original_400_design"
    assert sha(snapshots / "prepare_memory_independent_v1.py") == read(snapshots / "snapshot.json")["sha256"]
    pair_members = []
    time_violations = []
    pair_components = defaultdict(list)
    for pair in pairs:
        assert len(pair["user_ids"]) == len(set(pair["user_ids"])) == 2
        pair_members.extend(pair["user_ids"])
        left, right = (by_user[user] for user in pair["user_ids"])
        assert left["donor_user_id"] == right["user_id"]
        assert right["donor_user_id"] == left["user_id"]
        assert left["target_domain"] == right["target_domain"] == pair["target_domain"]
        assert left["source_domain"] == right["source_domain"] == pair["source_domain"]
        assert left["donor_component_id"] == right["donor_component_id"] == pair["component_id"]
        latest = max(e["timestamp"] for row in (left, right) for e in row["source_evidence"])
        earliest = min(left["target_timestamp"], right["target_timestamp"])
        assert latest == pair["latest_source_timestamp"]
        assert earliest == pair["earliest_target_timestamp"]
        if latest >= earliest:
            time_violations.append(pair["component_id"])
    assert len(pair_members) == len(set(pair_members)) == 196
    assert set(pair_members) == set(by_user)
    assert not time_violations
    for row in rows:
        assert row["repeat_selected"] is True
        assert 1 <= len(row["source_evidence"]) <= 6
        assert row["metadata"]["target_history_max_timestamp"] < row["target_timestamp"]
        candidates = row["candidates"]
        assert len(candidates) == len({c["alias"] for c in candidates}) == 50
        assert len({c["item_id"] for c in candidates}) == 50
        assert sum(c["item_id"] == row["target_item_id"] for c in candidates) == 1
        assert [c["cf_rank"] for c in candidates] == list(range(1, 51))
        assert candidates == sorted(candidates, key=lambda c: (-c["cf_score"], c["item_id"]))
        assert row["cf_ranking"] == [c["alias"] for c in candidates[:10]]
        pair_components[row["donor_component_id"]].append(row["user_id"])
    assert len(pair_components) == 98 and all(len(v) == 2 for v in pair_components.values())
    coverage = {domain: {"n": count, "target_in_natural_cf_top50": sum(
        row["metadata"]["natural_cf_top50_contains_target"] for row in rows
        if row["target_domain"] == domain)} for domain, count in counts.items()}
    assert coverage == read(PREP / "validation.json")["natural_cf_top50_coverage"]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "passed": True,
        "checker_sha256": sha(Path(__file__)), "users": 196,
        "users_per_domain": dict(counts), "donor_pairs": 98,
        "all_users_repeat_selected": True, "historical_exclusion_overlap": 0,
        "mutual_source_time_violations": 0, "candidate_schema_violations": 0,
        "original_400_user_failures_preserved": True,
        "all_prepared_hashes_match_DONE": True,
        "original_400_script_snapshot_sha256_verified": True,
        "confirmation_sha256": sha(PREP / "confirmation.json"),
        "natural_cf_top50_coverage": coverage,
        "natural_cf_top50_total": sum(row["metadata"]["natural_cf_top50_contains_target"] for row in rows),
        "llm_calls": 0,
        "scope": "Independent saved-artifact structure and provenance verification; CF ranking/candidate construction also checked by preparation assertions; no recomputation of embeddings or model outcomes.",
    }
    out = ROOT / "reports/memory_independent_confirmation_v1"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "independent_prepared_check.json").open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

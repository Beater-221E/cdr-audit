"""Leakage-audited chronological Amazon cross-domain pilot preparation.

Input split labels are ignored: per-user leave-one-out splits cannot establish
one global timestamp before which the collaborative prior existed.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_dataset(root, domains):
    """Return (events, items), preserving user IDs and qualifying item IDs."""
    root = Path(root)
    events, items = [], {}
    for domain in domains:
        path = root / domain
        stats = json.loads((path / "stats.json").read_text())
        if stats.get("timestamp_is_ordinal"):
            raise ValueError(f"{domain}: ordinal timestamps cannot align domains")
        source = f"{stats.get('dataset', root.name)}/{domain}"
        metadata = json.loads((path / "item_meta.json").read_text())
        for original_id, values in metadata.items():
            item_id = f"{domain}|{original_id}"
            items[item_id] = dict(values, item_id=item_id, original_item_id=original_id,
                                  domain=domain, source=source)
        with (path / "interactions.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                item_id = f"{domain}|{row['item_id']}"
                if item_id not in items:
                    raise ValueError(f"Missing item metadata: {item_id}")
                uid = str(row["user_id"])
                events.append({"uid": uid, "user_id": uid, "id": item_id,
                               "item": item_id, "item_id": item_id,
                               "original_item_id": str(row["item_id"]),
                               "timestamp": int(row["timestamp"]),
                               "rating": float(row.get("rating", 1)),
                               "source": source, "domain": domain})
    events.sort(key=lambda e: (e["timestamp"], e["user_id"], e["item_id"]))
    return events, items


def prepare_requests(events, items, seed, n_users_per_domain=8,
                     candidate_size=50, train_quantile=0.8, min_history=1):
    """Return (train_events, requests, manifest) for paired history settings.

    Train on events strictly before a global cutoff and exclude every selected
    evaluation identity across both domains. Personal history is strictly older
    than each query. Uniform negatives come from the final training catalog;
    observed prefix items are excluded, future positives are never consulted.
    """
    if not events or not 0 < train_quantile < 1:
        raise ValueError("Need nonempty events and 0 < train_quantile < 1")
    if candidate_size < 10 or n_users_per_domain < 1 or min_history < 1:
        raise ValueError("candidate_size >= 10, n_users_per_domain/min_history >= 1 required")
    domains = sorted({e["domain"] for e in events})
    if len(domains) != 2:
        raise ValueError("This cross-domain pilot requires exactly two domains")
    timestamps = sorted(e["timestamp"] for e in events)
    cutoff = timestamps[min(len(timestamps) - 1, int(len(timestamps) * train_quantile))]
    users = defaultdict(lambda: defaultdict(list))
    for event in events:
        users[event["user_id"]][event["domain"]].append(event)
    for by_domain in users.values():
        for history in by_domain.values():
            history.sort(key=lambda e: (e["timestamp"], e["item_id"]))
    shared = sorted(uid for uid, ds in users.items() if len(ds) == 2)
    preliminary = [e for e in events if e["timestamp"] < cutoff]
    preliminary_catalog = {e["item_id"] for e in preliminary}
    rng = random.Random(seed)
    selected, reasons, eligible_counts = [], {}, {}
    for domain in domains:
        source_domain = next(d for d in domains if d != domain)
        reasons[domain] = Counter()
        eligible = []
        for uid in shared:
            target_events = users[uid][domain]
            after = bisect.bisect_left([e["timestamp"] for e in target_events], cutoff)
            if after >= len(target_events):
                reasons[domain]["no_target_after_cutoff"] += 1
                continue
            target = target_events[after]
            when = target["timestamp"]
            if after + 1 < len(target_events) and target_events[after + 1]["timestamp"] == when:
                reasons[domain]["ambiguous_target_timestamp"] += 1
                continue
            target_history = [e for e in target_events if e["timestamp"] < when]
            source_history = [e for e in users[uid][source_domain] if e["timestamp"] < when]
            if len(target_history) < min_history:
                reasons[domain]["insufficient_target_history"] += 1
                continue
            if not source_history:
                reasons[domain]["no_prior_source_history"] += 1
                continue
            if target["item_id"] in {e["item_id"] for e in target_history}:
                reasons[domain]["repeat_target"] += 1
                continue
            if target["item_id"] not in preliminary_catalog:
                reasons[domain]["target_unseen_in_preliminary_training"] += 1
                continue
            eligible.append((uid, target, target_history, source_history))
        rng.shuffle(eligible)
        eligible_counts[domain] = len(eligible)
        selected.extend(eligible[:n_users_per_domain])

    eval_users = {entry[0] for entry in selected}
    train_events = [e for e in preliminary if e["user_id"] not in eval_users]
    catalog_by_domain = {d: sorted({e["item_id"] for e in train_events if e["domain"] == d}) for d in domains}
    requests = []
    selected_counts = Counter()
    for uid, target, target_history, source_history in selected:
        domain = target["domain"]
        catalog = catalog_by_domain[domain]
        if target["item_id"] not in catalog:
            reasons[domain]["target_lost_after_eval_user_exclusion"] += 1
            continue
        seen = {e["item_id"] for e in target_history}
        negatives = [item for item in catalog if item not in seen and item != target["item_id"]]
        if len(negatives) < candidate_size - 1:
            reasons[domain]["insufficient_available_candidates"] += 1
            continue
        candidates = rng.sample(negatives, candidate_size - 1) + [target["item_id"]]
        rng.shuffle(candidates)
        pair_id = _digest([uid, domain, target["timestamp"], seed])[:16]
        selected_counts[domain] += 1
        for setting, history in (("target_only", target_history),
                                 ("cross_domain", target_history + source_history)):
            history = sorted(history, key=lambda e: (e["timestamp"], e["domain"], e["item_id"]))
            requests.append({"id": f"{pair_id}:{setting}", "pair_id": pair_id,
                             "user_id": uid, "target_domain": domain, "setting": setting,
                             "history": history, "target_id": target["item_id"],
                             "target_timestamp": target["timestamp"], "candidates": list(candidates),
                             "request": f"Recommend items in {domain.replace('_', ' ')} that best match my preferences.",
                             "target_history_length": len(target_history),
                             "source_history_length": len(source_history) if setting == "cross_domain" else 0})
    if not requests:
        raise ValueError(f"No eligible requests: {dict(reasons)}")
    train_users = {e["user_id"] for e in train_events}
    train_catalog = {e["item_id"] for e in train_events}
    checks = {
        "train_strictly_before_global_cutoff": all(e["timestamp"] < cutoff for e in train_events),
        "evaluation_users_excluded_from_cf_training": not bool(train_users & eval_users),
        "personal_history_strictly_before_query": all(e["timestamp"] < q["target_timestamp"] for q in requests for e in q["history"]),
        "targets_never_in_personal_history": all(q["target_id"] not in {e["item_id"] for e in q["history"]} for q in requests),
        "candidate_items_observed_in_cf_training": all(set(q["candidates"]) <= train_catalog for q in requests),
        "unique_candidates_and_single_target": all(len(set(q["candidates"])) == candidate_size and q["candidates"].count(q["target_id"]) == 1 for q in requests),
        "target_and_cross_domain_pairs_match": all(requests[i]["candidates"] == requests[i+1]["candidates"] and requests[i]["target_id"] == requests[i+1]["target_id"] for i in range(0, len(requests), 2)),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    manifest = {
        "seed": seed, "domains": domains, "setting_scope": "same-platform cross-domain; Amazon reviews",
        "train_quantile": train_quantile, "global_cutoff_timestamp": cutoff,
        "n_events": len(events), "n_users": len(users), "n_items": len(items),
        "genuine_shared_users": len(shared), "n_train_events": len(train_events),
        "n_train_users": len(train_users), "n_train_items": len(train_catalog),
        "n_evaluation_users": len({q["user_id"] for q in requests}),
        "n_users_excluded_from_training": len(eval_users), "n_requests": len(requests),
        "requested_users_per_domain": n_users_per_domain,
        "eligible_users_per_domain": eligible_counts,
        "selected_users_per_domain": dict(selected_counts),
        "exclusion_reasons": {d: dict(v) for d, v in reasons.items()},
        "candidate_size": candidate_size,
        "candidate_sampling": "uniform sampled target-domain training-catalog negatives plus one target; prefix seen items excluded; no future-positive filtering",
        "feedback_semantics": "rating preserved; target is next observed review, not necessarily positive preference",
        "timestamp_ties": "skip users whose first post-cutoff target-domain timestamp contains multiple interactions; history uses strictly earlier timestamps",
        "history_filtering": "input 5-core preprocessing used full period; not an unbiased cold-start population",
        "metadata_caveat": "metadata snapshot has no publication timestamp; no dynamic popularity/rating aggregates used in prompts",
        "checks": checks, "training_sha256": _digest(train_events),
        "requests_sha256": _digest(requests),
        "domain_statistics": {d: {"events": sum(e["domain"] == d for e in events),
                                    "users": sum(d in ds for ds in users.values()),
                                    "items": sum(v["domain"] == d for v in items.values()),
                                    "min_timestamp": min(e["timestamp"] for e in events if e["domain"] == d),
                                    "max_timestamp": max(e["timestamp"] for e in events if e["domain"] == d)} for d in domains},
    }
    return train_events, requests, manifest

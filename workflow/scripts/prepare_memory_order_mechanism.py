#!/usr/bin/env python3
"""Prepare the frozen-input candidate-order intervention; never call a model.

Historical request payloads are the source of truth.  The only model-visible
change is the permutation of the existing candidates array in the user JSON.
This writes an unfrozen protocol draft and refuses to touch a frozen run.
"""
import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SEED = "memory-order-v1-20261115"
RUN = "runs/memory_order_mechanism_v1"
COHORTS = {
    "IO": {
        "n": 840,
        "prepared": "runs/cross_domain_memory_use_v1/prepared/confirmation.json",
        "reader": "runs/cross_domain_memory_use_v1/reader/confirmation/readers",
        "writers": "runs/cross_domain_memory_use_v1/reader/confirmation/writers",
        "protocol": "runs/cross_domain_memory_use_v1/protocol.json",
    },
    "CV": {
        "n": 372,
        "prepared": "runs/memory_horizontal_v1/new_domain/prepared/confirmation.json",
        "reader": "runs/memory_horizontal_v1/new_domain/reader/readers",
        "writers": "runs/memory_horizontal_v1/new_domain/writer/writers",
        "protocol": "runs/memory_horizontal_v1/protocol.json",
    },
}


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_obj(obj):
    return sha_bytes(canonical(obj).encode("utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def user_document(payload):
    users = [i for i, message in enumerate(payload["messages"]) if message["role"] == "user"]
    require(len(users) == 1, "Expected exactly one user message")
    index = users[0]
    content = payload["messages"][index]["content"]
    doc = json.loads(content)
    require(canonical(doc) == content, "Historical user JSON is not byte-identical canonical JSON")
    require(set(doc) == {"candidates", "source_evidence", "target_domain"}, "Unexpected user-document keys")
    return index, doc


def build(root, run_rel):
    run = root / run_rel
    require(not (run / "FREEZE.json").exists(), "Run is frozen; preparation is forbidden")
    require(not (run / "reader" / "records").exists(), "Reader records already exist; do not reprepare")
    manifest = {}

    def read_json(rel):
        path = root / rel
        raw = path.read_bytes()
        manifest[str(path.relative_to(root))] = sha_bytes(raw)
        return json.loads(raw)

    episodes, requests = [], []
    cohort_users = {}
    systems, identities, payload_settings = set(), set(), set()
    baseline_summary = {}
    component_domains = defaultdict(set)
    all_checks = Counter()

    for cohort, cfg in COHORTS.items():
        original = read_json(cfg["prepared"])
        require(len(original) == cfg["n"], f"Unexpected {cohort} cohort size")
        require(len({e["user_id"] for e in original}) == len(original), "Repeated user within cohort")
        cohort_users[cohort] = {e["user_id"] for e in original}
        read_json(cfg["protocol"])
        baseline = {}
        for path in sorted((root / cfg["reader"]).glob("*__LF.json")):
            record = read_json(path.relative_to(root))
            key = (record["user_id"], record["target_domain"])
            require(key not in baseline, "Duplicate baseline reader")
            baseline[key] = (path, record)
        require(len(baseline) == len(original), f"Baseline size mismatch in {cohort}")

        # The texts actually used are already preserved in historical requests.
        # Also freeze the cached writer files for provenance, without rerunning.
        writer_paths = sorted((root / cfg["writers"]).glob("*.json"))
        require(len(writer_paths) >= len(original), f"Missing writer provenance in {cohort}")
        for path in writer_paths:
            manifest[str(path.relative_to(root))] = sha_bytes(path.read_bytes())

        invalids = Counter()
        for original_episode in original:
            e = copy.deepcopy(original_episode)
            uid, target_domain = e["user_id"], e["target_domain"]
            lf_path, lf = baseline[(uid, target_domain)]
            lm_path = lf_path.with_name(lf_path.name.replace("__LF.json", "__LM.json"))
            lm = read_json(lm_path.relative_to(root))
            require(lm["user_id"] == uid and lm["target_domain"] == target_domain, "LM identity mismatch")
            old_key = lf["episode_key"]
            require(lm["episode_key"] == old_key, "Paired historical episode mismatch")
            e["cohort"] = cohort
            e["episode_key"] = cohort + ":" + old_key
            e["baseline_episode_key"] = old_key
            e["baseline_records"] = {"LF": str(lf_path.relative_to(root)), "LM": str(lm_path.relative_to(root))}
            e["source_hash"] = sha_bytes(e["source_text"].encode("utf-8"))
            e["own_summary_fallback"] = bool(lm.get("own_summary_fallback", False))
            e["donor_component_id"] = lf["donor_component_id"] if cohort == "IO" else cohort + ":" + uid
            component_domains[(cohort, e["donor_component_id"])].add(target_domain)
            candidates = e["candidates"]
            require(len(candidates) == 50 and len({c["alias"] for c in candidates}) == 50, "Bad candidate set")
            require([c["cf_rank"] for c in candidates] == list(range(1, 51)), "Original candidates not CF-ordered")
            require(e["cf_ranking"] == [c["alias"] for c in candidates[:10]], "CF fallback provenance mismatch")
            true = [c["alias"] for c in candidates if c["item_id"] == e["target_item_id"]]
            require(len(true) == 1, "Target membership must be exactly one")
            e["target_alias"] = true[0]
            e["fallback_ranking"] = e["cf_ranking"][:10]
            hash_order = sorted(
                [c["alias"] for c in candidates],
                key=lambda alias: (sha_obj([SEED, cohort, uid, target_domain, alias]), alias),
            )
            require(hash_order != [c["alias"] for c in candidates], "Unexpected identity permutation")
            e["hash_ranking"] = hash_order
            paired_candidate_docs = []
            for condition, record, path in [("LF", lf, lf_path), ("LM", lm, lm_path)]:
                require(record["condition"] == condition, "Historical condition mismatch")
                invalids[condition] += not record["valid"]
                payload = record["request_payload"]
                identities.add(canonical(record["server_identity"]))
                payload_settings.add(canonical({k: v for k, v in payload.items() if k != "messages"}))
                system_messages = [m["content"] for m in payload["messages"] if m["role"] == "system"]
                require(len(system_messages) == 1, "Unexpected system-message count")
                systems.add(system_messages[0])
                require("sorted" not in system_messages[0].lower(), "System might assert sorted candidates; review required")
                index, doc = user_document(payload)
                require(doc["target_domain"] == target_domain, "Target-domain payload mismatch")
                expected = [{k: c[k] for k in ("alias", "cf_rank", "cf_score", "text")} for c in candidates]
                require(doc["candidates"] == expected, "Candidate data disagree with historical prepared input")
                paired_candidate_docs.append(doc["candidates"])
                by_alias = {c["alias"]: c for c in doc["candidates"]}
                new_doc = copy.deepcopy(doc)
                new_doc["candidates"] = [by_alias[alias] for alias in hash_order]
                new_payload = copy.deepcopy(payload)
                new_payload["messages"][index]["content"] = canonical(new_doc)
                restored = copy.deepcopy(new_payload)
                restored_doc = copy.deepcopy(new_doc)
                restored_doc["candidates"] = doc["candidates"]
                restored["messages"][index]["content"] = canonical(restored_doc)
                require(restored == payload, "An unintended payload field changed")
                require(len(new_payload["messages"][index]["content"]) == len(payload["messages"][index]["content"]), "Prompt character count changed")
                require(new_doc["source_evidence"] == doc["source_evidence"], "Source evidence changed")
                all_checks["candidate_only_permutation_verified"] += 1
                all_checks["historical_json_byte_roundtrip_verified"] += 1
                all_checks["cf_fallback_preserved_verified"] += 1
                requests.append({
                    "request_id": "mo1-" + sha_obj([cohort, uid, condition + "_hash"])[:24],
                    "cohort": cohort,
                    "condition": condition + "_hash",
                    "user_id": uid,
                    "episode_key": e["episode_key"],
                    "target_domain": target_domain,
                    "target_alias": true[0],
                    "candidate_aliases": hash_order,
                    "fallback_ranking": e["fallback_ranking"],
                    "payload": new_payload,
                    "prompt_hash": sha_obj(new_payload),
                    "baseline_record": str(path.relative_to(root)),
                    "baseline_prompt_hash": record.get("prompt_hash"),
                    "baseline_payload_sha256": sha_obj(payload),
                    "source_evidence_sha256": sha_obj(doc["source_evidence"]),
                    "own_summary_fallback": e["own_summary_fallback"],
                    "donor_component_id": e["donor_component_id"],
                })
            require(paired_candidate_docs[0] == paired_candidate_docs[1], "LF and LM candidates differ")
            episodes.append(e)
        baseline_summary[cohort] = {
            "n_users": len(original),
            "target_domain_counts": dict(Counter(e["target_domain"] for e in original)),
            "invalid_baseline_outputs": dict(invalids),
            "writer_files_hashed": len(writer_paths),
        }

    require(not (cohort_users["IO"] & cohort_users["CV"]), "Overlapping cohorts require joint clustering")
    require(len(systems) == 1 and len(identities) == 1 and len(payload_settings) == 1, "Mixed historical model/prompt identities")
    require(all(len(ds) == 1 for ds in component_domains.values()), "A bootstrap component spans target strata")
    require(sum(c == "IO" for c, _ in component_domains) == 420, "Expected 420 original donor components")
    require(len(requests) == 2424 and len({r["request_id"] for r in requests}) == 2424, "Request count/ID mismatch")
    # Fixed outcome-independent dispatch order balances conditions over elapsed time.
    requests.sort(key=lambda r: sha_obj([SEED, "execution-order", r["request_id"]]))
    episodes.sort(key=lambda e: (e["cohort"], e["episode_key"]))
    # Exercise the actual historical validator with a malformed synthetic output.
    # No HTTP requests or model inference occur in this check.
    import run_cross_domain_memory_use as base
    fixture = next(r for r in requests if r["candidate_aliases"][:10] != r["fallback_ranking"])
    invalid = {"raw_output": "not json", "response_model": base.MODEL,
               "finish_reason": "stop", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
               "transport_error": None, "http_status": 200}
    validation = base.validate_reader(invalid, {
        "candidates": [{"alias": a} for a in fixture["candidate_aliases"]],
        "cf_ranking": fixture["fallback_ranking"],
    })
    require(not validation["valid"] and validation["ranking"] == fixture["fallback_ranking"], "Invalid output did not restore original CF fallback")
    require(validation["ranking"] != fixture["candidate_aliases"][:10], "Fallback accidentally uses shuffled prefix")
    preflight = {
        "status": "passed", "model_calls_made": 0,
        "n_users": len(episodes), "n_formal_requests": len(requests),
        "condition_counts": dict(Counter(r["condition"] for r in requests)),
        "cohorts": baseline_summary, "IO_CV_user_overlap": 0,
        "checks": dict(all_checks),
        "same_F_M_permutation": True, "same_system_prompt": True,
        "same_server_identity": True, "same_generation_settings": True,
        "system_prompt_has_no_sorted_candidate_assertion": True,
        "source_text_and_position_unchanged": True,
        "fallback_uses_original_CF_top10_not_hash_prefix": True,
        "synthetic_invalid_output_fallback_fixture_passed": True,
        "server_identity": json.loads(next(iter(identities))),
        "generation_settings": json.loads(next(iter(payload_settings))),
        "caveat": "Request identity checks do not establish current runtime identity; six technical replays and server provenance checks remain launch gates.",
    }
    protocol = {
        "schema_version": 1, "experiment_id": "memory_order_mechanism_v1",
        "status": "draft_not_frozen", "model_calls_authorized_by_user": True,
        "question": "Does candidate presentation order moderate the summary-versus-facts ranking difference when explicit CF scores and ranks remain visible?",
        "intervention": "Only permute the historical user-JSON candidates array; preserve all other request content and settings exactly.",
        "candidate_order": {"seed": SEED, "method": "Sort alias by SHA256(canonical_JSON([seed,cohort,user_id,target_domain,alias])); alias breaks ties", "same_permutation_for_F_and_M": True},
        "dispatch_order": "Sort formal request_id by SHA256(canonical_JSON([seed,'execution-order',request_id])); fixed before outcomes",
        "cohorts": baseline_summary,
        "conditions": {"new": ["LF_hash", "LM_hash"], "reused": ["LF", "LM"]},
        "calls": {"formal_reader_logical_requests": 2424, "technical_reader_requests": 6, "writer": 0, "encoder": 0, "technical_retries": 0, "formal_retries": 0},
        "primary": {"cohort": "IO", "metric": "hr10", "estimand": "K=(LM_hash-LF_hash)-(LM-LF)", "confidence_level": 0.95, "minimum_meaningful_interaction": 0.01, "family_size": 1},
        "bootstrap": {"draws": 10000, "root_seed": 20261111, "rng": "numpy.random.SeedSequence(20261111).spawn(2), children assigned IO then CV", "IO": "Paired resampling of original donor components within target-domain strata", "CV": "Paired resampling of users within target-domain strata", "cross_cohort_user_overlap": 0, "CI": "Two-sided percentile"},
        "explanatory": ["NDCG interaction", "CV HR and NDCG interactions", "CV-minus-IO interaction differences using independent bootstrap streams", "Delta_M=LM_hash-LM and Delta_F=LF_hash-LF", "All four condition means", "Four-condition 16-cell hit transitions", "Within-order LM-LF", "Invalid rates and own-summary-fallback counts"],
        "failure_policy": {"primary": "Invalid reader ranking uses ORIGINAL CF top10, never hash-list prefix", "sensitivity": ["strict_zero", "common_valid_four_conditions", "exclude_own_summary_fallback"], "invalid_output_retry": False, "incomplete_transport": "Do not silently impute missing records; require completion and physical receipt reconciliation before final analysis"},
        "decision_rules": {"positive_interaction": "95% lower bound >0", "at_least_1pp_interaction": "95% lower bound >0.01", "exclude_1pp_or_greater": "95% upper bound <0.01", "wide_interval": "Unresolved; never treat p>0.05 as mechanism exclusion", "summary_repair": "K>0 alone is insufficient: inspect absolute Delta_M and Delta_F; gap closure caused only by F deterioration is not summary rescue"},
        "scope": ["One fixed hash presentation policy", "Positive-injected fixed 50-candidate conditional ranking", "No claim about internal anchoring mechanism", "CV is a predeclared explanatory domain check, not confirmation of a previously established CV deficit", "840 IO users may not resolve a 1pp interaction"],
        "execution_gates": ["Prepare preflight passed", "Parent code review", "Model/reference/template/server identity matched", "Six predeclared technical replays pass exact output/ranking/usage checks", "Input and code hashes frozen before formal calls"],
    }
    write_json(run / "prepared" / "episodes.json", episodes)
    write_json(run / "prepared" / "requests.json", requests)
    write_json(run / "prepared" / "preflight.json", preflight)
    write_json(run / "inputs.json", {"files": manifest, "n_files": len(manifest)})
    write_json(run / "protocol.json", protocol)
    print(json.dumps({"status": "prepared_not_frozen", "users": len(episodes), "requests": len(requests), "input_files": len(manifest), "run": run_rel}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run", default=RUN)
    args = parser.parse_args()
    build(args.root.resolve(), args.run)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audited exploratory D1/D2 reporting. Refuses every partial inference run."""
from __future__ import annotations
import argparse, csv, hashlib, html, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".vendor"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
from report_attribution import boot, holm, html_table
from personal_rec.run import digest
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar

READERS = ("qwen3b", "qwen7b")
METRICS = ("ndcg_at_10", "recall_at_10")
COST_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "memory_payload_tokens",
               "candidate_payload_tokens", "memory_build_input", "memory_build_output",
               "memory_update_input", "memory_update_output")
D1 = [f"d1_{s}_{m}" for s in ("clean", "lag180", "wrong") for m in ("none", "facts", "summary")]
D2 = [f"d2_{p}_{m}" for p in ("AA", "AB", "BA", "BB") for m in ("aligned", "omitted", "permuted")]
METHODS = D1 + D2
STATES = ("clean", "lag180", "wrong")

def read(path):
    return json.loads(Path(path).read_text())

def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

def csvwrite(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def identity(model):
    return {k: v for k, v in model.items() if k != "device"}

def preflight(run, reused):
    """Check completeness before opening any result or call ledger."""
    roots = {Path(c["reuse_run"]) for c in reused} | {run}
    paths = {}
    missing = []
    for root in sorted(roots):
        for reader in READERS:
            shards = sorted((root / reader).glob("shard_*"))
            if root == run:
                expected = [root / reader / f"shard_{i}" for i in range(2)]
                if shards != expected:
                    missing.append(f"{root}/{reader}: expected exactly shard_0 and shard_1")
                shards = expected
            elif not shards:
                missing.append(f"{root}/{reader}: no completed source shards")
            for shard in shards:
                for name in ("DONE.json", "results.json", "config.json", "calls.jsonl"):
                    if not (shard / name).exists():
                        missing.append(str(shard / name))
            paths[root, reader] = shards
    if missing:
        raise RuntimeError("Refusing partial report before reading outcomes:\n" + "\n".join(missing))
    return paths

def load_prepared(prepared):
    cases = read(prepared / "cases.json")
    reused = read(prepared / "reused_cases.json")
    manifest = read(prepared / "manifest.json")
    assert len(cases) == manifest["new_cases_per_reader"] == 960
    assert len(reused) == manifest["reused_cases_per_reader"] == 384
    assert digest(cases) == manifest["cases_sha256"]
    assert digest(reused) == manifest["reused_cases_sha256"]
    index = {(c["request_id"], c["method"]): c for c in cases + reused}
    assert len(index) == 1344
    assert Counter(c["method"] for c in index.values()) == Counter({m: 64 for m in METHODS})
    requests = {q["id"]: q for q in read(prepared / "requests.json")}
    states = {s["request_id"]: s for s in read(prepared / "states.json")}
    assert len(requests) == len(states) == len({q["user_id"] for q in requests.values()}) == 64
    assert set(states) == set(requests)
    for rid, q in requests.items():
        st = states[rid]
        lag = [e for e in q["history"] if e["timestamp"] < st["cutoff"]]
        assert st["cutoff"] == q["target_timestamp"] - 180 * 86400
        assert st["own_events"] == len(q["history"]) and st["lag_events"] == len(lag)
        assert st["lag_changed"] == (lag != q["history"]) and st["lag_empty"] == (not lag)
        histories = {"clean": q["history"], "lag180": lag,
                     "wrong": requests[st["donor_request_id"]]["history"]}
        reference = index[rid, "d1_clean_none"]
        for state in STATES:
            base = index[rid, f"d1_{state}_none"]
            for memory in ("none", "facts", "summary"):
                c = index[rid, f"d1_{state}_{memory}"]
                assert c["tool_state_history_sha256"] == digest(histories[state])
                assert c["tool_state_events"] == len(histories[state])
                assert all(e["timestamp"] < q["target_timestamp"] for e in histories[state])
                assert c["visible_ids"] == reference["visible_ids"]
                assert c["alias_to_item"] == reference["alias_to_item"]
                assert c["visible_scores"] == base["visible_scores"]
                assert c["messages"][0] == reference["messages"][0]
                assert c["messages"][1]["content"].split("\nCandidates:\n", 1)[1] == base["messages"][1]["content"].split("\nCandidates:\n", 1)[1]
        permutation = None
        for pair in ("AA", "AB", "BA", "BB"):
            base = index[rid, f"d2_{pair}_aligned"]
            metadata = {}
            for line, row in zip(base["messages"][1]["content"].split("\nCandidates:\n", 1)[1].splitlines(), base["visible_scores"]):
                metadata[row["item_id"]] = line.split(" | ", 2)[2]
            for mode in ("aligned", "omitted", "permuted"):
                c = index[rid, f"d2_{pair}_{mode}"]
                assert c["visible_scores"] == base["visible_scores"]
                assert c["visible_ids"] == base["visible_ids"]
                assert set(c["visible_ids"]) == set(reference["visible_ids"])
                assert c["alias_to_item"] == reference["alias_to_item"]
                assert c["messages"][0] == reference["messages"][0] and c["memory_text"] == ""
                mapping = c["metadata_item_mapping"]
                if mode == "permuted":
                    assert set(mapping) == set(mapping.values()) == set(c["visible_ids"])
                    assert all(k != v for k, v in mapping.items())
                    if permutation is None:
                        permutation = mapping
                    assert permutation == mapping
                lines = []
                for row in c["visible_scores"]:
                    line = row["alias"] + " | score=" + row["display_score"]
                    if mode != "omitted":
                        line += " | " + metadata[mapping[row["item_id"]]]
                    lines.append(line)
                assert c["messages"][1]["content"].split("\nCandidates:\n", 1)[1] == "\n".join(lines)
    assert sum(s["lag_changed"] for s in states.values()) == 42
    for c in index.values():
        assert digest(c["messages"]) == c["prompt_messages_sha256"]
        q = requests[c["request_id"]]
        assert c["target_id"] == q["target_id"] and c["user_id"] == q["user_id"]
        assert c["history_sha256"] == digest(q["history"])
    return cases, reused, index, manifest, requests, states

def load_results(run, prepared, cases, reused, index, manifest, requests, states, paths):
    from transformers import AutoTokenizer
    rows, files, costs, models = [], [], {}, {}
    root_cases = {}
    for root, _ in paths:
        if root not in root_cases:
            source = read(root / "prepared" / "cases.json")
            root_cases[root] = {(c["request_id"], c["method"]): c for c in source}
            assert len(root_cases[root]) == len(source)
    check_count = 0
    for reader in READERS:
        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / "data/models" / ("Qwen2.5-3B-Instruct" if reader == "qwen3b" else "Qwen2.5-7B-Instruct"),
            local_files_only=True)
        source_rows, physical, shard_counts = {}, {}, []
        for (root, current_reader), shards in paths.items():
            if current_reader != reader:
                continue
            found = {}
            for shard in shards:
                config = read(shard / "config.json")
                done = read(shard / "DONE.json")
                data = read(shard / "results.json")
                assert config["model"]["dtype"] == "torch.bfloat16"
                assert config["args"]["reader"] == reader
                assert config["cases_sha256"] == digest(list(root_cases[root].values()))
                model = identity(config["model"])
                if reader not in models:
                    models[reader] = model
                assert models[reader] == model, (reader, str(shard), "reader identity changed")
                assert done["rows"] == len(data)
                assert done["users"] == len({r["user_id"] for r in data})
                assert done["actual_calls"] == sum(not r["cache_hit"] for r in data)
                ledger = {}
                lines = [json.loads(line) for line in (shard / "calls.jsonl").read_text().splitlines() if line]
                for call in lines:
                    cid = call["call_id"]
                    if cid in ledger:
                        assert ledger[cid] == call, (str(shard), cid, "conflicting duplicate ledger entries")
                    ledger[cid] = call
                    assert identity(call["model_identity"]) == model
                for result in data:
                    key = result["request_id"], result["method"]
                    assert key not in found
                    assert key in root_cases[root]
                    assert result["call_id"] in ledger
                    found[key] = (result, shard, ledger[result["call_id"]], config)
                files.append({"path": str(shard / "results.json"),
                              "sha256": hashlib.sha256((shard / "results.json").read_bytes()).hexdigest(),
                              "config_sha256": hashlib.sha256((shard / "config.json").read_bytes()).hexdigest(),
                              "ledger_sha256": hashlib.sha256((shard / "calls.jsonl").read_bytes()).hexdigest(),
                              "done_sha256": hashlib.sha256((shard / "DONE.json").read_bytes()).hexdigest(),
                              "rows": len(data), "new_run": root == run})
                if root == run:
                    assert config["cases_sha256"] == manifest["cases_sha256"]
                    assert len(data) == 480
                    for cid, call in ledger.items():
                        key = shard.name, cid
                        assert key not in physical
                        physical[key] = call
                    shard_counts.append({"shard": shard.name, "logical_rows": len(data),
                                         "ledger_lines": len(lines), "deduplicated_physical_calls": len(ledger),
                                         "cache_hits_in_final_pass": sum(r["cache_hit"] for r in data),
                                         "fresh_calls_in_final_pass": done["actual_calls"]})
            source_rows[root] = found
            if root == run:
                assert set(found) == {(c["request_id"], c["method"]) for c in cases}
        for c in cases + reused:
            root = Path(c.get("reuse_run", str(run)))
            old_method = c.get("reuse_method", c["method"])
            source_key = c["request_id"], old_method
            result, shard, logged_call, config = source_rows[root][source_key]
            original = root_cases[root][source_key]
            assert c["messages"] == original["messages"], (source_key, "reuse prompt differs")
            for k in ("target_id", "user_id", "target_timestamp", "visible_ids", "allowed_aliases",
                      "alias_to_item", "visible_scores", "history_sha256", "candidates_sha256"):
                assert c[k] == original[k] == result[k], (source_key, k)
            assert result["status"] == "ok" and result["reader"] == reader
            call = read(shard / "call_cache" / (result["call_id"] + ".json"))
            assert call == logged_call
            assert call["model_identity"] == config["model"]
            prompt = tokenizer.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)
            assert call["prompt"] == prompt
            assert call["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
            assert call["call_id"] == digest([prompt, sorted(c["allowed_aliases"]),
                                               call["model_identity"], call["grammar_version"]])
            assert call["token_source"] == "tokenizer_actual" and call["stage"] == "query"
            assert len(tokenizer.encode(prompt, add_special_tokens=False)) == c["prepared_input_tokens"] == result["input_tokens"] == call["input_tokens"]
            assert len(call["output_token_ids"]) == result["output_tokens"] == call["output_tokens"]
            grammar = UniqueRankingGrammar(tokenizer, c["allowed_aliases"], 10)
            grammar.validate(call["output_token_ids"])
            assert grammar.version == result["grammar_version"] == call["grammar_version"]
            assert call["max_new_tokens"] == grammar.max_new_tokens
            aliases = json.loads(call["text"])
            assert aliases == result["output_aliases"]
            assert len(aliases) == len(set(aliases)) == 10
            ranking = [c["alias_to_item"][alias] for alias in aliases]
            assert ranking == result["ranking"] and set(ranking) <= set(c["visible_ids"])
            assert result["total_tokens"] == result["input_tokens"] + result["output_tokens"] <= result["budget"]
            for metric, value in ranking_metrics(ranking, c["target_id"], 10).items():
                assert abs(value - result[metric]) < 1e-12
            row = dict(result)
            row.update({k: v for k, v in c.items() if k not in ("messages", "memory_text")})
            row.update(reader=reader, result_source=str(shard), reused_baseline="reuse_run" in c,
                       source_method=old_method, lag_changed=states[c["request_id"]]["lag_changed"],
                       group="1-4" if c["target_history_length"] < 5 else "5+")
            rows.append(row)
            check_count += 1
        assert 0 < len(physical) <= 960
        costs[reader] = {
            "logical_new_rows": 960, "logical_reused_rows": 384,
            "physical_new_reader_calls": len(physical),
            "distinct_new_prompt_call_ids": len({cid for _, cid in physical}),
            "input_tokens": sum(c["input_tokens"] for c in physical.values()),
            "output_tokens": sum(c["output_tokens"] for c in physical.values()),
            "generation_seconds": sum(c["elapsed_seconds"] for c in physical.values()),
            "shards": shard_counts,
            "policy": "New calls.jsonl only; deduplicate within each shard by call_id. Across shards count separate executions. Old baseline calls are excluded."
        }
    assert len(rows) == 2688
    assert Counter((r["reader"], r["method"]) for r in rows) == Counter({(r, m): 64 for r in READERS for m in METHODS})
    direct = read(prepared / "direct_results.json")
    assert len(direct) == len({(r["request_id"], r["method"]) for r in direct}) == 576
    for row in direct:
        q = requests[row["request_id"]]
        visible = index[row["request_id"], "d1_clean_none"]["visible_ids"]
        assert row["user_id"] == q["user_id"] and row["target_id"] == q["target_id"]
        assert len(row["ranking"]) == len(set(row["ranking"])) == 10 and set(row["ranking"]) <= set(visible)
        for metric, value in ranking_metrics(row["ranking"], row["target_id"], 10).items():
            assert abs(value - row[metric]) < 1e-12
        row.update(reader="backend", group="1-4" if q["target_history_length"] < 5 else "5+",
                   lag_changed=states[row["request_id"]]["lag_changed"], target_history_length=q["target_history_length"],
                   total_tokens=0, experiment="D1", tool_state=row["method"].split("_")[1])
    return rows, direct, costs, files, models, check_count

def audit_memory_costs(index):
    manifest = read("runs/attribution_v1/prepared/manifest.json")
    historical_calls = {}
    for (rid, method), c in index.items():
        if method != "d1_clean_summary":
            continue
        path = Path(manifest["memory_files"][rid])
        if not path.exists() and "/agent4rec/" in str(path):
            path = ROOT / str(path).split("/agent4rec/", 1)[1]
        memory = read(path)
        assert memory["call_ids"] == c["memory_call_ids"] and memory["summary"] == c["memory_text"]
        costs = {f"memory_{s}_{d}": 0 for s in ("build", "update") for d in ("input", "output")}
        for cid in memory["call_ids"]:
            cache = path.parent.parent / "call_cache" / (cid + ".json")
            call = read(cache)
            assert call["stage"] in ("build", "update")
            for d in ("input", "output"):
                costs[f"memory_{call['stage']}_{d}"] += call[d + "_tokens"]
            historical_calls[str(cache)] = call
        assert all(costs[k] == c[k] for k in costs)
        for state in STATES:
            other = index[rid, f"d1_{state}_summary"]
            assert all(other[k] == c[k] for k in costs)
            for mode in ("none", "facts"):
                no_writer = index[rid, f"d1_{state}_{mode}"]
                assert all(no_writer.get(k, 0) == 0 for k in costs) and not no_writer["memory_call_ids"]
    return {
        "new_writer_calls": 0, "reused_persistent_memories": 64,
        "historical_writer_calls": len(historical_calls),
        "historical_build_input_tokens": sum(c["input_tokens"] for c in historical_calls.values() if c["stage"] == "build"),
        "historical_build_output_tokens": sum(c["output_tokens"] for c in historical_calls.values() if c["stage"] == "build"),
        "historical_update_input_tokens": sum(c["input_tokens"] for c in historical_calls.values() if c["stage"] == "update"),
        "historical_update_output_tokens": sum(c["output_tokens"] for c in historical_calls.values() if c["stage"] == "update"),
        "policy": "Persistent original summaries are reused across readers/states. Construction/update are deployment costs, not new calls in discovery_v3. Facts serialize observed events without a writer LLM; CPU preparation cost is not an LLM token charge."
    }

def cohort_ids(requests, states, name):
    return sorted(rid for rid, q in requests.items()
                  if name == "all" or (name == "lag_changed" and states[rid]["lag_changed"])
                  or (name == "1-4" and q["target_history_length"] < 5)
                  or (name == "5+" and q["target_history_length"] >= 5))

def summarize(rows, direct, requests, states, reps):
    result = []
    all_rows = rows + direct
    for reader in (*READERS, "backend"):
        methods = METHODS if reader != "backend" else sorted({r["method"] for r in direct})
        for cohort in ("all", "lag_changed", "1-4", "5+"):
            ids = set(cohort_ids(requests, states, cohort))
            for method in methods:
                part = [r for r in all_rows if r["reader"] == reader and r["method"] == method and r["request_id"] in ids]
                assert len(part) == len(ids)
                s = {"reader": reader, "method": method, "cohort": cohort, "users": len(part),
                     "experiment": "D1" if method.startswith("d1_") else "D2"}
                for metric in METRICS:
                    b = boot([r[metric] for r in part], reps, f"summary:{reader}:{method}:{cohort}:{metric}")
                    s[metric], s[metric + "_ci_low"], s[metric + "_ci_high"] = b["mean"], b["ci_low"], b["ci_high"]
                for k in COST_FIELDS:
                    s[k] = float(np.mean([r.get(k, 0) for r in part]))
                s["memory_build_tokens"] = s["memory_build_input"] + s["memory_build_output"]
                s["memory_update_tokens"] = s["memory_update_input"] + s["memory_update_output"]
                s["query_llm_tokens"] = s["total_tokens"]
                s["first_query_from_rebuilt_memory_tokens"] = s["total_tokens"] + s["memory_build_tokens"] + s["memory_update_tokens"]
                result.append(s)
    return result

def calculate_contrasts(rows, direct, requests, states, reps):
    lookup = {(r["reader"], r["request_id"], r["method"]): r for r in rows + direct}
    output = []
    def contrast(reader, experiment, cohort, name, terms, family_kind="primary"):
        ids = cohort_ids(requests, states, cohort)
        for metric in METRICS:
            def value(rid, method):
                return lookup[(reader if method in METHODS else "backend", rid, method)][metric]
            deltas = [sum(weight * value(rid, method) for method, weight in terms.items()) for rid in ids]
            c = {"reader": reader, "experiment": experiment, "cohort": cohort,
                 "contrast": name, "metric": metric, "terms": terms,
                 "family_kind": family_kind,
                 "family": f"{experiment}:{family_kind}:{reader}:{metric}:{cohort}"}
            c.update(boot(deltas, reps, json.dumps(c, sort_keys=True), True))
            output.append(c)
    for reader in READERS:
        for cohort in ("all", "lag_changed"):
            for state in STATES:
                for memory in ("facts", "summary"):
                    contrast(reader, "D1", cohort, f"d1_{state}_{memory}_minus_none",
                             {f"d1_{state}_{memory}": 1, f"d1_{state}_none": -1})
                    if state != "clean":
                        contrast(reader, "D1", cohort, f"d1_{state}_{memory}_interaction_vs_clean",
                                 {f"d1_{state}_{memory}": 1, f"d1_{state}_none": -1,
                                  f"d1_clean_{memory}": -1, "d1_clean_none": 1})
            for state in STATES:
                for memory in ("none", "facts", "summary"):
                    method = f"d1_{state}_{memory}"
                    contrast(reader, "D1", cohort, method + "_minus_state_direct",
                             {method: 1, f"d1_{state}_direct": -1}, "baseline_challenge")
                    if state != "clean":
                        contrast(reader, "D1", cohort, method + "_minus_fresh_direct",
                                 {method: 1, "d1_clean_direct": -1}, "baseline_challenge")
        for pair in ("AA", "AB", "BA", "BB"):
            for mode in ("omitted", "permuted"):
                contrast(reader, "D2", "all", f"d2_{pair}_{mode}_minus_aligned",
                         {f"d2_{pair}_{mode}": 1, f"d2_{pair}_aligned": -1})
        for mode in ("aligned", "omitted", "permuted"):
            contrast(reader, "D2", "all", f"d2_{mode}_crossed_minus_matched",
                     {f"d2_AB_{mode}": .5, f"d2_BA_{mode}": .5,
                      f"d2_AA_{mode}": -.5, f"d2_BB_{mode}": -.5})
    for cohort in ("all", "lag_changed"):
        for state in STATES:
            for alternative in ("pop_tiebreak", "rrf_fresh_content"):
                contrast("backend", "D1", cohort, f"d1_{state}_{alternative}_minus_direct",
                         {f"d1_{state}_{alternative}": 1, f"d1_{state}_direct": -1}, "backend_variants")
    groups = defaultdict(list)
    for c in output:
        groups[c["family"]].append(c)
    for family in groups.values():
        holm(family)
        for c in family:
            c["family_size"] = len(family)
    # Sensitivity analysis, not a replacement for the frozen per-reader families.
    for experiment in ("D1", "D2"):
        selected = [c for c in output if c["experiment"] == experiment and c["family_kind"] == "primary"]
        copies = [dict(c) for c in selected]
        holm(copies)
        for original, copy in zip(selected, copies):
            original["p_holm_experiment_global"] = copy["p_holm"]
            original["experiment_global_family_size"] = len(copies)
    selected = [c for c in output if c["family_kind"] == "primary"]
    copies = [dict(c) for c in selected]
    holm(copies)
    for original, copy in zip(selected, copies):
        original["p_holm_all_primary_global"] = copy["p_holm"]
        original["all_primary_global_family_size"] = len(copies)
    return output

def plot_results(summary, contrasts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    sm = {(s["reader"], s["method"], s["cohort"]): s for s in summary}
    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(dest / (name + "." + extension), dpi=210, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharey=True)
    for row, cohort in enumerate(("all", "lag_changed")):
        for col, reader in enumerate(READERS):
            ax = axes[row, col]
            for mode, color in (("none", "#64748b"), ("facts", "#087e8b"), ("summary", "#d97706")):
                data = [sm[reader, f"d1_{state}_{mode}", cohort] for state in STATES]
                means = np.array([r["ndcg_at_10"] for r in data])
                lows = np.array([r["ndcg_at_10_ci_low"] for r in data])
                highs = np.array([r["ndcg_at_10_ci_high"] for r in data])
                ax.errorbar(range(3), means, yerr=[means-lows, highs-means],
                            label=mode, marker="o", capsize=3, color=color)
            direct = [sm["backend", f"d1_{state}_direct", cohort]["ndcg_at_10"] for state in STATES]
            ax.plot(range(3), direct, "--", color="#7c3aed", label="state direct (0 LLM)")
            ax.axhline(direct[0], color="#16a34a", ls=":", label="fresh state repair (0 LLM)")
            ax.set_xticks(range(3), ["Clean", "Lag 180 days", "Wrong user"])
            ax.set_title(f"{reader}, {cohort}, n={data[0]['users']}")
            ax.set_ylabel("Sampled NDCG@10")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("D1: conditional ranking; marginal 95% user bootstrap intervals")
    save(fig, "d1_state_quality")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    for ax, reader in zip(axes, READERS):
        chosen = [c for c in contrasts if c["reader"] == reader and c["metric"] == "ndcg_at_10"
                  and c["family_kind"] == "primary" and "interaction_vs_clean" in c["contrast"]]
        for j, c in enumerate(chosen):
            ax.errorbar(c["mean"], j, xerr=[[max(0, c["mean"]-c["ci_low"])],
                                          [max(0, c["ci_high"]-c["mean"])]],
                        fmt="o", capsize=3, color="#087e8b" if c["cohort"] == "all" else "#d97706")
        ax.set_yticks(range(len(chosen)), [c["cohort"] + " / " + c["contrast"].replace("d1_", "").replace("_interaction_vs_clean", "") for c in chosen])
        ax.axvline(0, color="gray", ls="--")
        ax.set_title(reader)
        ax.set_xlabel("Memory-effect change relative to clean state")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("D1: paired differences in differences, exploratory 95% intervals")
    save(fig, "d1_memory_interactions")
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharex=True, sharey=True)
    for ax, reader in zip(axes, READERS):
        chosen = [c for c in contrasts if c["reader"] == reader and c["metric"] == "ndcg_at_10" and c["experiment"] == "D2"]
        for j, c in enumerate(chosen):
            ax.errorbar(c["mean"], j, xerr=[[max(0, c["mean"]-c["ci_low"])],
                                          [max(0, c["ci_high"]-c["mean"])]],
                        fmt="o", capsize=3, color="#087e8b")
        ax.set_yticks(range(len(chosen)), [c["contrast"].replace("d2_", "") for c in chosen])
        ax.axvline(0, color="gray", ls="--")
        ax.set_title(reader)
        ax.set_xlabel("Paired change in sampled NDCG@10")
        ax.grid(axis="x", alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("D2: metadata alignment and crossed-ranker effects, exploratory 95% intervals")
    save(fig, "d2_semantic_effects")


def behavior_diagnostics(rows, reps):
    """Target-label-free behavior diagnostics, distinct from recommendation utility."""
    def ranks(values):
        x = np.asarray(values, dtype=float)
        order = np.argsort(x, kind="stable")
        result = np.empty(len(x), dtype=float)
        i = 0
        while i < len(x):
            j = i + 1
            while j < len(x) and x[order[j]] == x[order[i]]:
                j += 1
            result[order[i:j]] = (i + j - 1) / 2 + 1
            i = j
        return result
    def rho(values):
        ranked = ranks(values)
        if np.std(ranked) == 0:
            return None
        return float(np.corrcoef(np.arange(1, len(values)+1), ranked)[0, 1])
    per_condition, condition_summary = [], []
    for row in rows:
        ranking, visible = row["ranking"], row["visible_ids"]
        positions = {item: i for i, item in enumerate(visible)}
        scores = {x["item_id"]: float(x["display_score"]) for x in row["visible_scores"]}
        score_order = sorted(visible, key=lambda item: (-scores[item], positions[item]))
        itemset = set(ranking)
        per_condition.append({
            "reader":row["reader"], "method":row["method"], "request_id":row["request_id"],
            "input_top10_overlap":len(itemset & set(visible[:10])) / 10,
            "score_top10_overlap":len(itemset & set(score_order[:10])) / 10,
            "input_order_rho_returned10":rho([positions[item] for item in ranking]),
            "score_order_rho_returned10":rho([-scores[item] for item in ranking]),
            "score_cutoff_tie":int(scores[score_order[9]] == scores[score_order[10]]),
            "all_scores_constant":int(len(set(scores.values())) == 1)
        })
    behavior_fields = ["input_top10_overlap", "score_top10_overlap", "input_order_rho_returned10",
                       "score_order_rho_returned10", "score_cutoff_tie", "all_scores_constant"]
    for reader in READERS:
        for method in METHODS:
            part = [r for r in per_condition if r["reader"] == reader and r["method"] == method]
            s = {"reader":reader, "method":method, "users":len(part)}
            for field in behavior_fields:
                values = [r[field] for r in part if r[field] is not None]
                b = boot(values, reps, f"behavior:{reader}:{method}:{field}")
                s[field], s[field+"_ci_low"], s[field+"_ci_high"], s[field+"_valid_users"] = b["mean"], b["ci_low"], b["ci_high"], len(values)
            condition_summary.append(s)
    lookup = {(r["reader"],r["request_id"],r["method"]):r for r in rows}
    ids = sorted({r["request_id"] for r in rows})
    per_pair, pair_summary = [], []
    pair_fields = ("exact_ranking_same", "top10_set_same", "top10_jaccard", "same_item_same_rank")
    for reader in READERS:
        for pair in ("AA","AB","BA","BB"):
            for mode in ("omitted","permuted"):
                values = []
                for rid in ids:
                    a = lookup[reader,rid,f"d2_{pair}_aligned"]["ranking"]
                    b = lookup[reader,rid,f"d2_{pair}_{mode}"]["ranking"]
                    sa,sb = set(a),set(b)
                    v = {"reader":reader, "source_pair":pair, "metadata_mode":mode, "request_id":rid,
                         "exact_ranking_same":int(a==b), "top10_set_same":int(sa==sb),
                         "top10_jaccard":len(sa & sb)/len(sa | sb),
                         "same_item_same_rank":sum(x==y for x,y in zip(a,b))/10}
                    values.append(v);per_pair.append(v)
                s = {"reader":reader, "source_pair":pair, "metadata_mode":mode, "users":len(values)}
                for field in pair_fields:
                    b = boot([v[field] for v in values], reps, f"pair_behavior:{reader}:{pair}:{mode}:{field}")
                    s[field],s[field+"_ci_low"],s[field+"_ci_high"] = b["mean"],b["ci_low"],b["ci_high"]
                pair_summary.append(s)
    return {
        "condition_summary":condition_summary, "pair_summary":pair_summary,
        "per_request_condition":per_condition, "per_request_pair":per_pair,
        "interpretation":"No heldout target or rating labels enter these diagnostics. Output changes measure sensitivity, not useful semantics. Exact invariance on this sample does not prove model-wide semantic independence. Rho compares order within the ten returned items; top-10 overlap measures selection. Score ties use original display position for the top-10 cutoff and are separately counted. Constant-score rho is undefined and excluded with its valid-user denominator reported."
    }

def render_report(summary, contrasts, costs, audit, behavior, out, args):
    def table(rows, columns):
        return html_table(rows, [(k, label) for k, label in columns])
    def crows(experiment, cohort):
        result = []
        for c in contrasts:
            if c["experiment"] == experiment and c["cohort"] == cohort and c["family_kind"] == "primary":
                row = dict(c)
                row["interval"] = f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}]"
                result.append(row)
        return result
    main_cols = [("reader", "Reader"), ("method", "条件"), ("users", "用户数"),
                 ("ndcg_at_10", "NDCG@10"), ("recall_at_10", "Recall@10"),
                 ("input_tokens", "查询输入"), ("output_tokens", "查询输出"),
                 ("memory_build_tokens", "历史构建"), ("memory_update_tokens", "历史更新")]
    contrast_cols = [("reader", "Reader"), ("contrast", "配对比较"), ("metric", "指标"),
                     ("mean", "均值差"), ("interval", "95% CI"), ("p_holm", "局部 Holm p"),
                     ("p_holm_experiment_global", "实验全局 Holm p"),
                     ("p_holm_all_primary_global", "全部主比较 Holm p")]
    body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>D1/D2：推荐状态可靠性与候选语义</title>
<style>body{max-width:1280px;margin:32px auto;padding:20px;font:15px/1.65 system-ui;color:#163047}table{border-collapse:collapse;font-size:12px}th,td{border-bottom:1px solid #d5dde5;padding:7px;text-align:right}th{text-align:center;background:#eef4f7}.scroll{overflow:auto}img{width:100%;height:auto}pre{white-space:pre-wrap;background:#f3f6f8;padding:14px}a{color:#076a85}.note{border-left:4px solid #d97706;padding:8px 15px;background:#fff8ec}</style>
<h1>推荐工具状态、个人记忆与候选语义：D1 / D2 探索实验</h1>"""
    body += f"<p>64 位已反复观察的真实 Amazon 用户，两个 BF16 reader，各 21 个逻辑条件。总计 {audit['logical_reader_rows']} 条结果，其中 {audit['logical_new_reader_rows']} 条为本轮条件、{audit['reused_baseline_rows']} 条复用逐字相同的旧提示；本轮实际生成 {audit['new_physical_reader_calls']} 次，无新 writer 调用。每条件均为同一 64 人，按用户配对。</p>"
    body += f"<p class='note'>所有结果均为开发样本上的探索性分析。状态落后 180 天与跨用户状态替换是人为压力测试，候选元数据置换也是人为扰动，不能当作现实错误发生率。所有条件的候选成员仍由干净 SVD 筛选为 top-20；因此本报告仅衡量给定候选池内的重排，未测试故障检索能否找回留出目标。滞后实际改变历史的用户有 {audit['lag_changed_users']} 人，空状态有 {audit['lag_empty_users']} 人。</p>"
    body += "<h2>全部条件：同一 64 位用户</h2><p>A=SVD，B=SASRec。D2 的首字母为候选显示顺序来源，次字母为数值分数来源。D1 显示顺序固定为随机顺序。查询输入已包括个人记忆、候选描述和进入上下文的工具分数；构建与更新另列，均为真实 tokenizer token。</p>"
    body += table([s for s in summary if s["cohort"] == "all"], main_cols)
    body += "<h2>D1：文字记忆与状态故障交互</h2><p>先比较每种状态下 facts / summary − none，再计算该记忆效果相对于 clean 状态的变化。正的差分之差并不自动意味着恢复了质量：需同时查看绝对效果、干净状态损失及 fresh-state 直接修复基线。</p>"
    body += '<img src="figures/d1_state_quality.png" alt="D1 all states and readers"><img src="figures/d1_memory_interactions.png" alt="D1 paired memory interactions">'
    body += "<h3>全部 64 人</h3>" + table(crows("D1", "all"), contrast_cols)
    body += "<h3>仅滞后改变状态的 42 人</h3><p>该子集由历史是否被固定 180 天截断改变定义，不依据目标排名或观察到的提升选择。</p>"
    body += table([s for s in summary if s["cohort"] == "lag_changed" and s["experiment"] == "D1"], main_cols)
    body += table(crows("D1", "lag_changed"), contrast_cols)
    body += "<h2>D1：零 LLM 成本挑战</h2><p>direct 使用对应状态直接排序；clean direct 即 fresh-state 修复。pop_tiebreak 仅在状态分数相同时按离线流行度破平；rrf_fresh_content 使用该状态排名与当前真实历史的内容排名做固定 RRF。它们仍有 CPU 开销，零成本仅指 LLM token。辅助比较单独作 Holm 校正，不纳入事先的主比较家族。</p>"
    aux = []
    for c in contrasts:
        if c["family_kind"] != "primary" and c["metric"] == "ndcg_at_10" and c["cohort"] == "all":
            aux.append(dict(c, interval=f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}]"))
    body += table(aux, [("reader", "Reader"), ("contrast", "辅助比较"), ("mean", "NDCG 差"),
                        ("interval", "95% CI"), ("p_holm", "辅助家族 Holm p")])
    body += "<h2>D2：数值 / 顺序来源与候选语义</h2><p>每个来源格分别比较 omitted−aligned、permuted−aligned。crossed−matched 定义为 0.5×(AB+BA−AA−BB)，逐用户计算。省略元数据改变输入长度；置换保留描述文本多重集但打乱描述与候选身份的对应。两者都不能单独证明 LLM 的内部融合或推理机制。</p>"
    body += '<img src="figures/d2_semantic_effects.png" alt="D2 paired metadata contrasts">'
    body += table(crows("D2", "all"), contrast_cols)
    body += "<h3>不使用目标标签的行为诊断</h3><p>以下统计只依赖输入和输出。排名改变说明语义扰动影响了决策，不说明改变有益；质量差异未显著也不等于未使用语义。rho 仅在已返回的十项内衡量顺序，top-10 重合衡量选择。分数相同的候选按原显示位置破平，并单独报告cutoff tie；常数分数的相关性未定义。</p>"
    body += table(behavior["pair_summary"], [("reader","Reader"),("source_pair","来源格"),("metadata_mode","相对aligned"),("exact_ranking_same","完整排名相同比例"),("top10_set_same","top10集合相同比例"),("top10_jaccard","平均Jaccard"),("same_item_same_rank","相同位置比例")])
    body += table(behavior["condition_summary"], [("reader","Reader"),("method","条件"),("input_top10_overlap","与输入前10重合"),("score_top10_overlap","与分数前10重合"),("input_order_rho_returned10","输入顺序rho"),("score_order_rho_returned10","分数顺序rho"),("score_cutoff_tie","分数cutoff平局比例")])
    body += '<p><a href="behavior.json">行为诊断与逐请求数据</a> · <a href="behavior_pairs.csv">语义扰动配对CSV</a> · <a href="behavior_conditions.csv">顺序和分数遵循CSV</a></p>'
    body += "<h2>历史长度分组</h2><p>1–4 与 5+ 各 32 人。以下仅作描述；某组显著、另一组不显著不能替代组间交互检验。</p>"
    body += table([s for s in summary if s["cohort"] in ("1-4", "5+")],
                  [("reader", "Reader"), ("cohort", "历史长度"), ("method", "条件"),
                   ("ndcg_at_10", "NDCG@10"), ("recall_at_10", "Recall@10"), ("query_llm_tokens", "每次查询 token")])
    body += "<h2>统计口径</h2>"
    body += f"<p>每个请求对应一位用户。{args.bootstrap_replicates} 次用户 bootstrap 给出边际 95% 区间，配对差异用 20,000 次双侧 sign-flip；CI 未作同时覆盖调整。D1 局部家族为每 reader×metric×cohort 的 10 个主比较；D2 为每 reader×metric 的 11 个主比较。D1 两个 cohort 重叠，全局敏感性校正将它们同时计入：D1 共 80 项、D2 共 44 项，全部主比较共 124 项。全局校正补充局部口径，不把已观察用户变成独立验证集。区间跨零不能解释为等价或无效。</p>"
    body += "<h2>成本与复跑</h2><p>summary 的持久记忆构建/更新费用来自旧 writer 的实际调用，未在每个状态或 reader 上重复执行。本轮实际调用台账只计新 run 的 calls.jsonl，按 reader、shard、call_id 去重；跨 shard 的相同请求若实际执行仍分别计数。查询平均成本使用逻辑请求，以免缓存模式改变某条件的部署成本。CSV 另列 first_query_from_rebuilt_memory_tokens=查询+历史构建+历史更新；已经存在记忆时每次只付查询 token，未假设未来查询次数以摊销。facts 无 writer token，但仍有 CPU 序列化开销。不同条件平均输入长度不同，本实验不是严格相同总预算曲线。</p>"
    body += "<pre>" + html.escape(json.dumps(costs, ensure_ascii=False, indent=2)) + "</pre>"
    body += "<p>复跑（全部 shard 完成后）：</p><pre>" + html.escape(
        f"python scripts/report_discovery_v3.py --prepared {args.prepared} --run-dir {args.run_dir} --output {args.output}") + "</pre>"
    body += '<p><a href="summary.csv">全部条件 CSV</a> · <a href="summary.json">条件 JSON</a> · <a href="contrasts.json">全部配对比较</a> · <a href="logical_results.json">逐请求结果</a> · <a href="costs.json">成本台账</a> · <a href="audit.json">完整审计</a></p></html>'
    (out / "results.html").write_text(body)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default="runs/discovery_v3/llm/prepared")
    parser.add_argument("--run-dir", default="runs/discovery_v3/llm")
    parser.add_argument("--output", default="reports/discovery_v3/llm")
    parser.add_argument("--bootstrap-replicates", type=int, default=4000)
    args = parser.parse_args()
    prepared, run, out = Path(args.prepared), Path(args.run_dir), Path(args.output)
    cases, reused, index, manifest, requests, states = load_prepared(prepared)
    paths = preflight(run, reused)
    rows, direct, costs, files, models, checked = load_results(run, prepared, cases, reused, index, manifest, requests, states, paths)
    costs["memory"] = audit_memory_costs(index)
    costs["totals"] = {"new_reader_calls": sum(costs[r]["physical_new_reader_calls"] for r in READERS),
                       "new_writer_calls": 0,
                       "new_input_tokens": sum(costs[r]["input_tokens"] for r in READERS),
                       "new_output_tokens": sum(costs[r]["output_tokens"] for r in READERS)}
    summary = summarize(rows, direct, requests, states, args.bootstrap_replicates)
    contrasts = calculate_contrasts(rows, direct, requests, states, args.bootstrap_replicates)
    behavior = behavior_diagnostics(rows, args.bootstrap_replicates)
    audit = {
        "complete": True, "scope": manifest["scope"], "users": 64,
        "logical_reader_rows": len(rows), "logical_new_reader_rows": 1920,
        "reused_baseline_rows": 768, "new_physical_reader_calls": costs["totals"]["new_reader_calls"],
        "new_writer_calls": 0, "checked_prompt_metric_grammar_rows": checked,
        "conditions_per_reader": 21, "users_per_condition": 64,
        "lag_changed_users": sum(s["lag_changed"] for s in states.values()),
        "lag_unchanged_users": sum(not s["lag_changed"] for s in states.values()),
        "lag_empty_users": sum(s["lag_empty"] for s in states.values()),
        "candidate_filter": "Clean SVD top-20 for every condition; conditional reranking only",
        "cases_sha256": manifest["cases_sha256"], "reused_cases_sha256": manifest["reused_cases_sha256"],
        "report_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((prepared / "manifest.json").read_bytes()).hexdigest(),
        "states_sha256": digest(list(states.values())), "direct_results_sha256": digest(read(prepared / "direct_results.json")),
        "model_identities": models, "files": files,
        "checks": ["All DONE markers and required files verified before opening any outcome",
                   "Exact case-key coverage and 64 users per condition",
                   "Original and reused prompt equality before method remapping",
                   "Actual tokenizer input, actual generated token IDs, unique-ranking grammar",
                   "Recomputed ranking metrics and alias-to-item mapping",
                   "Same BF16 model identity per reader, including model commit and decoding",
                   "Deduplicated new physical call ledger, historical calls excluded",
                   "Historical writer build/update costs verified from call cache",
                   "Chronological state cutoff, fixed candidates, exact metadata transformations"],
        "statistics": {"bootstrap_replicates": args.bootstrap_replicates, "signflip_replicates": 20000,
                       "primary_local_families": "D1 reader/metric/cohort:10; D2 reader/metric:11",
                       "primary_global_families": {"D1":80, "D2":44, "all_primary":124},
                       "status":"exploratory; no equivalence or independent confirmation"}
    }
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "summary.json", summary)
    csvwrite(out / "summary.csv", summary)
    dump(out / "contrasts.json", contrasts)
    export_keys = ["reader", "method", "experiment", "request_id", "user_id", "target_id", "target_domain",
                   "target_history_length", "group", "lag_changed", "reused_baseline", "source_method",
                   "result_source", "call_id", "ranking", *METRICS, *COST_FIELDS]
    dump(out / "logical_results.json", [{k:r.get(k,0) for k in export_keys} for r in rows + direct])
    dump(out / "costs.json", costs)
    dump(out / "audit.json", audit)
    dump(out / "behavior.json", behavior)
    csvwrite(out / "behavior_conditions.csv", behavior["condition_summary"])
    csvwrite(out / "behavior_pairs.csv", behavior["pair_summary"])
    plot_results(summary, contrasts, out)
    render_report(summary, contrasts, costs, audit, behavior, out, args)
    print(json.dumps({"complete": True, "logical_rows":len(rows),
                      "physical_new_reader_calls": costs["totals"]["new_reader_calls"],
                      "primary_contrasts":sum(c["family_kind"]=="primary" for c in contrasts),
                      "output":str(out)}, indent=2))

if __name__ == "__main__":
    main()

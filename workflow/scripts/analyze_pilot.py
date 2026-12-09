#!/usr/bin/env python3
"""Read-only diagnostics of actual pilot calls; counterfactual prompts count tokens only.

No model generation, fitting, selection, or changes to original run artifacts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from transformers import AutoTokenizer
from personal_rec.cf import RankingTool
from personal_rec.run import item_text


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, fields):
    def fmt(value):
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines += ["| " + " | ".join(fmt(row.get(key, "")) for key in fields) + " |" for row in rows]
    return "\n".join(lines)


def mean(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return float(np.mean(values)) if values else None


def aggregate(rows, group_fields, value_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in group_fields)].append(row)
    return [dict(zip(group_fields, keys), n=len(values), **{f: mean(values, f) for f in value_fields})
            for keys, values in sorted(groups.items())]


def clustered_delta(rows, qmap, method_a, method_b, setting, field, replicates=10000):
    selected = {(r["request_id"], r["method"]): r for r in rows if r["setting"] == setting}
    clusters = defaultdict(list)
    for request in qmap.values():
        if request["setting"] != setting:
            continue
        a, b = selected[(request["id"], method_a)], selected[(request["id"], method_b)]
        clusters[request["user_id"]].append(a[field] - b[field])
    groups = list(clusters.values())
    rng = np.random.default_rng(2026)
    samples = [np.mean([value for index in rng.integers(0, len(groups), len(groups)) for value in groups[index]])
               for _ in range(replicates)]
    return dict(setting=setting, comparison=f"{method_a} minus {method_b}", metric=field,
                delta=float(np.mean([v for g in groups for v in g])),
                ci_low=float(np.quantile(samples, .025)), ci_high=float(np.quantile(samples, .975)),
                users=len(groups))


def monotone_fraction(positions):
    pairs = [(a, b) for i, a in enumerate(positions) for b in positions[i + 1:]]
    return sum(a < b for a, b in pairs) / len(pairs) if pairs else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="runs/pilot_3b")
    parser.add_argument("--prepared", default="runs/prepared")
    parser.add_argument("--model-path", default="data/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", default="reports/pilot_mechanisms")
    args = parser.parse_args()
    run, prepared, out = map(Path, (args.run, args.prepared, args.output))
    out.mkdir(parents=True, exist_ok=True)
    all_rows = json.loads((run / "results.json").read_text())
    rows = [r for r in all_rows if r["budget"] in (0, 2400)]
    requests = json.loads((prepared / "requests.json").read_text())
    qmap = {q["id"]: q for q in requests}
    items = json.loads((prepared / "items.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    tools = {"cf": RankingTool.load(prepared / "cf.npz"), "content": RankingTool.load(prepared / "content.npz")}
    memories = {q["id"]: json.loads((run / f'memory_{q["id"].replace(":", "_")}.json').read_text())["summary"] for q in requests}
    tool_rankings = {(q["id"], kind): tool.rank_candidates(q["history"], q["candidates"], None)
                     for q in requests for kind, tool in tools.items()}
    rowmap = {(r["request_id"], r["method"]): r for r in rows}

    # Recover exact prompt text from stored calls and verify every counted input.
    decompositions, prompt_counterfactuals, position_rows, retention = [], [], [], []
    calls_checked = 0
    for row in rows:
        q = qmap[row["request_id"]]
        method, summary = row["method"], memories[q["id"]]
        aliases = {item: f"C{i + 1:02d}" for i, item in enumerate(q["candidates"])}
        calls = [json.loads((run / "call_cache" / f"{call_id}.json").read_text()) for call_id in row["query_calls"]]
        for call in calls:
            assert count(call["prompt"]) == call["input_tokens"]
            calls_checked += 1
        if method == "llm_summary":
            prompt = calls[0]["prompt"]
            catalog = "\n".join(f"{alias} | {item_text(items[item])}" for item, alias in aliases.items())
            assert catalog in prompt and summary in prompt
            empty_catalog = prompt.replace(catalog, "", 1)
            empty_both = empty_catalog.replace(summary, "", 1)
            decompositions.append(dict(request_id=q["id"], setting=q["setting"], method=method,
                scaffold=count(empty_both), memory=count(empty_catalog) - count(empty_both),
                candidate_payload=count(prompt) - count(empty_catalog), output=row["output_tokens"],
                total=row["total_query_tokens"]))
            shortlist = tool_rankings[(q["id"], "cf")][:20]
            catalog20 = "\n".join(f"{aliases[r['item_id']]} | {item_text(items[r['item_id']])}" for r in shortlist)
            prompt20 = prompt.replace(catalog, catalog20, 1)
            agent = rowmap[(q["id"], "agent_summary_cf")]
            prompt_counterfactuals.append(dict(request_id=q["id"], setting=q["setting"],
                original50_input=count(prompt), counterfactual20_input=count(prompt20),
                catalog50_to_20_saving=count(prompt) - count(prompt20),
                observed_agent_input=agent["input_tokens"],
                observed_total_query_saving=row["total_query_tokens"] - agent["total_query_tokens"],
                agent_input_extra_over_same20=agent["input_tokens"] - count(prompt20)))
        elif method.startswith("agent_"):
            kind = "content" if method.endswith("content") else "cf"
            ranked = tool_rankings[(q["id"], kind)]
            payload = "\n".join(f"{aliases[r['item_id']]} | score={r['score']:.6f} | {item_text(items[r['item_id']])}" for r in ranked[:20])
            prompts = [call["prompt"] for call in calls]
            assert payload in prompts[-1]
            without_payload = [p.replace(payload, "", 1) for p in prompts]
            without_both = [p.replace(summary, "", 1) if "summary" in method else p for p in without_payload]
            decompositions.append(dict(request_id=q["id"], setting=q["setting"], method=method,
                scaffold=sum(map(count, without_both)),
                memory=sum(map(count, without_payload)) - sum(map(count, without_both)),
                candidate_payload=sum(map(count, prompts)) - sum(map(count, without_payload)),
                output=row["output_tokens"], total=row["total_query_tokens"]))
            ids = [r["item_id"] for r in ranked]
            target_rank = ids.index(q["target_id"]) + 1
            direct = rowmap[(q["id"], f"{kind}_direct")]
            assert direct["ranking"] == ids[:10]
            retention.append(dict(request_id=q["id"], setting=q["setting"], method=method,
                tool_target_rank=target_rank, shortlist_hit=int(target_rank <= 20),
                direct_hit=direct["recall_at_10"], agent_hit=row["recall_at_10"],
                lost_hit=int(direct["recall_at_10"] and not row["recall_at_10"]),
                gained_hit=int(not direct["recall_at_10"] and row["recall_at_10"]),
                top10_overlap=len(set(ids[:10]) & set(row["ranking"])) / 10,
                exact_top10=int(ids[:10] == row["ranking"]),
                direct_ndcg=direct["ndcg_at_10"], agent_ndcg=row["ndcg_at_10"]))
        if calls:
            positions = [q["candidates"].index(item) + 1 for item in row["ranking"]]
            toolpos = None
            if method.startswith("agent_"):
                ids = [r["item_id"] for r in tool_rankings[(q["id"], "content" if method.endswith("content") else "cf")]]
                toolpos = [ids.index(item) + 1 for item in row["ranking"]]
            position_rows.append(dict(request_id=q["id"], setting=q["setting"], method=method,
                selected_alias_mean=float(np.mean(positions)) if positions else None,
                alias_order_monotonic=monotone_fraction(positions),
                tool_order_monotonic=monotone_fraction(toolpos) if toolpos else None,
                alias_sorted=int(positions == sorted(positions)),
                first_alias=positions[0] if positions else None))

    for row in decompositions:
        assert row["scaffold"] + row["memory"] + row["candidate_payload"] + row["output"] == row["total"]
    token_summary = aggregate(decompositions, ["setting", "method"], ["scaffold", "memory", "candidate_payload", "output", "total"])
    counter_summary = aggregate(prompt_counterfactuals, ["setting"], ["original50_input", "counterfactual20_input", "catalog50_to_20_saving", "observed_agent_input", "observed_total_query_saving", "agent_input_extra_over_same20"])
    retention_summary = aggregate(retention, ["setting", "method"], ["shortlist_hit", "direct_hit", "agent_hit", "lost_hit", "gained_hit", "top10_overlap", "exact_top10", "direct_ndcg", "agent_ndcg"])
    discount_sum = sum(1 / np.log2(rank + 1) for rank in range(1, 11))
    for r in retention_summary:
        # Exact expectation over a uniform random permutation of the actual
        # shortlist; this is an analytic reference, not a generated prediction.
        r["random_shortlist_expected_recall"] = r["shortlist_hit"] * 10 / 20
        r["random_shortlist_expected_ndcg"] = r["shortlist_hit"] * discount_sum / 20
    position_summary = aggregate(position_rows, ["setting", "method"], ["selected_alias_mean", "alias_order_monotonic", "tool_order_monotonic", "alias_sorted", "first_alias"])
    intervals = []
    for setting in ("target_only", "cross_domain"):
        for method_a, method_b in (("agent_summary_cf", "llm_summary"), ("agent_summary_cf", "cf_direct"),
                                   ("agent_summary_cf", "agent_cf"), ("cf_direct", "content_direct")):
            for field in ("ndcg_at_10", "recall_at_10", "total_query_tokens"):
                intervals.append(clustered_delta(rows, qmap, method_a, method_b, setting, field))

    source_rows = []
    vocab = {"Beauty": {"beauty", "hair", "skin", "makeup", "cream", "shampoo", "nail", "fragrance", "cosmetic", "lotion", "cleanser", "moisturizer"},
             "Toys_and_Games": {"toy", "game", "play", "puzzle", "doll", "lego", "building", "board", "car", "train", "robot", "vehicle"}}
    for q in requests:
        if q["setting"] != "cross_domain":
            continue
        target_id = q["id"].replace("cross_domain", "target_only")
        target_q = qmap[target_id]
        source_domain = next(k for k in vocab if k != q["target_domain"])
        norm = lambda s: [w[:-1] if w.endswith("s") else w for w in re.findall(r"[a-z]+", s.lower())]
        summary = memories[q["id"]]
        tokens = norm(summary)
        cf_target = [r["item_id"] for r in tool_rankings[(target_id, "cf")]]
        cf_cross = [r["item_id"] for r in tool_rankings[(q["id"], "cf")]]
        latest_domain = max(q["history"], key=lambda e: e["timestamp"])["domain"]
        source_rows.append(dict(pair_id=q["pair_id"], target_domain=q["target_domain"],
            target_history=len(target_q["history"]), source_history=len(q["history"]) - len(target_q["history"]),
            latest_domain=latest_domain, cf_top20_overlap=len(set(cf_target[:20]) & set(cf_cross[:20])) / 20,
            cf_top10_overlap=len(set(cf_target[:10]) & set(cf_cross[:10])) / 10,
            cf_same_top10=int(cf_target[:10] == cf_cross[:10]),
            target_summary_tokens=count(memories[target_id]), cross_summary_tokens=count(summary),
            target_vocab_hits=sum(t in vocab[q["target_domain"]] for t in tokens),
            source_vocab_hits=sum(t in vocab[source_domain] for t in tokens),
            target_summary=memories[target_id], cross_summary=summary,
            llm_summary_delta=rowmap[(q["id"], "llm_summary")]["ndcg_at_10"] - rowmap[(target_id, "llm_summary")]["ndcg_at_10"],
            agent_summary_cf_delta=rowmap[(q["id"], "agent_summary_cf")]["ndcg_at_10"] - rowmap[(target_id, "agent_summary_cf")]["ndcg_at_10"]))

    target_positions = [q["candidates"].index(q["target_id"]) + 1 for q in requests if q["setting"] == "target_only"]
    summary = dict(calls_checked=calls_checked, n_targets=len(requests) // 2, n_users=len({q["user_id"] for q in requests}),
        target_candidate_positions=target_positions, target_candidate_position_mean=float(np.mean(target_positions)),
        token_decomposition=token_summary, token_only_counterfactual=counter_summary,
        rerank_retention=retention_summary, ordering=position_summary, paired_intervals=intervals,
        source_history=dict(top20_overlap=mean(source_rows, "cf_top20_overlap"), top10_overlap=mean(source_rows, "cf_top10_overlap"),
            same_top10=mean(source_rows, "cf_same_top10"), summaries_source_vocab_exceeds_target=sum(r["source_vocab_hits"] > r["target_vocab_hits"] for r in source_rows),
            latest_source_domain=sum(r["latest_domain"] != r["target_domain"] for r in source_rows)))
    for name, data in (("token_decomposition", decompositions), ("token_counterfactual", prompt_counterfactuals),
                       ("rank_retention", retention), ("ordering", position_rows), ("source_history", source_rows),
                       ("paired_intervals", intervals)):
        write_json(out / f"{name}.json", data)
        write_csv(out / f"{name}.csv", data)
    write_json(out / "summary.json", summary)
    write_json(out / "provenance.json", dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        results_sha256=hashlib.sha256((run / "results.json").read_bytes()).hexdigest(),
        requests_sha256=hashlib.sha256((prepared / "requests.json").read_bytes()).hexdigest(),
        tokenizer=args.model_path, calls_checked=calls_checked, generated_calls=0, bootstrap_replicates=10000, seed=2026))
    report = "# Existing pilot mechanism audit\n\n"
    report += f"Observed 3B pilot only: {len(requests)//2} targets from {summary['n_users']} independent users, paired history settings, 50 candidates, 2400 query-token cap. Verified {calls_checked} actual call input-token counts against the local tokenizer. No LLM generations were performed.\n\n"
    report += "## Exact token decomposition\n\nComponents sum exactly to each observed query total. Candidate payload includes IDs and, for tools, scores. Scaffold includes chat framing and repeated protocol instructions. The attribution order is scaffold, memory, then candidate payload; boundary tokenization is included in each marginal contribution.\n\n"
    report += table(token_summary, ["setting", "method", "scaffold", "memory", "candidate_payload", "output", "total"]) + "\n\n"
    report += "## Candidate-count confound\n\nToken-only counterfactual: replace the 50-candidate catalog in the original one-call summary prompt with the CF top20 catalog, retaining summary, template, IDs, and metadata. These are exact token counts of reconstructed prompts, not new model predictions. No quality value is imputed.\n\n"
    report += table(counter_summary, ["setting", "original50_input", "counterfactual20_input", "catalog50_to_20_saving", "observed_total_query_saving", "agent_input_extra_over_same20"]) + "\n\n"
    report += "The observed query saving cannot be attributed to replacing text memory with behavior memory: both compared methods use the same summary, while tool methods repeat it. Candidate reduction saves more input tokens than the net saving; tool orchestration and scores consume some of that saving. A matched-shortlist actual LLM experiment is needed before a memory-efficiency claim.\n\n"
    report += "## Does reranking add value?\n\nLost and gained hits are rates over all requests, so multiplying by n recovers counts. Shortlist hit is the maximum achievable Recall@10 if a reranker could perfectly identify a target present in top20.\n\n"
    report += table(retention_summary, ["setting", "method", "n", "shortlist_hit", "direct_hit", "agent_hit", "lost_hit", "gained_hit", "top10_overlap", "exact_top10"]) + "\n\n"
    report += f"Analytic random-ranking references (not LLM runs): uniform ranking of all 50 candidates has expected Recall@10=0.2 and NDCG@10={discount_sum / 50:.4f}. Uniform ranking of each actual top20 shortlist has the following expectation, averaged over whether the target was retrieved. This reference isolates the advantage supplied by retrieval alone.\n\n"
    report += table(retention_summary, ["setting", "method", "random_shortlist_expected_recall", "random_shortlist_expected_ndcg", "agent_hit", "agent_ndcg"]) + "\n\n"
    report += "## Output-order diagnostics\n\nOrder-monotonic is the fraction of output-item pairs agreeing with ascending candidate alias / descending tool score. It measures observed order preservation, not causal position bias; establish causality with a randomized presentation-order experiment. Uniform random selection of 10 among 50 has expected mean selected position 25.5.\n\n"
    report += table(position_summary, ["setting", "method", "selected_alias_mean", "alias_order_monotonic", "tool_order_monotonic", "alias_sorted"]) + "\n\n"
    report += "## Paired uncertainty\n\n95% percentile bootstrap intervals (10,000 replicates, user clusters), without multiplicity adjustment. Small-sample exploratory diagnostics, not equivalence tests.\n\n"
    report += table([r for r in intervals if r["metric"] == "ndcg_at_10"], ["setting", "comparison", "delta", "ci_low", "ci_high"]) + "\n\n"
    report += "## Cross-domain summary diagnostics\n\n" + json.dumps(summary["source_history"], indent=2) + "\n\n"
    report += "Source/target keyword counts in source_history.csv use a fixed transparent domain dictionary and are descriptive proxies; they do not prove semantic dilution. Complete actual summaries are retained for manual inspection. Cross-history outcomes cannot isolate summaries because tool states also change.\n\n"
    report += "## Recommended scope and decisive followup\n\nFrame the paper as a controlled study of where recommendation computation should occur under a language-context budget: history summarization, candidate retrieval, and optional language reranking. Avoid claiming autonomous-agent, cross-domain-transfer, cold-start, or collaborative-specific superiority. Report negative reranking results and query/build/update amortization honestly.\n\n"
    report += "Run the same fixed CF top20 candidates through a one-call summary reranker, compare with the current two-call agent, and repeat with the same shortlist in a deterministic shuffled order. Keep original IDs, summaries, scores availability, model, and target fixed; shuffle alone must not alter tool direct predictions. This separates extra orchestration cost and order preservation from retrieval quality. A later same-interface content-retrieval control tests collaborative priors.\n"
    (out / "REPORT.md").write_text(report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

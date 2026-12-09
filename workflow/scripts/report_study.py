#!/usr/bin/env python3
"""Report fixed real-data follow-up; paired inference, direct baselines, static figures.

This script performs no model fitting, LLM generation, or hyperparameter selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".vendor"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
from personal_rec.cf import RankingTool
from personal_rec.metrics import history_bin, ranking_metrics


LABELS = {
    "summary_full50": "Summary / all 50",
    "summary_cf20_plain": "Summary / CF 20",
    "summary_random20_plain": "Summary / random 20",
    "summary_cf20_scored": "Summary / scored CF 20",
    "none_cf20_scored": "No summary / scored CF 20",
    "summary_cf20_shuffled": "Summary / shuffled CF 20",
    "agent_summary_cf20": "Two-call agent / CF 20",
    "target_summary_cf20_scored": "Target summary / CF 20",
    "none_content20_scored": "No summary / content 20",
    "cf_direct": "CF direct",
    "content_direct": "Content direct",
}
CONTRASTS = [
    ("Candidate reduction + CF selection", "summary_cf20_plain", "summary_full50"),
    ("CF versus random shortlist", "summary_cf20_plain", "summary_random20_plain"),
    ("Expose CF scores", "summary_cf20_scored", "summary_cf20_plain"),
    ("Add summary", "summary_cf20_scored", "none_cf20_scored"),
    ("Shuffle presentation", "summary_cf20_shuffled", "summary_cf20_scored"),
    ("Two-call protocol", "agent_summary_cf20", "summary_cf20_scored"),
    ("Use target-only summary", "target_summary_cf20_scored", "summary_cf20_scored"),
    ("Rerank versus direct CF", "summary_cf20_scored", "cf_direct"),
    ("CF versus content direct", "cf_direct", "content_direct"),
]
METRICS = ["ndcg_at_10", "recall_at_10", "input_tokens", "output_tokens", "total_tokens",
           "memory_build_input", "memory_build_output", "memory_update_input", "memory_update_output",
           "memory_total_tokens", "amortized_1", "amortized_10", "amortized_100", "valid_ranking",
           "visible_count", "visible_target", "order_preservation", "parsed_ndcg_at_10", "parsed_recall_at_10"]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(rows, fields):
    def fmt(value):
        if value is None:
            return "—"
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    lines += ["| " + " | ".join(fmt(row.get(key, "")) for key in fields) + " |" for row in rows]
    return "\n".join(lines)


def aggregate(rows, groups, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in groups)].append(row)
    output = []
    for key, values in sorted(grouped.items()):
        row = dict(zip(groups, key), n=len(values), users=len({r["user_id"] for r in values}))
        for metric in metrics:
            x = [r[metric] for r in values if r.get(metric) is not None]
            row[metric] = float(np.mean(x)) if x else None
        output.append(row)
    return output


def bootstrap(pairs, replicates):
    """pairs = (user, delta); estimate request-weighted mean, resample users."""
    clusters = defaultdict(list)
    for user, delta in pairs:
        clusters[user].append(delta)
    values = list(clusters.values())
    if not values:
        return dict(delta=None, ci_low=None, ci_high=None, n=0, users=0)
    sums = np.array([sum(v) for v in values])
    counts = np.array([len(v) for v in values])
    rng = np.random.default_rng(2026)
    selected = rng.integers(0, len(values), size=(replicates, len(values)))
    samples = sums[selected].sum(axis=1) / counts[selected].sum(axis=1)
    return dict(delta=float(sums.sum() / counts.sum()), ci_low=float(np.quantile(samples, .025)),
                ci_high=float(np.quantile(samples, .975)), n=int(counts.sum()), users=len(values))


def paired(rows, a, b, metric, setting, replicates, stratum="all"):
    chosen = [r for r in rows if r["setting"] == setting and (stratum == "all" or r["history_stratum"] == stratum)]
    amap = {r["pair_id"]: r for r in chosen if r["method"] == a}
    bmap = {r["pair_id"]: r for r in chosen if r["method"] == b}
    pairs = [(amap[key]["user_id"], amap[key][metric] - bmap[key][metric]) for key in sorted(amap.keys() & bmap.keys())]
    return bootstrap(pairs, replicates)


def plot(summary, effects, path, complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    path.mkdir(parents=True, exist_ok=True)
    names = [name for name in LABELS if any(r["method"] == name for r in summary)]
    cmap = plt.get_cmap("tab20")
    colors = {name: cmap(i) for i, name in enumerate(names)}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True)
    for axis, setting in zip(axes, ("target_only", "cross_domain")):
        for row in summary:
            if row["setting"] != setting:
                continue
            method = row["method"]
            axis.scatter(row["total_tokens"], row["ndcg_at_10"], color=colors[method],
                         marker="D" if method.endswith("direct") else "o", s=55,
                         edgecolors="black", linewidths=.35, label=LABELS.get(method, method))
        axis.set(xlabel="Measured query input + output tokens", ylabel="Sampled NDCG@10",
                 title=setting.replace("_", " "))
        axis.grid(alpha=.2)
        axis.set_xlim(left=-70)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.01), ncol=3, fontsize=8)
    fig.suptitle("Quality and measured query cost" + (" (partial run)" if not complete else ""))
    fig.tight_layout(rect=(0, .20, 1, .95))
    for ext in ("png", "pdf"):
        fig.savefig(path / f"quality_tokens.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    plotted = CONTRASTS[:8]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.1), sharey=True)
    for axis, setting in zip(axes, ("target_only", "cross_domain")):
        for index, (label, a, b) in enumerate(plotted):
            selected = [r for r in effects if r["setting"] == setting and r["method_a"] == a and r["method_b"] == b
                        and r["metric"] == "ndcg_at_10" and r["history_stratum"] == "all"]
            if not selected or selected[0]["delta"] is None:
                continue
            row = selected[0]
            axis.errorbar(row["delta"], index, xerr=[[max(0, row["delta"] - row["ci_low"])],
                                                   [max(0, row["ci_high"] - row["delta"])]],
                          fmt="o", capsize=3, color="#276FBF")
        axis.axvline(0, color="black", linewidth=.8, linestyle="--")
        axis.set(xlabel="Paired difference in NDCG@10 (95% CI)", title=setting.replace("_", " "))
        axis.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(plotted)), [r[0] for r in plotted])
    axes[0].invert_yaxis()
    fig.suptitle("Controlled contrasts; user-clustered bootstrap" + (" (partial run)" if not complete else ""))
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(path / f"paired_deltas.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="runs/study")
    parser.add_argument("--output", default="reports/study")
    parser.add_argument("--plan", default="reports/study/experiment_plan.json")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()
    study, out = Path(args.study), Path(args.output)
    prepared = study / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(args.plan).read_text())
    qlist = json.loads((prepared / "requests_llm.json").read_text())
    qmap = {q["id"]: q for q in qlist}
    offline = json.loads((prepared / "offline_results.json").read_text())
    selected_weights = json.loads((prepared / "validation_selected_weights.json").read_text())
    expected = {(q["id"], method) for q in qlist for method in plan["methods"]}
    rows, read_paths = [], []
    if not args.offline_only:
        for path in sorted(study.glob("shard_*/results.json")):
            read_paths.append(path)
            rows += json.loads(path.read_text())
    observed = [(r.get("request_id", f"{r['pair_id']}:{r['setting']}"), r["method"]) for r in rows]
    duplicates = [key for key, number in Counter(observed).items() if number > 1]
    missing, unexpected = expected - set(observed), set(observed) - expected
    if duplicates or unexpected:
        raise ValueError({"duplicate_rows": duplicates[:4], "unexpected_rows": list(unexpected)[:4]})
    complete = not missing
    if missing and not (args.allow_partial or args.offline_only):
        raise ValueError(f"Only {len(observed)}/{len(expected)} LLM rows available; rerun after completion or pass --allow-partial explicitly")

    for row in rows:
        row["request_id"] = row.get("request_id", f"{row['pair_id']}:{row['setting']}")
        q = qmap[row["request_id"]]
        row["user_id"] = q["user_id"]
        row["history_length"] = q["target_history_length"]
        row["history_bin"] = history_bin(q["target_history_length"])
        row["history_stratum"] = "short_1_4" if q["target_history_length"] <= 4 else "long_5_plus"
        row["total_tokens"] = row.get("total_tokens", row["input_tokens"] + row["output_tokens"])
        assert row["total_tokens"] == row["input_tokens"] + row["output_tokens"]
        assert row["total_tokens"] <= plan["budget"]
        for stem in ("build", "update"):
            for direction in ("input", "output"):
                key = f"memory_{stem}_{direction}"
                row[key] = row.get(key, row.get(f"{stem}_{direction}_tokens", 0))
        row["memory_total_tokens"] = sum(row[f"memory_{stem}_{direction}"] for stem in ("build", "update") for direction in ("input", "output"))
        for queries in (1, 10, 100):
            row[f"amortized_{queries}"] = row["total_tokens"] + row["memory_total_tokens"] / queries
        aliases = {f"C{i + 1:02d}": item for i, item in enumerate(q["candidates"])}
        visible = [aliases.get(i, i) for i in row.get("visible_ids", q["candidates"])]
        ranking = [aliases.get(i, i) for i in row["ranking"]]
        assert len(ranking) == len(set(ranking)) and set(ranking) <= set(visible)
        assert set(visible) <= set(q["candidates"])
        actual_metrics = ranking_metrics(ranking, q["target_id"])
        for metric in ("ndcg_at_10", "recall_at_10"):
            assert abs(actual_metrics[metric] - row[metric]) < 1e-9
            row[f"parsed_{metric}"] = row[metric]
            if row["status"] != "ok":
                row[metric] = 0.
        row["visible_count"] = len(visible)
        row["visible_target"] = int(q["target_id"] in visible)
        row["valid_ranking"] = int(len(ranking) == 10)
        positions = [visible.index(i) for i in ranking]
        pairs = [(a, b) for i, a in enumerate(positions) for b in positions[i + 1:]]
        row["order_preservation"] = sum(a < b for a, b in pairs) / len(pairs) if pairs else None

    llm_rows = list(rows)
    # Direct rankings use exactly the new trained models and each paired history.
    # Normalize by history length as in the tool; scaling does not affect ranks.
    for kind in ("cf", "content"):
        tool = RankingTool.load(prepared / f"{kind}.npz")
        for q in qlist:
            ranking = [r["item_id"] for r in tool.rank_candidates(q["history"], q["candidates"], 10)]
            row = dict(request_id=q["id"], pair_id=q["pair_id"], user_id=q["user_id"],
                target_domain=q["target_domain"], setting=q["setting"], method=f"{kind}_direct",
                history_length=q["target_history_length"], history_bin=history_bin(q["target_history_length"]),
                history_stratum="short_1_4" if q["target_history_length"] <= 4 else "long_5_plus",
                ranking=ranking, visible_ids=q["candidates"], status="ok", call_ids=[],
                **{key: 0 for key in METRICS})
            row.update(ranking_metrics(ranking, q["target_id"]))
            row["parsed_ndcg_at_10"] = row["ndcg_at_10"]
            row["parsed_recall_at_10"] = row["recall_at_10"]
            row.update(valid_ranking=1, visible_count=len(q["candidates"]), visible_target=1, order_preservation=None)
            rows.append(row)

    summaries = {}
    for name, groups in (("summary", ["setting", "method"]), ("by_history", ["setting", "method", "history_stratum"]),
                         ("by_domain", ["setting", "method", "target_domain"])):
        summaries[name] = aggregate(rows, groups, METRICS)
        dump(out / f"{name}.json", summaries[name])
        write_csv(out / f"{name}.csv", summaries[name])

    effects = []
    available = {r["method"] for r in rows}
    for setting in ("target_only", "cross_domain"):
        for label, a, b in CONTRASTS:
            if {a, b} - available:
                continue
            for stratum in ("all", "short_1_4", "long_5_plus"):
                for metric in ("ndcg_at_10", "recall_at_10", "total_tokens"):
                    effects.append(dict(contrast=label, method_a=a, method_b=b, setting=setting, metric=metric,
                        history_stratum=stratum, **paired(rows, a, b, metric, setting, args.replicates, stratum)))
    cross_effects = []
    for method in sorted(available):
        for stratum in ("all", "short_1_4", "long_5_plus"):
            chosen = [r for r in rows if r["method"] == method and (stratum == "all" or r["history_stratum"] == stratum)]
            target = {r["pair_id"]: r for r in chosen if r["setting"] == "target_only"}
            cross = {r["pair_id"]: r for r in chosen if r["setting"] == "cross_domain"}
            for metric in ("ndcg_at_10", "recall_at_10", "total_tokens"):
                pairs = [(target[key]["user_id"], cross[key][metric] - target[key][metric]) for key in sorted(target.keys() & cross.keys())]
                cross_effects.append(dict(method=method, history_stratum=stratum, metric=metric,
                                         **bootstrap(pairs, args.replicates)))

    # Broad test population is reported separately from the 64-user balanced LLM subset.
    test = [r for r in offline if r["split"] == "test"]
    off_metrics = ["ndcg_at_10", "recall_at_10", "full_ndcg_at_10", "full_recall_at_10"]
    offline_summary = aggregate(test, ["method", "source_weight"], off_metrics)
    off_index = {(r["pair_id"], r["method"], r["source_weight"]): r for r in test}
    offline_effects = []
    offline_contrasts = [(f"{kind}: source weight 1 minus target only", kind, 1, kind, 0) for kind in ("cf", "content")]
    offline_contrasts += [(f"{kind}: validation-selected weight minus target only", kind, selected_weights[kind]["weight"], kind, 0) for kind in ("cf", "content")]
    offline_contrasts += [("CF minus content, target only", "cf", 0, "content", 0),
                          ("CF minus popularity, target only", "cf", 0, "popularity", 0)]
    for label, a, wa, b, wb in offline_contrasts:
        for metric in off_metrics:
            for stratum in ("all", "short_1_4", "long_5_plus"):
                pairs = []
                for r in test:
                    if r["method"] != a or r["source_weight"] != wa:
                        continue
                    if stratum == "short_1_4" and r["history_length"] > 4:
                        continue
                    if stratum == "long_5_plus" and r["history_length"] <= 4:
                        continue
                    other = off_index[(r["pair_id"], b, wb)]
                    pairs.append((r["user_id"], r[metric] - other[metric]))
                offline_effects.append(dict(contrast=label, metric=metric, history_stratum=stratum,
                                           **bootstrap(pairs, args.replicates)))
    for name, value in (("paired_effects", effects), ("cross_history_effects", cross_effects),
                        ("offline_test_summary", offline_summary), ("offline_test_effects", offline_effects)):
        dump(out / f"{name}.json", value)
        write_csv(out / f"{name}.csv", value)
    dump(out / "results_with_direct.json", rows)
    write_csv(out / "results_with_direct.csv", rows)
    audit = dict(complete=complete, expected_llm_rows=len(expected), observed_llm_rows=len(llm_rows),
                 missing_rows=len(missing), llm_targets=len(qlist) // 2, llm_users=len({q["user_id"] for q in qlist}),
                 offline_test_targets=len({r["pair_id"] for r in test}), offline_test_users=len({r["user_id"] for r in test}),
                 bootstrap_replicates=args.replicates, bootstrap_seed=2026,
                 source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in read_paths + [prepared / "offline_results.json", prepared / "requests_llm.json", Path(__file__)]})
    dump(out / "report_audit.json", audit)
    plot(summaries["summary"], effects, out / "figures", complete)

    text = "# Controlled follow-up study\n\n"
    text += ("**Complete real-data run.** " if complete else "**Partial or offline-only report; no missing LLM result is imputed.** ")
    text += f"Observed {len(llm_rows)}/{len(expected)} planned LLM rows. The LLM cohort contains {audit['llm_users']} user-disjoint targets, balanced over two domains and short (1–4) versus longer (5+) target-domain histories. The broader held-out offline cohort contains {audit['offline_test_targets']} targets from {audit['offline_test_users']} users; these populations are kept separate.\n\n"
    text += "Each target has the same 50-item sampled candidate pool and held-out next review in both history settings. All LLM methods use one fixed Qwen2.5-3B-Instruct model and a 2400-token query cap; construction and one update are reported separately. There are no synthetic recommendation outcomes. The study plan was fixed before follow-up generation but is exploratory, not preregistered.\n\n"
    text += "All failed requests (status other than ok) remain in the main denominator with zero NDCG and Recall. This policy was fixed before follow-up LLM outputs. Parsed-prefix metrics are retained only as sensitivity columns; original raw shard files are unchanged.\n\n"
    text += "## Measured quality and query costs\n\n" + table(summaries["summary"], ["setting", "method", "n", "ndcg_at_10", "recall_at_10", "input_tokens", "output_tokens", "total_tokens", "valid_ranking"]) + "\n\n"
    text += "Parsed-prefix sensitivity:\n\n" + table(summaries["summary"], ["setting", "method", "parsed_ndcg_at_10", "parsed_recall_at_10"]) + "\n\n"
    text += "Successful two-call tool invocation uses a byte-identical final ranking prompt and deterministic cached generation to the one-call scored-summary condition. Equal successful rankings are guaranteed by design. This contrast measures invocation cost and failure, not a quality discovery.\n\n"
    text += "## Controlled contrasts\n\nDifferences are method A minus B; positive NDCG means A improves quality, while negative token differences mean A saves tokens. CIs are percentile user-clustered bootstraps (2,000 resamples), without multiplicity adjustment. These estimates do not establish equivalence. Candidate reduction plus CF selection changes both shortlist size and which items are included; the random20 contrast helps separate selection from size.\n\n"
    text += table([r for r in effects if r["history_stratum"] == "all" and r["metric"] in ("ndcg_at_10", "total_tokens")], ["setting", "contrast", "metric", "delta", "ci_low", "ci_high", "n"]) + "\n\n"
    text += "## Short observed histories\n\n" + table([r for r in summaries["by_history"] if r["history_stratum"] == "short_1_4"], ["setting", "method", "n", "ndcg_at_10", "recall_at_10", "total_tokens"]) + "\n\n"
    text += "This is a natural sparse-prefix stratum within users selected by whole-period 5-core preprocessing, not an unbiased new-user cold-start population. Detailed paired stratum intervals are in paired_effects.csv.\n\n"
    text += "## Source-history effects\n\nCross-domain minus target-only, paired on the same target and candidates.\n\n" + table([r for r in cross_effects if r["history_stratum"] == "all" and r["metric"] == "ndcg_at_10"], ["method", "delta", "ci_low", "ci_high", "n"]) + "\n\n"
    text += "## Memory costs and amortization\n\nThe same memory is reused between compatible methods. Per-method costs below describe logical deployment costs; summing them across methods would double-count cached/shared memory construction. Amortization assumes Q future queries reuse the same built-and-once-updated memory, so cost/query = query + (build + update)/Q. It is a cost scenario, not a longitudinal replay.\n\n"
    text += table(summaries["summary"], ["setting", "method", "memory_build_input", "memory_build_output", "memory_update_input", "memory_update_output", "amortized_1", "amortized_10", "amortized_100"]) + "\n\n"
    text += "## Shortlist ceilings and presentation order\n\nVisible-target frequency is the maximum possible Recall@10 if the LLM could always recognize a retrieved target. Order preservation is the fraction of returned item pairs matching their presentation order. It is descriptive; the shuffled-versus-sorted intervention provides the controlled contrast.\n\n"
    text += table(summaries["summary"], ["setting", "method", "visible_count", "visible_target", "order_preservation", "parsed_ndcg_at_10", "parsed_recall_at_10"]) + "\n\n"
    text += "## Broader offline test cohort\n\nOnly validation requests selected the source weight; all reported test requests were held out from that selection, and evaluation users were excluded from collaborative training. We report both sampled50 and full target-domain catalog metrics. No LLM was evaluated over the full catalog.\n\n"
    retained = [r for r in offline_summary if r["source_weight"] in (0, 1) or r["source_weight"] == selected_weights.get(r["method"], {}).get("weight")]
    text += table(retained, ["method", "source_weight", "n", "users", "ndcg_at_10", "recall_at_10", "full_ndcg_at_10", "full_recall_at_10"]) + "\n\n"
    text += "Validation-selected weights: " + ", ".join(f"{method}={values['weight']}" for method, values in selected_weights.items()) + ".\n\n"
    text += "The paper's authoritative offline paired intervals and independent score verification are in [OFFLINE_FINDINGS.md](OFFLINE_FINDINGS.md) and offline_analysis.json, generated by scripts/analyze_offline.py with bootstrap seed 1105 and 2,000 draws. The auxiliary offline_test_effects.csv produced here uses seed 2026; minor endpoint differences are Monte Carlo variation. Use the authoritative offline analysis when quoting paper intervals.\n\n"
    text += "## Interpretation limits\n\nThis study evaluates static evidence access and controlled ranking, not autonomous planning. Tool scores use offline collaborative priors; content-LSA controls are weaker than modern large semantic encoders. Same-platform cross-domain histories do not establish cross-platform generalization. The target is the next observed review and may have a low rating. Untimed metadata and whole-period 5-core filtering remain dataset limitations. A single 3B model and a stratified 64-user subset constrain generalization. One query cap with differing realized consumption is not a full budget sweep; quality-versus-token figures show measured operating points.\n"
    (out / "REPORT.md").write_text(text)
    print(json.dumps(audit, indent=2))
    print(table(summaries["summary"], ["setting", "method", "n", "ndcg_at_10", "recall_at_10", "total_tokens"]))


if __name__ == "__main__":
    main()

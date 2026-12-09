#!/usr/bin/env python3
"""Audit cached v6 per-user rank transitions without model or API execution.

All comparisons are descriptive, post-hoc analyses of the already-used v6
cohort. They are not new v7 confirmation results. Only the Python standard
library is required. Original result files are read and never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import shlex
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("cf_none", "cf_retrieved128", "cf_compressed128", "cf_summary128")
COMPARISONS = (
    ("facts_vs_none", "cf_retrieved128", "cf_none"),
    ("facts_vs_same_evidence_summary", "cf_retrieved128", "cf_compressed128"),
    ("reader_none_vs_direct_cf", "cf_none", "direct_cf20"),
    ("reader_facts_vs_direct_cf", "cf_retrieved128", "direct_cf20"),
    ("reader_same_evidence_summary_vs_direct_cf", "cf_compressed128", "direct_cf20"),
    ("reader_persistent_summary_vs_direct_cf", "cf_summary128", "direct_cf20"),
)
METRICS = ("ndcg_at_10", "recall_at_10")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(ranking, target):
    try:
        rank = ranking[:10].index(target) + 1
    except ValueError:
        return {"ndcg_at_10": 0.0, "recall_at_10": 0.0}
    return {"ndcg_at_10": 1.0 / math.log2(rank + 1), "recall_at_10": 1.0}


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def transition(treatment, baseline):
    if baseline and treatment:
        return "joint_hit"
    if treatment:
        return "rescue"
    if baseline:
        return "harm"
    return "joint_miss"


def summarize_pairs(pairs, denominator):
    """Return within-subset averages and contributions to the full denominator."""
    count = len(pairs)
    transitions = Counter(row["recall_transition"] for row in pairs)
    positive = [row["ndcg_delta"] for row in pairs if row["ndcg_delta"] > 0]
    negative = [row["ndcg_delta"] for row in pairs if row["ndcg_delta"] < 0]
    ndcg_sum = math.fsum(row["ndcg_delta"] for row in pairs)
    recall_sum = math.fsum(row["recall_delta"] for row in pairs)
    ensure(sum(transitions.values()) == count, "Transition partition lost rows")
    ensure(abs(recall_sum - transitions["rescue"] + transitions["harm"]) < 1e-12,
           "Recall rescue-minus-harm identity failed")
    ensure(abs(ndcg_sum - math.fsum(positive) - math.fsum(negative)) < 1e-12,
           "NDCG positive/negative accounting identity failed")
    result = {
        "subset_users": count,
        "full_denominator_users": denominator,
        **{key: transitions[key] for key in ("joint_hit", "rescue", "harm", "joint_miss")},
        "ndcg_positive_users": len(positive),
        "ndcg_negative_users": len(negative),
        "ndcg_zero_users": count - len(positive) - len(negative),
        "ndcg_positive_sum": math.fsum(positive),
        "ndcg_negative_sum": math.fsum(negative),
        "ndcg_positive_contribution_full_denominator": math.fsum(positive) / denominator,
        "ndcg_negative_contribution_full_denominator": math.fsum(negative) / denominator,
        "ndcg_net_contribution_full_denominator": ndcg_sum / denominator,
        "recall_net_contribution_full_denominator": recall_sum / denominator,
        "ndcg_mean_delta_within_subset": ndcg_sum / count if count else None,
        "recall_mean_delta_within_subset": recall_sum / count if count else None,
    }
    if pairs and all("ranking_identical" in row for row in pairs):
        result["identical_top10_ranking_users"] = sum(row["ranking_identical"] for row in pairs)
        result["identical_top10_set_users"] = sum(row["top10_set_identical"] for row in pairs)
    for side in ("treatment", "baseline"):
        for metric in METRICS:
            result[f"{side}_{metric}_within_subset"] = (
                math.fsum(row[f"{side}_{metric}"] for row in pairs) / count if count else None
            )
    return result


def self_test():
    pairs = []
    # One case in each Recall cell, including a rank-only change inside joint hit.
    for treatment, baseline in ((1.0, 0.5), (0.5, 0.0), (0.0, 1.0), (0.0, 0.0)):
        thit, bhit = float(treatment > 0), float(baseline > 0)
        pairs.append(dict(
            ndcg_delta=treatment - baseline, recall_delta=thit - bhit,
            recall_transition=transition(thit, bhit),
            treatment_ndcg_at_10=treatment, baseline_ndcg_at_10=baseline,
            treatment_recall_at_10=thit, baseline_recall_at_10=bhit,
        ))
    result = summarize_pairs(pairs, 4)
    ensure(all(result[key] == 1 for key in ("joint_hit", "rescue", "harm", "joint_miss")), "Self-test four cells")
    ensure(result["ndcg_positive_users"] == 2 and result["ndcg_negative_users"] == 1, "Self-test signed effects")
    ensure(result["ndcg_net_contribution_full_denominator"] == 0, "Self-test NDCG net")
    ensure(result["recall_net_contribution_full_denominator"] == 0, "Self-test Recall net")
    ensure(metrics(["x", "target"], "target")["ndcg_at_10"] == 1 / math.log2(3), "Self-test rank metric")
    ensure(metrics(["x"], "target")["recall_at_10"] == 0, "Self-test absent target")
    return "passed; four-case arithmetic check only, not experimental data"


def csvwrite(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def table(rows, columns):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return "—" if value is None else html.escape(str(value))
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in columns) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{cell(row.get(c))}</td>" for c in columns) + "</tr>" for row in rows
    ) + "</tbody></table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "reports/memory_boundary_v6/primary_results/logical_results.json")
    parser.add_argument("--summary", type=Path, default=ROOT / "reports/memory_boundary_v6/primary_results/summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evidence_coverage_v7/cached_v6_attribution")
    parser.add_argument("--reader", default="glm53")
    parser.add_argument("--expected-users", type=int, default=800)
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    test_status = self_test()
    if args.self_test_only:
        print(test_status)
        return
    source = args.source.resolve()
    output = args.output.resolve()
    ensure(output != source.parent and source.parent not in output.parents,
           "Output must be outside the original v6 result directory")
    rows = json.loads(source.read_text())
    ensure(isinstance(rows, list), "Expected logical_results.json to contain a list")
    selected = [row for row in rows if (row.get("reader") == args.reader and row.get("method") in METHODS)
                or (row.get("reader") == "direct" and row.get("method") in ("direct_cf20", "direct_cf50"))]
    index = {}
    for row in selected:
        key = row["method"], row["request_id"]
        ensure(key not in index, f"Duplicate result key: {key}")
        index[key] = row
        ensure(isinstance(row.get("valid_output"), bool) and isinstance(row.get("fallback_used"), bool),
               f"Cannot infer missing reader validity/fallback fields: {key}")
        ensure(row["fallback_used"] == (not row["valid_output"]), f"Validity and fallback disagree: {key}")
        ensure(len(row["ranking"]) == 10, f"Expected exactly ten ranked items: {key}")
        ensure(len(set(row["ranking"])) == len(row["ranking"]), f"Duplicate ranking item: {key}")
        ensure(set(row["ranking"]) <= set(row["visible_ids"]), f"Ranking leaves visible pool: {key}")
        ensure(row["target_visible"] == (row["target_id"] in row["visible_ids"]), f"Visibility mismatch: {key}")
        for metric, value in metrics(row["ranking"], row["target_id"]).items():
            ensure(abs(value - row[metric]) < 1e-12, f"Cached metric mismatch: {key}, {metric}")
        if row["fallback_used"]:
            ensure(row["ranking"] == row["visible_ids"][:10], f"Unexpected fallback order: {key}")
    ids = sorted(rid for method, rid in index if method == "cf_none")
    n = len(ids)
    ensure(n == args.expected_users, f"Expected {args.expected_users} users, found {n}")
    ensure(len({index["cf_none", rid]["user_id"] for rid in ids}) == n, "More than one request per user")
    for method in (*METHODS, "direct_cf20", "direct_cf50"):
        ensure({rid for m, rid in index if m == method} == set(ids), f"Incomplete cohort for {method}")
    for rid in ids:
        reference = index["cf_none", rid]
        for method in (*METHODS, "direct_cf20", "direct_cf50"):
            row = index[method, rid]
            for field in ("user_id", "target_id", "target_domain", "history_sha256", "candidates_sha256"):
                ensure(row[field] == reference[field], f"Pairing mismatch: {rid}, {method}, {field}")
            if method != "direct_cf50":
                ensure(row["visible_ids"] == reference["visible_ids"], f"CF20 pool/order differs: {rid}, {method}")
                ensure(len(row["visible_ids"]) == 20, f"Unexpected CF20 size: {rid}")
        ensure(len(index["direct_cf50", rid]["visible_ids"]) == 50, "Expected fixed sampled50 source pool")
        ensure(index["direct_cf50", rid]["target_visible"], "Target must exist in original injected pool")
        ensure(index["direct_cf20", rid]["ranking"] == index["direct_cf50", rid]["ranking"], "CF20 filtering changed direct top10")

    metric_rows = []
    for method in (*METHODS, "direct_cf20", "direct_cf50"):
        group = [index[method, rid] for rid in ids]
        visible = [row for row in group if row["target_visible"]]
        metric_rows.append(dict(
            method=method, users=n, target_survives=len(visible), target_removed=n - len(visible),
            target_survival_rate=len(visible) / n,
            ideal_ndcg_at_10_ceiling=len(visible) / n, ideal_recall_at_10_ceiling=len(visible) / n,
            valid_outputs=sum(row["valid_output"] for row in group),
            reader_fallbacks=sum(row["fallback_used"] for row in group),
            **{metric: math.fsum(row[metric] for row in group) / n for metric in METRICS},
            **{f"{metric}_conditional_on_survival_diagnostic_only": math.fsum(row[metric] for row in visible) / len(visible) if visible else None for metric in METRICS},
        ))
    published = list(csv.DictReader(args.summary.open(encoding="utf-8", newline="")))
    for item in metric_rows:
        matches = [row for row in published if row["method"] == item["method"] and row["cohort"] == "all"
                   and row["reader"] == ("direct" if item["method"].startswith("direct_") else args.reader)]
        ensure(len(matches) == 1, f"Published aggregate not unique: {item['method']}")
        ensure(int(matches[0]["users"]) == n, "Published denominator differs")
        for metric in METRICS:
            ensure(abs(float(matches[0][metric]) - item[metric]) < 1e-12, "Published aggregate metric differs")

    comparisons, partitions, per_user, common_valid = [], [], [], []
    for name, treatment, baseline in COMPARISONS:
        paired = []
        for rid in ids:
            left, right = index[treatment, rid], index[baseline, rid]
            item = dict(
                contrast=name, treatment=treatment, baseline=baseline, request_id=rid,
                target_domain=left["target_domain"], history_bin=left["history_bin"],
                target_visible=left["target_visible"],
                treatment_valid=left["valid_output"], baseline_valid=right["valid_output"],
                treatment_fallback=left["fallback_used"], baseline_fallback=right["fallback_used"],
                ranking_identical=left["ranking"] == right["ranking"],
                top10_set_identical=set(left["ranking"]) == set(right["ranking"]),
                fallback_partition=("treatment_fallback" if left["fallback_used"] else "treatment_valid")
                                   + "/" + ("baseline_fallback" if right["fallback_used"] else "baseline_valid"),
                ndcg_delta=left["ndcg_at_10"] - right["ndcg_at_10"],
                recall_delta=left["recall_at_10"] - right["recall_at_10"],
                recall_transition=transition(left["recall_at_10"], right["recall_at_10"]),
                **{f"treatment_{metric}": left[metric] for metric in METRICS},
                **{f"baseline_{metric}": right[metric] for metric in METRICS},
            )
            paired.append(item)
        label = dict(contrast=name, treatment=treatment, baseline=baseline)
        comparisons.append(dict(**label, **summarize_pairs(paired, n)))
        valid = [row for row in paired if row["treatment_valid"] and row["baseline_valid"]]
        common_valid.append(dict(**label, interpretation="selected common-valid diagnostic, not a causal failure adjustment",
                                 **summarize_pairs(valid, n)))
        for left_status in ("treatment_valid", "treatment_fallback"):
            for right_status in ("baseline_valid", "baseline_fallback"):
                category = left_status + "/" + right_status
                subset = [row for row in paired if row["fallback_partition"] == category]
                partitions.append(dict(**label, fallback_partition=category, **summarize_pairs(subset, n)))
        latest_parts = partitions[-4:]
        for metric in ("ndcg", "recall"):
            key = metric + "_net_contribution_full_denominator"
            ensure(abs(math.fsum(row[key] for row in latest_parts) - comparisons[-1][key]) < 1e-12,
                   "Fallback contributions do not sum to total")
        per_user.extend(paired)

    source_files = [source, args.summary.resolve(), ROOT / "scripts/report_memory_boundary.py", Path(__file__).resolve()]
    payload = dict(
        title="Cached v6 attribution diagnostics",
        study_status="post_hoc_existing_v6_cache; not v7 confirmatory evidence",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        execution_command=shlex.join(["python", str(Path(__file__).resolve()), *sys.argv[1:]]),
        source_files=[dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path)) for path in source_files],
        reader=args.reader, users=n, new_api_calls=0, new_training_runs=0,
        validations=dict(self_test=test_status, one_request_per_user=True, all_method_cohorts_equal=True,
                         all_cf20_pools_and_orders_identical=True, scores_recomputed_from_rankings=True,
                         published_aggregate_metrics_match=True, fallback_ranking_verified=True,
                         transition_and_signed_contribution_identities=True),
        method_metrics=metric_rows, comparisons=comparisons, fallback_partitions=partitions,
        common_valid_sensitivity=common_valid,
        limitations=[
            "Existing v6 users and outputs were already analyzed; these are descriptive post-hoc diagnostics, not fresh v7 tests.",
            "All-user comparisons retain all 800 requests, including target-pruned and reader-fallback cases.",
            "The original 50-candidate pool injects the held-out target; candidate survival is not full-catalog retrieval recall.",
            "With one relevant item, an ideal reranker could put every surviving target at rank 1; both ideal ceilings equal target survival.",
            "Conditioning on target survival or common valid output is a selected diagnostic subset; it cannot replace all-user metrics.",
            "Fallback partitions allocate observed net differences; they do not identify counterfactual valid-output performance or causal failure effects.",
            "Fallback fields refer to reader output validity. Writer-failure effects cannot be recovered from this logical cache alone and are not inferred.",
            "cf_compressed128 summarizes the same retrieved evidence; cf_summary128 is the separate persistent-history summary condition.",
            "No new significance tests or claim selection were performed from these decompositions.",
        ],
    )
    by_contrast = {row["contrast"]: row for row in comparisons}
    facts_none = by_contrast["facts_vs_none"]
    facts_summary = by_contrast["facts_vs_same_evidence_summary"]
    reader_none = by_contrast["reader_none_vs_direct_cf"]
    payload["descriptive_observations_zh"] = [
        f"CF20 中目标只在 {metric_rows[0]['target_survives']}/{n} 人的候选中存活，{metric_rows[0]['target_removed']} 人已无法被该候选内重排救回；这属于候选阶段的限制。",
        f"事实相对无文字救回 {facts_none['rescue']} 人、破坏 {facts_none['harm']} 人：收益与伤害同时存在，净 Recall 变化只有 {facts_none['recall_net_contribution_full_denominator']:.5f}。",
        f"事实相对同证据摘要救回 {facts_summary['rescue']} 人、破坏 {facts_summary['harm']} 人；NDCG 改善 {facts_summary['ndcg_positive_users']} 人、退化 {facts_summary['ndcg_negative_users']} 人。平均优势不能解释为多数用户都变好。",
        f"无文字 reader 相对直接 CF 有 {reader_none['ndcg_zero_users']}/{n} 人的目标 NDCG 不变；这只描述目标指标，完整 top10 是否相同另列报告。",
        "共同有效输出子集保留了事实相对无文字、事实相对同证据摘要的 NDCG 差值方向；这项选择性诊断不提供新的显著性证据，也不识别故障的因果效应。",
        "这些描述提示 v7 同时报告正向修复与负向扰动，并验证工具证据干预强度；它们本身没有验证 v7 的工具覆盖交互假设。",
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    for name, data in (("comparisons", comparisons), ("method_metrics", metric_rows),
                       ("fallback_partitions", partitions), ("common_valid_sensitivity", common_valid), ("per_user", per_user)):
        csvwrite(output / (name + ".csv"), data)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v6 缓存归因诊断</title>
<style>body{font:16px/1.6 system-ui;max-width:1400px;margin:40px auto;padding:0 20px;color:#203040}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow:auto}th,td{border:1px solid #ccd6df;padding:7px;text-align:right}th{background:#eaf0f5}th:first-child,td:first-child{text-align:left}code{overflow-wrap:anywhere}h1,h2{color:#153957}.note{background:#fff3dc;padding:14px}</style>
<h1>v6 缓存归因诊断</h1><p class="note">真实的既有 v6 结果重新分析，800 人全分母；不属于 v7 确认实验。本次 API 调用 0，训练 0。以下分解均为事后描述，不产生新的显著性结论。</p>
<p>比较方向统一为 treatment − baseline。facts 为 cf_retrieved128，same-evidence summary 为 cf_compressed128；cf_summary128 是另一组持久偏好摘要，不能混为同一对照。</p>
"""
    page += "<h2>直接观察</h2><ul>" + "".join("<li>" + html.escape(text) + "</li>" for text in payload["descriptive_observations_zh"]) + "</ul>"
    page += "<h2>候选存活、阶段上限与原始质量</h2><p>50 个候选人工包含留出目标；CF20 再将其压缩。单目标情况下，理想重排可以把存活的目标排第一，因此全用户 NDCG@10 与 Recall@10 的理论上限均为目标存活率。此上限不是可部署方法的结果，也不是全库检索召回率。条件存活指标仅用于诊断。</p>"
    page += table(metric_rows, ["method", "users", "target_survives", "target_removed", "target_survival_rate", "ideal_ndcg_at_10_ceiling", "ideal_recall_at_10_ceiling", "ndcg_at_10", "recall_at_10", "reader_fallbacks"])
    page += "<h2>Recall 四格：救回与破坏</h2><p>joint_hit=两组均命中；rescue=基线未命中、处理组命中；harm=基线命中、处理组未命中；joint_miss=两组均未命中。净 Recall 变化=(rescue−harm)/800。单目标 Recall 也等于 Hit Rate。</p>"
    page += table(comparisons, ["contrast", "subset_users", "joint_hit", "rescue", "harm", "joint_miss", "recall_net_contribution_full_denominator"])
    page += "<h2>NDCG 正、负、零变化</h2><p>正负贡献都是对应用户差值之和除以全部 800 人，不是仅在改善者或退化者中取平均。两者相加严格等于全用户净差；NDCG 还包含两组均命中时的名次变化。</p>"
    page += table(comparisons, ["contrast", "ndcg_positive_users", "ndcg_negative_users", "ndcg_zero_users", "ndcg_positive_contribution_full_denominator", "ndcg_negative_contribution_full_denominator", "ndcg_net_contribution_full_denominator", "identical_top10_ranking_users", "identical_top10_set_users"])
    page += "<h2>Reader fallback 的观察贡献</h2><p>以缓存中明确记录的 valid_output、fallback_used 划分，重新验证 fallback 排名确为相同 CF20 的原前 10。下面每个分层贡献仍除以 800，因此四层相加等于总体差值。它不是对没有发生的有效输出的估计，不能称为 fallback 的因果效应。本缓存没有足够字段恢复 writer 失败的独立作用。</p>"
    page += table(partitions, ["contrast", "fallback_partition", "subset_users", "rescue", "harm", "ndcg_net_contribution_full_denominator", "recall_net_contribution_full_denominator"])
    page += "<h2>共同有效输出敏感性诊断</h2><p>共同有效子集改变了用户构成，可能有选择偏差。报告其自身分母与子集均值，同时保留对完整 800 人的贡献，不能用它替换主结果。</p>"
    page += table(common_valid, ["contrast", "subset_users", "full_denominator_users", "ndcg_mean_delta_within_subset", "recall_mean_delta_within_subset", "ndcg_net_contribution_full_denominator"])
    page += "<h2>复跑与来源</h2><p>纯 Python 标准库，仅读取已存结果，不训练模型、不连接 API。</p><pre><code>" + html.escape(payload["execution_command"]) + "</code></pre>"
    page += table(payload["source_files"], ["path", "bytes", "sha256"])
    page += "<p>检查：每人一个请求、相同 800 人、相同 CF20、从排名重新计算指标、原汇总表一致、fallback 顺序、四格及正负贡献恒等式均通过。四例算术自测单独运行，不进入任何真实结果。</p>"
    page += "<p><a href='diagnostics.json'>完整 JSON</a> · <a href='comparisons.csv'>对照 CSV</a> · <a href='method_metrics.csv'>候选与质量 CSV</a> · <a href='fallback_partitions.csv'>fallback CSV</a> · <a href='common_valid_sensitivity.csv'>共同有效 CSV</a> · <a href='per_user.csv'>逐请求 CSV</a></p></html>"
    (output / "results.html").write_text(page)
    print(json.dumps(dict(output=str(output), users=n, new_api_calls=0, validations=payload["validations"],
                          candidate_survival=metric_rows[0]["target_survives"], comparisons=comparisons), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

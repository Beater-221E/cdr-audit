#!/usr/bin/env python3
"""Summarize the exploratory, paired 64-user attribution experiment.

No training, generation, cohort selection, or old-result rewriting occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".vendor"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
from personal_rec.metrics import ranking_metrics

READERS = ("qwen3b", "qwen7b")
FACTORIAL = [(o, s, m) for o in ("cf", "random")
             for s in ("none", "minmax") for m in ("none", "correct")]
METHODS = ["_".join(c) for c in FACTORIAL] + ["cf_minmax_wrong", "cf_minmax_generic"]
METRICS = ("ndcg_at_10", "recall_at_10", "input_tokens", "output_tokens", "total_tokens",
           "elapsed_seconds", "memory_payload_tokens", "candidate_payload_tokens",
           "memory_build_input", "memory_build_output", "memory_update_input", "memory_update_output",
           "valid_ranking", "target_visible", "gain_vs_cf", "regret_vs_cf", "changed_ranking")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def seed(label):
    return int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)


def boot(values, reps, label, sign_flip=False):
    """One delta per user: bootstrap users, not conditions or generations."""
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"mean": None, "ci_low": None, "ci_high": None, "users": 0}
    rng = np.random.default_rng(seed(label))
    draws = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1)
    out = dict(mean=float(x.mean()), ci_low=float(np.quantile(draws, .025)),
               ci_high=float(np.quantile(draws, .975)), users=len(x))
    if sign_flip:
        count = 20000
        simulated = (rng.choice((-1., 1.), size=(count, len(x))) * x).mean(axis=1)
        out["p_signflip_two_sided"] = float((1 + np.sum(np.abs(simulated) >= abs(x.mean()) - 1e-15)) / (count + 1))
        out["signflip_replicates"] = count
    return out


def holm(rows, field="p_signflip_two_sided"):
    chosen = sorted((r for r in rows if field in r), key=lambda r: r[field])
    previous = 0.
    for i, row in enumerate(chosen):
        previous = max(previous, min(1., row[field] * (len(chosen) - i)))
        row["p_holm"] = previous


def stratum(row):
    length = row.get("target_history_length", row.get("history_length"))
    if length is not None:
        return "1-4" if length < 5 else "5+"
    return "1-4" if row.get("history_bin") in ("0-4", "1-4") else "5+"


def load_data(base, allow_incomplete):
    prepared = base / "prepared"
    cases = json.loads((prepared / "cases.json").read_text())
    controls = json.loads((prepared / "controls.json").read_text())
    direct = json.loads((prepared / "direct_results.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    index = {(r["request_id"], r["method"]): r for r in cases}
    assert len(index) == len(cases) == 640, "Expected 64 users x 10 prepared conditions"
    expected = set(index)
    users = {r["user_id"] for r in cases}
    assert len(users) == 64
    direct_index = {r["request_id"]: r for r in direct}
    assert len(direct_index) == 64
    rows, files, seen = [], [], set()
    for reader in READERS:
        # Explicit shard paths exclude benchmark/ even when it also has results.
        for path in sorted((base / reader).glob("shard_*/results.json")):
            data = json.loads(path.read_text())
            data = data["results"] if isinstance(data, dict) else data
            config_path = path.parent / "config.json"
            config = json.loads(config_path.read_text())
            assert config["model"]["dtype"] == "torch.bfloat16", "Main report must use uniformly BF16 readers"
            files.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(data),
                              model_identity=config["model"], config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest()))
            for result in data:
                key = (result["request_id"], result["method"])
                unique = (reader, *key)
                assert key in index, (path, "Unknown case", key)
                assert unique not in seen, (path, "Duplicate case", unique)
                assert result.get("reader", reader) == reader
                seen.add(unique)
                row = dict(index[key]); row.update(result); row["reader"] = reader
                row["history_stratum"] = stratum(row)
                assert row["user_id"] == index[key]["user_id"]
                assert len(row["ranking"]) == 10 and len(set(row["ranking"])) == 10
                assert set(row["ranking"]) <= set(index[key]["visible_ids"])
                for metric, actual in ranking_metrics(row["ranking"], row["target_id"], 10).items():
                    assert abs(actual - row[metric]) < 1e-10, (unique, metric)
                assert row["input_tokens"] + row["output_tokens"] == row["total_tokens"]
                assert row["input_tokens"] >= 0 and row["output_tokens"] > 0
                row["valid_ranking"] = 1.
                row["target_visible"] = float(row["target_visible"])
                cf = direct_index[row["request_id"]]
                delta = row["ndcg_at_10"] - cf["ndcg_at_10"]
                row["gain_vs_cf"] = max(delta, 0.)
                row["regret_vs_cf"] = max(-delta, 0.)
                row["changed_ranking"] = float(row["ranking"] != cf["ranking"])
                rows.append(row)
    counts = Counter(r["reader"] for r in rows)
    complete = len(rows) == 1280 and all(counts[r] == 640 for r in READERS)
    if not allow_incomplete:
        assert complete, f"Incomplete results: {dict(counts)}; expected 640 per reader"
    for reader in READERS:
        assert {(r["request_id"], r["method"]) for r in rows if r["reader"] == reader} <= expected
    for row in direct:
        row.update(reader="backend", history_stratum=stratum(row), valid_ranking=1.,
                   target_visible=float(next(c for c in cases if c["request_id"] == row["request_id"])["target_visible"]))
        assert row["input_tokens"] == row["output_tokens"] == row["total_tokens"] == 0
    return rows, direct, cases, controls, manifest, files, complete


def summarize(rows, direct, reps):
    output = []
    for reader in (*READERS, "backend"):
        pool = rows if reader != "backend" else direct
        methods = METHODS if reader != "backend" else ["cf_direct"]
        for group in ("all", "1-4", "5+"):
            for method in methods:
                selected = [r for r in pool if r["reader"] == reader and r["method"] == method
                            and (group == "all" or r["history_stratum"] == group)]
                if not selected:
                    continue
                assert len({r["user_id"] for r in selected}) == len(selected)
                out = dict(reader=reader, method=method, history_stratum=group, users=len(selected))
                for metric in METRICS:
                    x = [float(r[metric]) for r in selected if r.get(metric) is not None]
                    out[metric] = float(np.mean(x)) if x else None
                    if metric in ("ndcg_at_10", "recall_at_10"):
                        estimate = boot(x, reps, f"mean/{reader}/{group}/{method}/{metric}")
                        out[metric + "_ci_low"] = estimate["ci_low"]
                        out[metric + "_ci_high"] = estimate["ci_high"]
                out["memory_build_tokens"] = sum(out.get(f"memory_build_{d}") or 0 for d in ("input", "output"))
                out["memory_update_tokens"] = sum(out.get(f"memory_update_{d}") or 0 for d in ("input", "output"))
                for q in (1, 10, 100):
                    out[f"amortized_tokens_one_build_one_update_{q}_queries"] = out["total_tokens"] + (out["memory_build_tokens"] + out["memory_update_tokens"]) / q
                output.append(out)
    return output


def contrasts(rows, direct, reps):
    paired, factorial = [], []
    direct_index = {r["request_id"]: r for r in direct}
    definitions = [("E2", "cf_minmax_correct", "cf_minmax_" + m) for m in ("none", "wrong", "generic")]
    definitions += [("rerank_vs_backend", "cf_minmax_" + m, "cf_direct") for m in ("none", "correct")]
    for reader in READERS:
        for group in ("all", "1-4", "5+"):
            selected = [r for r in rows if r["reader"] == reader and (group == "all" or r["history_stratum"] == group)]
            index = {(r["request_id"], r["method"]): r for r in selected}
            request_ids = sorted({r["request_id"] for r in selected})
            for family, a, b in definitions:
                for metric in ("ndcg_at_10", "recall_at_10"):
                    differences = []
                    for rid in request_ids:
                        left = index.get((rid, a)); right = direct_index[rid] if b == "cf_direct" else index.get((rid, b))
                        if left is not None and right is not None:
                            differences.append(left[metric] - right[metric])
                    out = dict(reader=reader, history_stratum=group, family=family, method_a=a, method_b=b, metric=metric)
                    out.update(boot(differences, reps, json.dumps(out, sort_keys=True), sign_flip=True))
                    out["interpretation"] = "exploratory paired comparison; previously inspected development users"
                    paired.append(out)
            complete_ids = [rid for rid in request_ids if all((rid, "_".join(c)) in index for c in FACTORIAL)]
            for effect in (("order",), ("scores",), ("memory",), ("order", "scores"), ("order", "memory"), ("scores", "memory")):
                for metric in ("ndcg_at_10", "recall_at_10"):
                    values = []
                    for rid in complete_ids:
                        total = 0.
                        for cell in FACTORIAL:
                            coding = dict(zip(("order", "scores", "memory"), (1 if cell[0] == "cf" else -1, 1 if cell[1] == "minmax" else -1, 1 if cell[2] == "correct" else -1)))
                            weight = np.prod([coding[f] for f in effect]) / (2 ** (3 - len(effect)))
                            total += weight * index[rid, "_".join(cell)][metric]
                        values.append(total)
                    out = dict(reader=reader, history_stratum=group, effect=" x ".join(effect), metric=metric,
                               coding="order: CF minus random; scores: minmax minus none; memory: correct minus none",
                               estimand="main effect averaged over other factors" if len(effect) == 1 else "difference in differences averaged over third factor")
                    out.update(boot(values, reps, json.dumps(out, sort_keys=True)))
                    factorial.append(out)
    # Separate exploratory Holm families for each reader, metric and stratum.
    # No claim of a single confirmatory family or budget-matched primary endpoint.
    for reader in READERS:
        for group in ("all", "1-4", "5+"):
            for metric in ("ndcg_at_10", "recall_at_10"):
                family = [r for r in paired if r["reader"] == reader and r["history_stratum"] == group
                          and r["metric"] == metric and r["family"] == "E2"]
                holm(family)
    return {"bootstrap_replicates": reps, "confidence_intervals": "user-paired percentile bootstrap; 95%; one request per user",
            "p_value_scope": "exploratory two-sided sign-flip; Holm across the three E2 comparisons separately per reader/metric/stratum; not globally multiplicity-controlled",
            "paired": paired, "factorial": factorial}


def cost_report(rows, cases, controls, summary, source_files):
    matching = {"users": len(controls), "same_history_bin_matches": sum(c["same_history_bin"] for c in controls),
                "unique_donors": len({c["donor_request_id"] for c in controls}),
                "donor_reuse_counts": dict(Counter(c["donor_request_id"] for c in controls))}
    matching["max_donor_reuse"] = max(matching["donor_reuse_counts"].values())
    for name in ("correct", "wrong", "generic"):
        x = np.asarray([c["memory_tokens"][name] for c in controls], float)
        delta = x - np.asarray([c["memory_tokens"]["correct"] for c in controls], float)
        matching[name] = dict(mean_tokens=float(x.mean()), min_tokens=float(x.min()), max_tokens=float(x.max()),
                              mean_difference_from_correct=float(delta.mean()), mean_absolute_difference_from_correct=float(np.abs(delta).mean()),
                              max_absolute_difference_from_correct=float(np.abs(delta).max()))
    physical = {reader: {"completed_result_rows": sum(r["reader"] == reader for r in rows),
                         "logical_query_tokens": sum(r["total_tokens"] for r in rows if r["reader"] == reader),
                         "recorded_generation_seconds_sum": sum(r.get("elapsed_seconds", 0) for r in rows if r["reader"] == reader)} for reader in READERS}
    for reader in READERS:
        calls = {}
        for source in source_files:
            result_path = Path(source["path"])
            if result_path.parent.parent.name != reader:
                continue
            log = result_path.parent / "calls.jsonl"
            if log.exists():
                for line in log.read_text().splitlines():
                    if not line.strip():
                        continue
                    call = json.loads(line)
                    if call["call_id"] in calls:
                        previous = calls[call["call_id"]]
                        assert all(previous[k] == call[k] for k in ("input_tokens", "output_tokens", "text"))
                    calls[call["call_id"]] = call
        physical[reader].update(
            unique_persisted_generation_calls=len(calls),
            persisted_generation_input_tokens=sum(c["input_tokens"] for c in calls.values()),
            persisted_generation_output_tokens=sum(c["output_tokens"] for c in calls.values()),
            persisted_generation_seconds_sum=sum(c["elapsed_seconds"] for c in calls.values()),
            latest_result_rows_served_from_cache=sum(bool(r.get("cache_hit")) for r in rows if r["reader"] == reader),
            accounting_scope="Unique call IDs in shard calls.jsonl; benchmarks excluded; resumed cache hits not counted as new generation.")
    unique_memory = {c["memory_origin_request_id"]: c for c in cases if c["memory"] == "correct"}
    writer = {f"memory_{stage}_{direction}": sum(c.get(f"memory_{stage}_{direction}", 0) for c in unique_memory.values())
              for stage in ("build", "update") for direction in ("input", "output")}
    return {"physical_writer_calls_this_experiment": 0, "physical_writer_tokens_this_experiment": 0,
            "writer_policy": "Reuse frozen 3B summaries across both readers. Historical build/update token costs retained as logical deployment costs; donor reuse is not independent writing.",
            "unique_correct_memory_historical_tokens": writer, "reader_execution": physical,
            "latency_caveat": "Recorded generation seconds exclude model load and preparation, may sum concurrent jobs, and are not wall-clock experiment duration. Cache replay must not be counted as new physical GPU generation.",
            "amortization_caveat": "One historical build plus one historical update shared across Q hypothetical queries; no measured longitudinal replay or actual update-frequency claim.",
            "generic_cost_caveat": "Generic controls are manually authored; zero LLM writing cost does not value human authoring time.",
            "memory_matching": matching,
            "by_condition": [{k: v for k, v in r.items() if k in ("reader", "method", "users", "input_tokens", "output_tokens", "total_tokens", "elapsed_seconds", "memory_build_tokens", "memory_update_tokens") or k.startswith("amortized_tokens_")}
                             for r in summary if r["history_stratum"] == "all"]}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def plots(summary, effects, out, complete):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    out.mkdir(parents=True, exist_ok=True)
    all_rows = [r for r in summary if r["history_stratum"] == "all"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
    styles = {"none": ("#5b6770", "o"), "correct": ("#087e8b", "o"), "wrong": ("#c7413d", "X"), "generic": ("#9157ad", "s")}
    for ax, reader in zip(axes, READERS):
        for row in all_rows:
            if row["reader"] not in (reader, "backend"):
                continue
            if row["method"] == "cf_direct":
                ax.scatter(0, row["ndcg_at_10"], c="black", marker="D", s=55, label="CF direct")
            else:
                memory = row["method"].split("_")[-1]; color, marker = styles[memory]
                cf_order = row["method"].startswith("cf_")
                scored = "_minmax_" in row["method"]
                ax.scatter(row["total_tokens"], row["ndcg_at_10"], color=color, marker=marker,
                           s=70 if scored else 35, facecolors=color if cf_order else "none", linewidths=1.2)
                if row["method"].startswith("cf_minmax_"):
                    ax.annotate(memory, (row["total_tokens"], row["ndcg_at_10"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(title=reader.replace("qwen", "Qwen2.5 ").upper(), xlabel="Measured query input + output tokens", ylabel="Sampled NDCG@10")
        ax.grid(alpha=.2); ax.set_xlim(-30, 1.16 * max((r["total_tokens"] for r in all_rows), default=1100))
    fig.suptitle("Exploratory quality versus query cost" + (" — INCOMPLETE" if not complete else ""))
    fig.text(.5, .01, "Filled: CF order; hollow: random order. Larger points: min–max scores shown. CF direct costs zero LLM tokens.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .95))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"quality_tokens.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), sharey=True, sharex=True)
    definitions = [("Correct − none", "cf_minmax_none"), ("Correct − wrong", "cf_minmax_wrong"), ("Correct − generic", "cf_minmax_generic")]
    for ax, reader in zip(axes, READERS):
        for i, (_, baseline) in enumerate(definitions):
            found = [r for r in effects["paired"] if r["reader"] == reader and r["history_stratum"] == "all"
                     and r["metric"] == "ndcg_at_10" and r["family"] == "E2" and r["method_b"] == baseline and r["mean"] is not None]
            if found:
                r = found[0]
                ax.errorbar(r["mean"], i, xerr=[[max(0., r["mean"] - r["ci_low"])], [max(0., r["ci_high"] - r["mean"])]], fmt="o", color="#087e8b", capsize=3)
        ax.axvline(0, color="#777777", lw=1, ls="--"); ax.set(title=reader, xlabel="Paired change in NDCG@10")
        ax.set_yticks(range(3), [d[0] for d in definitions]); ax.grid(axis="x", alpha=.2)
    fig.suptitle("Memory identity: 95% paired bootstrap intervals, development users")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"memory_identity.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def html_table(rows, columns):
    def fmt(v):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return html.escape(str(v))
    return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(label)}</th>" for _, label in columns) + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{fmt(r.get(key))}</td>" for key, _ in columns) + "</tr>" for r in rows) + "</tbody></table></div>"


def write_html(path, summary, effects, costs, audit):
    main = [r for r in summary if r["history_stratum"] == "all"]
    identity = [dict(r, interval=f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]") for r in effects["paired"]
                if r["history_stratum"] == "all" and r["metric"] == "ndcg_at_10" and r["mean"] is not None]
    factorial = [dict(r, interval=f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]") for r in effects["factorial"]
                 if r["history_stratum"] == "all" and r["metric"] == "ndcg_at_10" and r["mean"] is not None]
    short = [r for r in summary if r["history_stratum"] != "all" and r["method"] in ("cf_direct", "cf_minmax_none", "cf_minmax_correct", "cf_minmax_wrong", "cf_minmax_generic")]
    matching = costs["memory_matching"]
    memory = [dict(memory=m, **matching[m]) for m in ("correct", "wrong", "generic")]
    status = "完整：1280 条 reader 结果" if audit["complete"] else f"未完成：{audit['result_rows']} / 1280 条 reader 结果"
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Personal memory attribution: E1/E2</title>
<style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;color:#17222b}}h1,h2{{line-height:1.3}}.notice{{background:#eef5f6;padding:18px;border-left:4px solid #087e8b}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:15px 0}}th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}img{{width:100%;height:auto}}code{{font-size:13px}}a{{color:#087e8b}}@media print{{body{{margin:0;max-width:none;font-size:11px}}h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}</style>
<h1>推荐工具之后，个人记忆还增加了什么？</h1><p>E1 / E2 开发实验；{html.escape(audit['created_at_utc'])}</p>
<div class="notice"><b>{status}</b>。64 位已经用于前期分析的真实用户，每人十个条件，两个 reader。目标领域历史，固定 sampled-50 中的 CF top-20。全部结论是探索性结果；这不是新用户确认实验、同预算实验或真实全库检索结果。</div>
<h2>协议与归因边界</h2><p>E1 固定候选成员、候选别名和摘要，交叉改变展示顺序（CF / 随机）、分数（无 / shortlist min–max）、记忆（无 / 正确）。E2 在 CF 顺序和分数固定时替换错用户或通用摘要。候选别名不编码 CF 排名；错用户记忆须在接收者预测时间前可得。所有 reader 复用同一批冻结的 3B 摘要。</p>
<p>两个 reader 均使用 BF16。新实验使用十个合法且唯一 ID 的约束输出；旧 free-form 实验保持原样。两次实验同时改变了输出协议、数值精度、分数尺度和别名，不能把新旧结果差异归因于某一项修复。用户内配对 bootstrap 2000 次；E2 的 sign-flip p 值与三比较 Holm 校正仅为探索性证据。分层只有约 32 用户，不据此断言人群差异。</p>
<h2>实际质量与查询成本</h2>"""
    body += html_table(main, [("reader", "Reader"), ("method", "Condition"), ("users", "Users"), ("ndcg_at_10", "NDCG@10"), ("recall_at_10", "Recall@10"), ("input_tokens", "Input"), ("output_tokens", "Output"), ("total_tokens", "Query total"), ("target_visible", "Coverage@20"), ("valid_ranking", "Valid")])
    body += '<img src="figures/quality_tokens.png" alt="Quality versus measured query tokens"><p>CF direct 无 LLM token。图中不是固定总预算曲线，也没有计算非劣或等效；相似点估计不意味着推荐质量相同。</p><h2>记忆身份与直接后端的配对比较</h2>'
    body += html_table(identity, [("reader", "Reader"), ("family", "Family"), ("method_a", "A"), ("method_b", "B"), ("users", "Pairs"), ("mean", "Δ NDCG"), ("interval", "95% CI"), ("p_signflip_two_sided", "p"), ("p_holm", "Holm p")])
    body += '<img src="figures/memory_identity.png" alt="Paired memory identity contrasts"><p>正确摘要优于错用户摘要，只能说明交换身份改变了表现；还需要正确摘要优于无摘要和通用摘要，才能支持个人信息增量。条件的文本长度尚未完全一致，token 差异见下表。</p><h2>E1 主效应及交互</h2>'
    body += html_table(factorial, [("reader", "Reader"), ("effect", "Effect"), ("users", "Users"), ("mean", "Δ NDCG"), ("interval", "95% CI")])
    body += '<p>主效应对另外两个因素平均；二阶交互是对第三因素平均的差分之差。正方向：CF 顺序减随机顺序、有分数减无分数、正确摘要减无摘要。它们仅适用于这一个固定 shortlist 和提示协议；排序、数值和记忆的效应不必可加。</p><h2>历史长度分组</h2>'
    body += html_table(short, [("reader", "Reader"), ("history_stratum", "History"), ("method", "Condition"), ("users", "Users"), ("ndcg_at_10", "NDCG@10"), ("recall_at_10", "Recall@10"), ("total_tokens", "Query tokens")])
    body += f'<h2>记忆匹配与成本</h2><p>{matching["same_history_bin_matches"]} / {matching["users"]} 对与接收者处于同一历史长度组；使用 {matching["unique_donors"]} 位不同 donor，最多重复 {matching["max_donor_reuse"]} 次。donor 复用使该交换机制固定且相关；不能当成独立生成的其他用户样本。通用文本来自同领域三档完整自然句，按长度取最近档，无截断或填充。</p>'
    body += html_table(memory, [("memory", "Memory"), ("mean_tokens", "Mean tokens"), ("mean_difference_from_correct", "Signed Δ vs correct"), ("mean_absolute_difference_from_correct", "Mean |Δ|"), ("max_absolute_difference_from_correct", "Max |Δ|")])
    body += html_table(costs["by_condition"], [("reader", "Reader"), ("method", "Condition"), ("memory_build_tokens", "Build"), ("memory_update_tokens", "Update"), ("total_tokens", "Query"), ("amortized_tokens_one_build_one_update_1_queries", "Q=1"), ("amortized_tokens_one_build_one_update_10_queries", "Q=10"), ("amortized_tokens_one_build_one_update_100_queries", "Q=100")])
    body += '<p>本轮物理 writer 调用为零，因为复用已有摘要；表中保留历史构建和更新的逻辑部署成本。Q=1/10/100 是一次构建、一次更新摊销到 Q 次查询的情景计算，不是长期 replay 实验。通用文本的人工撰写成本不在 LLM token 中。elapsed_seconds 只表示生成用时，不包括模型加载，跨并行进程相加不等于墙钟时间。</p><h2>复跑与机器可读材料</h2><pre><code>python scripts/report_attribution.py --run-dir runs/attribution_v1 --output reports/attribution_v1</code></pre><p><a href="summary.csv">逐条件结果</a> · <a href="contrasts.json">全部配对与交互统计</a> · <a href="costs.json">成本及长度匹配</a> · <a href="report_audit.json">完整性审计</a> · <a href="figures/quality_tokens.pdf">PDF 质量成本图</a> · <a href="figures/memory_identity.pdf">PDF 记忆效应图</a> · <a href="e0/REPORT.md">E0 候选实验</a></p></html>'
    path.write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/attribution_v1"))
    parser.add_argument("--output", type=Path, default=Path("reports/attribution_v1"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    rows, direct, cases, controls, manifest, files, complete = load_data(args.run_dir, args.allow_incomplete)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, direct, args.bootstrap)
    effects = contrasts(rows, direct, args.bootstrap)
    costs = cost_report(rows, cases, controls, summary, files)
    audit = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), complete=complete, result_rows=len(rows),
                 expected_result_rows=1280, result_counts=dict(Counter(r["reader"] for r in rows)),
                 prepared_cases=len(cases), unique_users=len({c["user_id"] for c in cases}),
                 source_files=files, benchmark_excluded=True, protocol_manifest=manifest,
                 all_rankings_exactly_ten_unique_legal_ids=True, metrics_recomputed=True,
                 scope="exploratory development; no new held-out users; no matched total-budget intervention",
                 report_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_csv(args.output / "summary.csv", summary)
    dump(args.output / "contrasts.json", effects); dump(args.output / "costs.json", costs)
    dump(args.output / "report_audit.json", audit)
    plots(summary, effects, args.output / "figures", complete)
    write_html(args.output / "results.html", summary, effects, costs, audit)
    print(json.dumps({"complete": complete, "rows": len(rows), "readers": audit["result_counts"], "report": str(args.output / "results.html")}, indent=2))


if __name__ == "__main__":
    main()

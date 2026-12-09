#!/usr/bin/env python3
"""Independent analysis of the development-only v10 lexical-salience pilot.

No inference, feature selection, or model/configuration tuning occurs here.
The label-blind exposure table is persisted before isolated labels are read.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import json
import math
from pathlib import Path
import random
import shutil
import statistics


ROOT = Path(__file__).resolve().parents[1]
ARMS = [
    "native_plain", "sham", "sham_repeat", "repeat_A", "repeat_B",
    "steer_A_ln2", "steer_B_ln2", "steer_A_ln10", "steer_B_ln10",
    "steer_history_ln2",
]
WEIGHTS_RAW = [1.0 / math.log2(r + 1) for r in range(1, 11)]
# The frozen execution protocol uses raw discount, without full-list normalization.
WEIGHTS = WEIGHTS_RAW


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    for index, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Incomplete/invalid JSONL line {index} in {path}") from exc
    return rows


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def mean(values):
    return statistics.fmean(values) if values else None


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    return s[low] + (pos - low) * (s[high] - s[low])


def exposure(ranking, members):
    return sum(w for w, item in zip(WEIGHTS, ranking) if item in members)


def ranking_metrics(ranking, target):
    if target not in ranking[:10]:
        return {"ndcg_at_10": 0.0, "recall_at_10": 0.0}
    rank = ranking.index(target) + 1
    return {"ndcg_at_10": 1.0 / math.log2(rank + 1), "recall_at_10": 1.0}


def lexical_measure(ranking, a, b):
    ea, eb = exposure(ranking, a), exposure(ranking, b)
    xa, xb = a - b, b - a
    return {
        "exposure_A": ea,
        "exposure_B": eb,
        "mean_member_exposure_A": ea / len(a),
        "mean_member_exposure_B": eb / len(b),
        "feature_direction": ea / len(a) - eb / len(b),
        "unnormalized_direction": ea - eb,
        "exclusive_direction": (
            exposure(ranking, xa) / len(xa) - exposure(ranking, xb) / len(xb)
            if xa and xb else None
        ),
    }


def describe(entries, bootstrap, seed, name):
    """Entries are one value per request; cluster by user before resampling."""
    by_user = collections.defaultdict(list)
    domains = {}
    for row in entries:
        uid = row["user_id"]
        if uid in domains and domains[uid] != row["domain"]:
            raise ValueError("A user occurs in multiple domains: this pilot needs a cluster policy")
        domains[uid] = row["domain"]
        by_user[uid].append(float(row["value"]))
    user_values = {u: mean(v) for u, v in by_user.items()}
    values = list(user_values.values())
    if not values:
        return {"n_users": 0, "n_requests": 0, "mean": None, "ci95": None}
    strata = collections.defaultdict(list)
    for uid, value in user_values.items():
        strata[domains[uid]].append(value)
    rng_seed = seed + int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)
    rng = random.Random(rng_seed)
    boot = []
    for _ in range(bootstrap):
        drawn = []
        for domain in sorted(strata):
            group = strata[domain]
            drawn.extend(rng.choice(group) for _ in group)
        boot.append(mean(drawn))
    return {
        "n_users": len(values), "n_requests": len(entries),
        "mean": mean(values), "median": statistics.median(values),
        "ci95": [percentile(boot, .025), percentile(boot, .975)] if boot else None,
        "mean_absolute": mean([abs(v) for v in values]),
        "positive_fraction": mean([float(v > 1e-12) for v in values]),
        "negative_fraction": mean([float(v < -1e-12) for v in values]),
        "zero_fraction": mean([float(abs(v) <= 1e-12) for v in values]),
        "positive_n": sum(v > 1e-12 for v in values),
        "negative_n": sum(v < -1e-12 for v in values),
        "zero_n": sum(abs(v) <= 1e-12 for v in values),
        "domain_counts": {d: len(v) for d, v in sorted(strata.items())},
        "domain_means": {d: mean(v) for d, v in sorted(strata.items())},
        "bootstrap_draws": bootstrap,
        "interval_kind": "descriptive user-cluster percentile bootstrap preserving domain counts",
    }


def paired_contrast(cases, lookup, coefficients, field, args, name):
    result = {"id": name, "field": field, "coefficients": coefficients, "exploratory": True}
    for scope in ["pipeline", "common_valid"]:
        entries = []
        excluded_missing = excluded_undefined = excluded_invalid = 0
        for case in cases:
            rid = case["request_id"]
            rows = [lookup.get((rid, arm)) for arm in coefficients]
            if any(row is None for row in rows):
                excluded_missing += 1
                continue
            if any(row[field] is None for row in rows):
                excluded_undefined += 1
                continue
            if scope == "common_valid" and not all(row["valid_output"] for row in rows):
                excluded_invalid += 1
                continue
            value = sum(coef * lookup[(rid, arm)][field] for arm, coef in coefficients.items())
            entries.append({"request_id": rid, "user_id": case["user_id"],
                            "domain": case["domain"], "value": value})
        desc = describe(entries, args.bootstrap, args.seed, name + ":" + scope)
        desc.update({"excluded_missing": excluded_missing,
                     "excluded_undefined": excluded_undefined,
                     "excluded_invalid": excluded_invalid, "per_user": entries})
        result[scope] = desc
    return result


def paired_consistency(cases, lookup, arm1, arm2, args):
    result = {"arms": [arm1, arm2]}
    for scope in ["pipeline", "common_valid"]:
        rows = []
        for case in cases:
            a = lookup.get((case["request_id"], arm1))
            b = lookup.get((case["request_id"], arm2))
            if a is None or b is None or (scope == "common_valid" and not (a["valid_output"] and b["valid_output"])):
                continue
            sa, sb = set(a["ranking"]), set(b["ranking"])
            rows.append({
                "request_id": case["request_id"],
                "ordered_equal": a["ranking"] == b["ranking"],
                "set_equal": sa == sb,
                "top10_overlap_fraction": len(sa & sb) / 10,
                "jaccard": len(sa & sb) / len(sa | sb),
                "input_ids_equal": a.get("input_ids_sha256") == b.get("input_ids_sha256"),
                "prompt_equal": a.get("prompt_sha256") == b.get("prompt_sha256"),
                "direction_difference": a["feature_direction"] - b["feature_direction"],
            })
        result[scope] = {
            "n_users": len(rows),
            "ordered_equal_fraction": mean([float(r["ordered_equal"]) for r in rows]),
            "set_equal_fraction": mean([float(r["set_equal"]) for r in rows]),
            "top10_overlap_fraction": mean([r["top10_overlap_fraction"] for r in rows]),
            "jaccard": mean([r["jaccard"] for r in rows]),
            "input_ids_equal_all": all(r["input_ids_equal"] for r in rows) if rows else None,
            "prompt_equal_all": all(r["prompt_equal"] for r in rows) if rows else None,
            "per_user": rows,
        }
    return result


def token_summary(rows, key):
    known = [r[key] for r in rows if isinstance(r.get(key), (float, int)) and not isinstance(r.get(key), bool)]
    return {"known_n": len(known), "unknown_n": len(rows) - len(known),
            "mean_known": mean(known), "sum_known": sum(known)}


def artifact_hashes(directory, names):
    return {name: sha(directory / name) for name in names if (directory / name).exists()}


def preserve_scale_audit(output):
    old_path = output / "results.json"
    backup = output / "scale_audit_before_correction"
    if old_path.exists():
        old = read_json(old_path)
        if "sum of normalized" in old.get("exposure_definition", "") and not backup.exists():
            backup.mkdir()
            names = ["results.json", "per_user.csv", "label_blind_measurements.json", "index.html", "feature_direction.png", "feature_direction.pdf"]
            for name in names:
                if (output / name).exists():
                    shutil.copy2(output / name, backup / name)
            save_json(backup / "correction_record.json", {
                "reason": "Initial analyzer divided exposure by the sum of ten discount weights, whereas the frozen execution protocol specifies raw 1/log2(rank+1). This constant display-scale error is corrected without changing data, arms, labels, bootstrap draws or model calls.",
                "raw_to_old_scale_factor": sum(WEIGHTS_RAW),
                "new_model_calls": 0,
                "preserved_sha256": artifact_hashes(backup, names),
            })
    return str(backup) if backup.exists() else None


def preparation_context(prepared, cases):
    census = read_json(prepared / "census.json") if (prepared / "census.json").exists() else {}
    protocol = read_json(prepared / "protocol.json") if (prepared / "protocol.json").exists() else {}
    rows = census.get("requests", [])
    def lengths(values):
        return {"n": len(values), "mean": mean(values),
                "median": statistics.median(values) if values else None,
                "minimum": min(values) if values else None,
                "maximum": max(values) if values else None}
    return {
        "census_summary": census.get("summary"),
        "all_development_history_length": lengths([r["history_length"] for r in rows]),
        "eligible_history_length": lengths([r["history_length"] for r in rows if r["eligible_support2"]]),
        "pilot_history_length": lengths([r["history_event_count"] for r in cases]),
        "pre_inference_rendering_correction": protocol.get("pre_inference_rendering_correction"),
        "scope": "Eligibility requires repeated positive-history support and a measurable candidate match set. It preferentially retains longer histories; this pilot cannot answer the sparse-history question.",
    }


def attempts_accounting(run_dir, predictions):
    path = run_dir / "attempts.jsonl"
    attempts = read_jsonl(path)
    counts = collections.Counter()
    failures = []
    starts = completions = 0
    for row in attempts:
        state = str(row.get("event", row.get("status", row.get("state", "unknown")))).lower()
        counts[state] += 1
        if "start" in state:
            starts += 1
        if "complet" in state or state in ("done", "success", "succeeded"):
            completions += 1
        if any(term in state for term in ("fail", "error", "abort")):
            failures.append({k: row.get(k) for k in ("request_id", "method", "event", "status", "input_tokens", "output_tokens", "attempt_id") if k in row})
    unknown_failure_output = sum(not isinstance(r.get("output_tokens"), (float, int)) for r in failures)
    return {
        "attempts_present": path.exists(), "attempt_event_counts": dict(counts),
        "started_events": starts, "completed_events": completions,
        "failure_events": len(failures), "failed_events_unknown_output_tokens": unknown_failure_output,
        "failed_events": failures,
        "completed_prediction_rows": len(predictions),
        "completed_prediction_input": token_summary(predictions, "input_tokens"),
        "completed_prediction_output": token_summary(predictions, "output_tokens"),
        "possibly_unaccounted_started_attempts": max(0, starts - completions - len(failures)) if attempts else None,
        "scope": "Completed prediction usage is known usage only. Failed/uncompleted output usage is unknown, never imputed as zero. Raw attempt event counts remain available; no logical cache reuse is charged as a physical call.",
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def number(x, places=5):
    return "—" if x is None else f"{x:.{places}f}"


def html_report(path, result):
    esc = html.escape
    table = []
    for row in result["methods"]:
        table.append("<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in [
            row["method"], row["n_completed"], row["valid_n"], row["fallback_n"],
            number(row["ndcg_at_10"]), number(row["recall_at_10"]),
            number(row["input_tokens"]["mean_known"], 1), number(row["output_tokens"]["mean_known"], 1),
        ]) + "</tr>")
    contrasts = []
    for row in result["feature_contrasts"]:
        stat = row["pipeline"]
        ci = stat["ci95"]
        contrasts.append("<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in [
            row["id"], stat["n_users"], number(stat["mean"], 7),
            "—" if ci is None else f"[{ci[0]:.7f}, {ci[1]:.7f}]",
            row["common_valid"]["n_users"], number(row["common_valid"]["mean"], 7),
        ]) + "</tr>")
    features = []
    for row in result["features"]:
        features.append("<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in [
            row["request_id"], row["domain"], row["term_A"], row["term_B"],
            row["n_A"], row["n_B"], row["n_both"], row["n_only_A"], row["n_only_B"],
        ]) + "</tr>")
    status = esc(result["status"])
    prep = result["preparation_context"]
    census = prep.get("census_summary") or {}
    history = prep["eligible_history_length"]
    all_history = prep["all_development_history_length"]
    content = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>v10 lexical salience pilot</title><style>body{{font:16px/1.65 system-ui,sans-serif;max-width:1250px;margin:40px auto;padding:0 18px;color:#172a40}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:8px;border:1px solid #ccd6df;text-align:left}}.note{{background:#edf4f9;padding:16px;border-left:4px solid #326792}}code{{font-size:14px}}h1,h2{{line-height:1.3}}</style>
<h1>v10：已有词项的强化是否改变候选曝光？</h1>
<p class="note">状态：{status}。这是已使用开发集上的词项级探索性 pilot，不能称为新的确认实验，也不能单凭结果解释原始文字记忆收益。主对比预定为 ln(2)；ln(10) 不按效果挑选。区间均为描述性区间。</p>
<p>候选、完整 CF 分数和基础事实固定。真实 attention 干预与 sham 使用同一个 mask 路径；native 与 sham 的差异单列。重复文本组只添加原事实的逐字副本，新增输入 token 如实计入。</p>
<p>准备阶段共有 {census.get('total', '未知')} 个开发用户，其中 {census.get('eligible_support2', '未知')} 个满足至少两个正反馈物品支持等条件，再按固定规则取 16 个。可用用户历史长度中位数 {number(history['median'], 1)}，全开发集为 {number(all_history['median'], 1)}；本 pilot 偏向较长历史，不能支持稀疏用户结论。推理前已按通用规则排除正好紧贴标题/类别截断边界的词，避免把不完整词当特征；原准备审计被保留，没有按生成结果改词。</p>
<h2>实际质量和 token</h2><table><tr><th>方法</th><th>已完成 n</th><th>有效</th><th>回退</th><th>NDCG@10</th><th>Recall@10</th><th>输入 token/请求</th><th>输出 token/请求</th></tr>{''.join(table)}</table>
<p>无效输出使用预先固定的完整 CF 回退；不能将回退行为归因为 LLM 响应。共同有效样本敏感性在下表及 JSON 中单独报告。未知成本不补零。</p>
<h2>方向性配对结果</h2><p>曝光权重严格使用冻结协议的原始 1/log2(rank+1)，不除以全榜折扣和。F=E_A/nA−E_B/nB，主对比 D=F(强化 A)−F(强化 B)，测每个匹配候选的平均折扣曝光变化。A/B 集合大小不同时，交集不会完全抵消；exclusive 对比仅保留两边独有成员都非空的用户，排除人数明确记录。</p>
<p>独立复核发现初版分析器额外除以了固定全榜折扣和 {sum(WEIGHTS_RAW):.8f}；本报告已按冻结协议修正所有曝光和区间。旧输出保存在 <a href="scale_audit_before_correction/correction_record.json">尺度审计目录</a>。这只改变展示单位，不改变方向、样本、质量、协议或模型调用。</p>
<table><tr><th>对比</th><th>pipeline n</th><th>均值</th><th>描述性 95% CI</th><th>共同有效 n</th><th>共同有效均值</th></tr>{''.join(contrasts)}</table>
<p><img src="feature_direction.png" alt="重复文本、ln2 主干预与 ln10 探索干预的方向性均值及描述性区间" style="max-width:100%;height:auto"></p><p>图由独立脚本 <code>scripts/plot_feature_salience_v10.py</code> 生成，分析器不依赖绘图库；<a href="feature_direction.pdf">PDF 图</a>。</p>
<p>Bootstrap 以用户为单位并保持领域人数，不把 10 个候选或重复生成当成独立样本。16 个开发用户不足以支持稳定的推荐改进或特征机制外推。</p>
<h2>重复性与执行路径</h2><pre>{esc(json.dumps({k: {s: {a: b for a, b in v.items() if a != 'per_user'} for s, v in obj.items() if s != 'arms'} for k, obj in result['consistency'].items()}, ensure_ascii=False, indent=2))}</pre>
<h2>词项与候选交集</h2><table><tr><th>request</th><th>领域</th><th>A</th><th>B</th><th>nA</th><th>nB</th><th>交集</th><th>仅 A</th><th>仅 B</th></tr>{''.join(features)}</table>
<h2>解释边界</h2><ul><li>词项方向可控只说明能够诱导排序偏向；目标恰好属于该词项时变好，并不证明该词项造成真实用户选择。</li><li>固定末四层全部 query heads 不是完成了 PASTA 的任务 profiling；没有在本 pilot 上调参或挑选最优剂量。</li><li>选择词项只使用预测前正反馈历史和未标注候选；目标标签在曝光计算完成后才连接。</li><li>所有用户来自已使用的开发集。该结果不能单独解释早先 facts/summary 的收益，还需要与自然记忆的移除、恢复或选择器干预连接。</li></ul>
<p>原始分析及输入哈希：<a href="results.json">results.json</a>；<a href="per_user.csv">per_user.csv</a>；<a href="label_blind_measurements.json">标签连接前曝光表</a>。另见 <a href="../literature_scope.html">文献与创新边界</a>、<a href="../selected_features_audit.html">词项及选择人群审计</a>。复跑入口为 <code>scripts/reproduce_feature_salience_v10.sh</code>。</p></html>"""
    Path(path).write_text(content)


def analyze(args):
    prepared, run_dir, output = Path(args.prepared), Path(args.run_dir), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    scale_audit = preserve_scale_audit(output)
    cases = read_json(prepared / "requests.json")
    if not isinstance(cases, list) or not cases:
        raise ValueError("requests.json must be a nonempty list")
    case_map = {c["request_id"]: c for c in cases}
    if len(case_map) != len(cases) or len({c["user_id"] for c in cases}) != len(cases):
        raise ValueError("Pilot requires unique request IDs and one request per user")
    for case in cases:
        if set(case) & {"target", "target_id", "target_alias", "target_rating", "target_timestamp"}:
            raise ValueError("Labels must be isolated from prepared requests")
    predictions = read_jsonl(run_dir / "predictions.jsonl")
    expected = {(c["request_id"], arm) for c in cases for arm in ARMS}
    lookup = {}
    features = []
    for c in cases:
        candidates = set(c["candidates"])
        if len(candidates) != 50:
            raise ValueError("Expected 50 distinct candidates")
        a, b = (set(c["features"][key]["candidate_match_ids"]) for key in ("A", "B"))
        if not a or not b or not (a <= candidates and b <= candidates) or a == b:
            raise ValueError("Features require nonempty distinct candidate membership sets")
        features.append({"request_id": c["request_id"], "user_id": c["user_id"], "domain": c["domain"],
                         "term_A": c["features"]["A"]["term"], "term_B": c["features"]["B"]["term"],
                         "n_A": len(a), "n_B": len(b), "n_both": len(a & b),
                         "n_only_A": len(a - b), "n_only_B": len(b - a),
                         "n_neither": len(candidates - a - b),
                         "exclusive_eligible": bool(a - b) and bool(b - a)})
    for raw in predictions:
        key = (raw["request_id"], raw["method"])
        if key not in expected or key in lookup:
            raise ValueError(f"Unknown or duplicate logical prediction: {key}")
        c = case_map[key[0]]
        row = dict(raw)
        ranking = row["ranking"]
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(c["candidates"]):
            raise ValueError(f"Malformed final ranking {key}")
        valid, fallback = row["valid_output"], row["fallback_used"]
        if not isinstance(valid, bool) or not isinstance(fallback, bool) or valid == fallback:
            raise ValueError(f"Invalid validity/fallback flags {key}")
        if fallback and ranking != c["direct_ranking"][:10]:
            raise ValueError(f"Fallback differs from frozen direct full CF {key}")
        if row.get("physical_model_call") is not True:
            raise ValueError(f"Prediction is not a physical generation {key}")
        if row.get("user_id") != c["user_id"] or row.get("domain") != c["domain"]:
            raise ValueError(f"Identity/domain mismatch {key}")
        a, b = (set(c["features"][f]["candidate_match_ids"]) for f in ("A", "B"))
        row.update(lexical_measure(ranking, a, b))
        lookup[key] = row
    complete = set(lookup) == expected and (run_dir / "INFERENCE_DONE.json").exists()
    if args.require_complete and not complete:
        raise ValueError(f"Incomplete run: {len(lookup)}/{len(expected)} rows, completion marker required")
    if (run_dir / "INFERENCE_DONE.json").exists() and set(lookup) != expected:
        raise ValueError("Completion marker conflicts with missing predictions")
    same_input_arms = [a for a in ARMS if not a.startswith("repeat_")]
    invariant_failures = []
    for c in cases:
        rows = [lookup.get((c["request_id"], arm)) for arm in same_input_arms]
        rows = [r for r in rows if r is not None]
        for field in ("prompt_sha256", "input_ids_sha256", "config_sha256"):
            if any(not r.get(field) for r in rows) or len({r.get(field) for r in rows}) > 1:
                invariant_failures.append({"request_id": c["request_id"], "field": field})
    if invariant_failures:
        raise ValueError(f"Shared-input/config invariant failed: {invariant_failures}")
    exposure_rows = [{k: row.get(k) for k in (
        "request_id", "user_id", "domain", "method", "valid_output", "fallback_used",
        "exposure_A", "exposure_B", "mean_member_exposure_A", "mean_member_exposure_B",
        "feature_direction", "unnormalized_direction", "exclusive_direction",
        "prompt_sha256", "input_ids_sha256", "config_sha256",
    )} for row in lookup.values()]
    save_json(output / "label_blind_measurements.json", {
        "status": "computed_before_loading_isolated_target_labels", "features": features,
        "prepared_requests_sha256": sha(prepared / "requests.json"),
        "predictions_sha256": sha(run_dir / "predictions.jsonl") if (run_dir / "predictions.jsonl").exists() else None,
        "measurements": exposure_rows,
    })
    # All feature definitions and target-blind responses have now been persisted.
    labels = read_json(prepared / "labels.json")
    for c in cases:
        target = labels[c["request_id"]]["target_id"]
        if target not in c["candidates"]:
            raise ValueError("Target missing from candidate pool")
        a, b = (set(c["features"][f]["candidate_match_ids"]) for f in ("A", "B"))
        stratum = "both" if target in a & b else "A_only" if target in a else "B_only" if target in b else "neither"
        for arm in ARMS:
            row = lookup.get((c["request_id"], arm))
            if row is not None:
                row.update(ranking_metrics(row["ranking"], target))
                row["target_feature_stratum"] = stratum
    methods = []
    for arm in ARMS + ["direct_full_CF"]:
        if arm == "direct_full_CF":
            rows = [{"valid_output": True, "fallback_used": False, "input_tokens": 0, "output_tokens": 0,
                     **ranking_metrics(c["direct_ranking"][:10], labels[c["request_id"]]["target_id"])} for c in cases]
        else:
            rows = [lookup[(c["request_id"], arm)] for c in cases if (c["request_id"], arm) in lookup]
        methods.append({
            "method": arm, "n_scheduled": len(cases), "n_completed": len(rows),
            "valid_n": sum(r["valid_output"] for r in rows),
            "invalid_n": sum(not r["valid_output"] for r in rows),
            "fallback_n": sum(r["fallback_used"] for r in rows),
            "truncated_n": sum(bool(r.get("truncated")) for r in rows),
            "ndcg_at_10": mean([r["ndcg_at_10"] for r in rows]),
            "recall_at_10": mean([r["recall_at_10"] for r in rows]),
            "input_tokens": token_summary(rows, "input_tokens"),
            "output_tokens": token_summary(rows, "output_tokens"),
            "wall_seconds": token_summary(rows, "wall_seconds"),
        })
    specifications = [
        ("primary_D_ln2", {"steer_A_ln2": 1, "steer_B_ln2": -1}, "feature_direction"),
        ("exploratory_D_ln10", {"steer_A_ln10": 1, "steer_B_ln10": -1}, "feature_direction"),
        ("repetition_D", {"repeat_A": 1, "repeat_B": -1}, "feature_direction"),
        ("D_ln2_minus_repetition_D", {"steer_A_ln2": 1, "steer_B_ln2": -1, "repeat_A": -1, "repeat_B": 1}, "feature_direction"),
        ("native_minus_sham", {"native_plain": 1, "sham": -1}, "feature_direction"),
        ("sham_minus_physical_repeat", {"sham": 1, "sham_repeat": -1}, "feature_direction"),
        ("history_steer_minus_sham", {"steer_history_ln2": 1, "sham": -1}, "feature_direction"),
        ("exclusive_D_ln2", {"steer_A_ln2": 1, "steer_B_ln2": -1}, "exclusive_direction"),
        ("exclusive_D_ln10", {"steer_A_ln10": 1, "steer_B_ln10": -1}, "exclusive_direction"),
        ("exclusive_repetition_D", {"repeat_A": 1, "repeat_B": -1}, "exclusive_direction"),
        ("unnormalized_D_ln2", {"steer_A_ln2": 1, "steer_B_ln2": -1}, "unnormalized_direction"),
    ]
    feature_contrasts = [paired_contrast(cases, lookup, coefs, field, args, name)
                         for name, coefs, field in specifications]
    quality_contrasts = []
    for arm in ARMS:
        if arm == "sham":
            continue
        for metric in ("ndcg_at_10", "recall_at_10"):
            quality_contrasts.append(paired_contrast(cases, lookup, {arm: 1, "sham": -1}, metric, args, arm + "_minus_sham_" + metric))
    quality_lookup = dict(lookup)
    for c in cases:
        quality_lookup[(c["request_id"], "direct_full_CF")] = {
            "valid_output": True,
            **ranking_metrics(c["direct_ranking"][:10], labels[c["request_id"]]["target_id"]),
        }
    quality_vs_direct = [paired_contrast(cases, quality_lookup, {arm: 1, "direct_full_CF": -1}, metric, args, arm + "_minus_direct_CF_" + metric)
                         for arm in ARMS for metric in ("ndcg_at_10", "recall_at_10")]
    consistency = {
        "native_vs_sham": paired_consistency(cases, lookup, "native_plain", "sham", args),
        "sham_repeat": paired_consistency(cases, lookup, "sham", "sham_repeat", args),
        "steering_ln2_A_vs_B": paired_consistency(cases, lookup, "steer_A_ln2", "steer_B_ln2", args),
    }
    target_strata = []
    for name in ("A_only", "B_only", "both", "neither"):
        for arm in ARMS:
            rows = [r for r in lookup.values() if r["method"] == arm and r["target_feature_stratum"] == name]
            target_strata.append({"target_feature_stratum": name, "method": arm, "n": len(rows),
                                  "ndcg_at_10": mean([r["ndcg_at_10"] for r in rows]),
                                  "recall_at_10": mean([r["recall_at_10"] for r in rows])})
    result = {
        "schema": "feature_salience_v10_independent_analysis_v1",
        "status": "completed_development_only_lexical_pilot" if complete else "partial_development_pilot_snapshot",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "new_model_calls_by_analysis": 0, "confirmatory": False,
        "n_scheduled_users": len(cases), "n_completed_prediction_rows": len(lookup),
        "n_expected_prediction_rows": len(expected),
        "domain_counts": dict(collections.Counter(c["domain"] for c in cases)),
        "missing_predictions": [list(k) for k in sorted(expected - set(lookup))],
        "source_hashes": {
            "script": sha(__file__),
            "prepared": artifact_hashes(prepared, ["requests.json", "labels.json", "manifest.json", "protocol.json", "pre_inference_validation.json", "census.json"]),
            "run": artifact_hashes(run_dir, ["predictions.jsonl", "attempts.jsonl", "config.json", "tasks.json", "preflight.json", "runtime.json", "INFERENCE_DONE.json"]),
        },
        "validation": {"one_request_per_user": True, "labels_isolated": True,
                       "fallback_exact_frozen_full_CF": True, "same_input_arms_prompt_and_token_hashes_equal": True,
                       "all_predictions_physical_calls": True, "duplicate_predictions": 0,
                       "attention_runtime_verified_here": False,
                       "attention_note": "Runtime mask/head correctness belongs to the runner preflight, whose file hash is recorded. This analyzer checks outcome/accounting invariants only."},
        "bootstrap": {"draws": args.bootstrap, "seed": args.seed, "method": "user-cluster percentile, preserving domain counts", "descriptive_only": True},
        "feature_definition": "History-selected visible metadata lexical terms, not validated semantic attributes or causal drivers of user choice.",
        "exposure_definition": "E_f=sum of raw 1/log2(rank+1) exposure over returned top10 candidates matching f, exactly as frozen in the execution protocol; no full-list discount normalization. F=E_A/nA-E_B/nB. Overlap need not cancel when nA != nB.",
        "analysis_scale_correction": {"initial_analyzer_error": "An extra division by the fixed full-list discount sum was not in the frozen execution protocol.", "correction": "Restore raw discount exposure; rerun all derived exposure metrics and descriptive intervals without changing any inference or quality metric.", "constant_factor": sum(WEIGHTS_RAW), "new_model_calls": 0, "preserved_old_output": scale_audit},
        "features": features, "methods": methods, "feature_contrasts": feature_contrasts,
        "preparation_context": preparation_context(prepared, cases),
        "quality_contrasts_vs_sham": quality_contrasts,
        "quality_contrasts_vs_direct_CF": quality_vs_direct, "consistency": consistency,
        "target_strata_descriptive": target_strata,
        "accounting": attempts_accounting(run_dir, predictions),
        "reproduce_command": f"python -B {Path(__file__).resolve()} --prepared {prepared.resolve()} --run-dir {run_dir.resolve()} --output {output.resolve()} --bootstrap {args.bootstrap} --seed {args.seed} --require-complete",
        "limitations": [
            "Development users and observations were already used in prior research; this is not a new confirmation sample.",
            "Fixed last-four-layer all-query-head configuration is not task-profiled PASTA. ln(10) is dose exploration, not model selection.",
            "Positive feature-directed exposure shows controllable ranking bias, not the cause of original facts/summary gains.",
            "Target-feature conditioning partly reflects the definition of directional promotion and does not establish user-choice causality.",
            "Full history, fixed full-CF scores and target-injected 50-item pools test conditional reranking, not candidate retrieval or cross-domain transfer.",
            "Invalid outputs remain in pipeline estimates through frozen direct-CF fallback. Common-valid sensitivity changes the denominator.",
            "Sixteen development users and many descriptive contrasts do not support a general method-superiority claim.",
            "Feature eligibility favors longer histories. This lexical pilot does not test benefits for sparse users.",
        ],
    }
    save_json(output / "results.json", result)
    csv_rows = [{k: r.get(k) for k in ("request_id", "user_id", "domain", "method", "valid_output", "fallback_used", "ndcg_at_10", "recall_at_10", "input_tokens", "output_tokens", "exposure_A", "exposure_B", "mean_member_exposure_A", "mean_member_exposure_B", "feature_direction", "exclusive_direction", "target_feature_stratum")} for r in lookup.values()]
    write_csv(output / "per_user.csv", csv_rows)
    html_report(output / "index.html", result)
    print(json.dumps({"status": result["status"], "users": len(cases), "rows": len(lookup),
                      "primary_D_ln2": feature_contrasts[0]["pipeline"]["mean"], "output": str(output)}, ensure_ascii=False))


def self_test():
    # Distinct candidates outside top10 receive exactly zero exposure.
    ranking = list(range(10))
    assert exposure(ranking, {11}) == 0
    assert math.isclose(exposure(ranking, set(ranking)), sum(WEIGHTS_RAW))
    assert ranking_metrics(ranking, 0) == {"ndcg_at_10": 1.0, "recall_at_10": 1.0}
    assert ranking_metrics(ranking, 12) == {"ndcg_at_10": 0.0, "recall_at_10": 0.0}
    a, b = {0, 1, 2}, {2, 3}
    one = lexical_measure(ranking, a, b)
    two = lexical_measure(list(reversed(ranking)), a, b)
    explicit = sum((float(i in a) / len(a) - float(i in b) / len(b)) *
                   (WEIGHTS[ranking.index(i)] - WEIGHTS[list(reversed(ranking)).index(i)]) for i in ranking)
    assert math.isclose(one["feature_direction"] - two["feature_direction"], explicit)
    assert lexical_measure(ranking, {0}, {0, 1})["exclusive_direction"] is None
    assert one["exclusive_direction"] is not None
    print("Passed numeric exposure, overlap normalization, exclusive-denominator and heldout-metric invariants; synthetic checks only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "runs/feature_salience_v10/prepared")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/feature_salience_v10/pilot_v1")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/feature_salience_v10/pilot")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.bootstrap < 0:
            parser.error("--bootstrap must be nonnegative")
        analyze(args)


if __name__ == "__main__":
    main()

"""Descriptive user-level decomposition of completed, already scored results.

No inference, re-selection, hypothesis test, or bootstrap is performed. The
candidate-covered subset is a conditional diagnostic, not a new target cohort.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

ORDERS = ("cf", "shuffled")
METRICS = ("ndcg_at_10", "recall_at_10")
MODES = ("strict", "cf_fallback")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(value):
    return "win" if value > 1e-12 else "loss" if value < -1e-12 else "tie"


def mean(values):
    return statistics.fmean(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("refusing to overwrite diagnostic output")
    full = json.loads(args.analysis.read_text())
    native_rows = [json.loads(line) for line in args.native.read_text().splitlines() if line.strip()]
    native = {row["user_id"]: row for row in native_rows}
    assert len(native) == len(native_rows) == 398
    rows = {}
    for row in full["per_query_metrics"]:
        key = row["user_id"], row["order"], row["arm"]
        assert key not in rows
        rows[key] = row
    users = sorted(native)
    assert len(rows) == 398 * 2 * 6
    covered = [u for u in users if rows[u, "cf", "C"]["target_in_candidates"]]
    for u in users:
        for order in ORDERS:
            for arm in ("C", "D"):
                assert rows[u, order, arm]["target_in_candidates"] == (u in covered)
                if u not in covered:
                    assert all(rows[u,order,arm][mode][metric] == 0 for mode in MODES for metric in METRICS)
            for mode in MODES:
                for metric in METRICS:
                    assert rows[u, order, "C0"][mode][metric] == native[u]["C0"][metric]

    def value(u, arm, mode, metric, order=None):
        if arm == "C0_native":
            return native[u]["C0"][metric]
        return rows[u, order, arm][mode][metric] if order else mean(
            rows[u, o, arm][mode][metric] for o in ORDERS)

    def contrast(selected, left, right, mode, metric, order=None):
        differences = [value(u, left, mode, metric, order) - value(u, right, mode, metric, order)
                       for u in selected]
        counts = Counter(classify(x) for x in differences)
        return {"mean_delta": mean(differences), **{k: counts[k] for k in ("win", "loss", "tie")}}

    def summarize(selected):
        answer = {"users": len(selected), "order_pairs": 2 * len(selected), "modes": {}}
        for mode in MODES:
            result = {"arms": {}, "contrasts": {}, "by_order": {}, "hit_cells": {}}
            for arm in ("C0_native", "C", "D"):
                result["arms"][arm] = {metric: mean(value(u, arm, mode, metric) for u in selected)
                                       for metric in METRICS}
            for left, right in (("D", "C"), ("C", "C0_native"), ("D", "C0_native")):
                result["contrasts"][left + "-" + right] = {
                    metric: contrast(selected, left, right, mode, metric) for metric in METRICS}
            cells = defaultdict(list)
            patterns = Counter()
            for u in selected:
                pattern = []
                for order in ORDERS:
                    cell = "".join(str(int(value(u, arm, mode, "recall_at_10", order)))
                                   for arm in ("C0_native", "C", "D"))
                    cells[cell].append({"user_id": u, "order": order})
                    pattern.append(cell)
                patterns["/".join(pattern)] += 1
            for cell in ("000", "001", "010", "011", "100", "101", "110", "111"):
                result["hit_cells"][cell] = {"order_pairs": len(cells[cell]),
                    "distinct_users": len({x["user_id"] for x in cells[cell]}), "members": cells[cell]}
            result["per_user_hit_pattern_cf_then_shuffled"] = dict(patterns)
            for order in ORDERS:
                result["by_order"][order] = {
                    "arms": {arm: {metric: mean(value(u, arm, mode, metric, order) for u in selected)
                                   for metric in METRICS} for arm in ("C0_native", "C", "D")},
                    "D-C": {metric: contrast(selected, "D", "C", mode, metric, order) for metric in METRICS},
                    "contribution_to_pooled_D-C": {
                        metric: mean(value(u, "D", mode, metric, order) - value(u, "C", mode, metric, order)
                                     for u in selected) / 2 for metric in METRICS}}
            answer["modes"][mode] = result
        validity = {}
        for arm in ("C", "D"):
            validity[arm] = {}
            for order in (*ORDERS, "both"):
                selected_rows = [rows[u, o, arm] for u in selected for o in (ORDERS if order == "both" else (order,))]
                invalid = [r for r in selected_rows if not r["valid"]]
                validity[arm][order] = {"rows": len(selected_rows), "invalid_rows": len(invalid),
                    "invalid_users": len({r["user_id"] for r in invalid}),
                    "errors": dict(Counter(error for r in invalid for error in r["errors"]))}
        answer["validity"] = validity
        groups = defaultdict(list)
        for u in selected:
            for order in ORDERS:
                key = "C_{}_D_{}".format("valid" if rows[u,order,"C"]["valid"] else "invalid",
                                         "valid" if rows[u,order,"D"]["valid"] else "invalid")
                groups[key].append((u,order))
        answer["D-C_by_validity_pair"] = {key: {"order_pairs": len(members),
            "distinct_users": len({u for u,o in members}),
            "contribution_to_pooled_delta": {mode: {metric:
                sum(value(u,"D",mode,metric,o)-value(u,"C",mode,metric,o) for u,o in members)/(2*len(selected))
                for metric in METRICS} for mode in MODES}} for key,members in groups.items()}
        return answer

    report = {"schema": "cross_domain_transfer_reader_path_decomposition_v1",
        "independent_unit": "user; two orders averaged before win/loss/tie counts and means",
        "scope": "Descriptive decomposition of frozen completed analysis; no new bootstrap or p-values",
        "covered_subset_warning": "Conditional diagnostic only; 9 covered users are not representative of 398 users or a fresh evaluated cohort",
        "hit_cell_digit_order": ["C0_native", "C", "D"],
        "cell_distinct_users_overlap_warning": "A user may enter different hit cells under the two orders; row counts are repeated outcomes, not independent users",
        "source_alpha": full["selected_alpha"], "factorial_degenerate": full["factorial_degenerate"],
        "candidate_coverage": full["candidate_coverage"],
        "all_users": summarize(users), "candidate_covered_only": summarize(covered),
        "covered_user_details": [], "original_primary_decision": full["primary_decision"],
        "llm_calls_issued": 0, "new_hypothesis_tests": 0,
        "source_files_sha256": {str(p.resolve()): sha(p) for p in (args.analysis,args.native,Path(__file__))}}
    for u in covered:
        base = rows[u,"cf","C"]
        report["covered_user_details"].append({"request_id": base["request_id"], "user_id":u,
            "domain":base["domain"], "stratum":base["stratum"], "C0_native_target_rank":native[u]["target_rank_C0"],
            "C0_native":native[u]["C0"],
            "orders": {o: {arm: {"valid":rows[u,o,arm]["valid"], "errors":rows[u,o,arm]["errors"],
                       **{mode:rows[u,o,arm][mode] for mode in MODES}} for arm in ("C","D")} for o in ORDERS},
            "user_averaged_D-C": {mode: {metric:value(u,"D",mode,metric)-value(u,"C",mode,metric)
                 for metric in METRICS} for mode in MODES}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write("\n")
    summary = {"output":str(args.output)}
    for group in ("all_users", "candidate_covered_only"):
        summary[group] = {"users":report[group]["users"], "validity":report[group]["validity"], "modes":{}}
        for mode, result in report[group]["modes"].items():
            summary[group]["modes"][mode] = {key:result[key] for key in ("arms", "contrasts", "by_order")}
            summary[group]["modes"][mode]["hit_cells"] = {
                cell:{k:v for k,v in counts.items() if k != "members"} for cell,counts in result["hit_cells"].items()}
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    main()

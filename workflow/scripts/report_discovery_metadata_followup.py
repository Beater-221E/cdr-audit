#!/usr/bin/env python3
"""Post-scan D2 metadata interactions; leaves the frozen 124-test report unchanged."""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_attribution import boot, holm

def read(path):
    return json.loads(path.read_text())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report-dir", default="reports/discovery_v3/llm")
    p.add_argument("--bootstrap-replicates", type=int, default=4000)
    args = p.parse_args()
    root = Path(args.report_dir)
    audit = read(root / "audit.json")
    assert audit["complete"] and audit["logical_reader_rows"] == 2688
    rows = read(root / "logical_results.json")
    main_contrasts = read(root / "contrasts.json")
    assert sum(c["family_kind"] == "primary" for c in main_contrasts) == 124
    lookup = {(r["reader"], r["request_id"], r["method"]): r for r in rows}
    ids = sorted({r["request_id"] for r in rows})
    assert len(ids) == 64
    contrasts = []
    for reader in ("qwen3b", "qwen7b"):
        for mode in ("omitted", "permuted"):
            terms = {}
            for pair in ("AA", "AB", "BA", "BB"):
                weight = .5 if pair in ("AB", "BA") else -.5
                terms[f"d2_{pair}_{mode}"] = weight
                terms[f"d2_{pair}_aligned"] = -weight
            for metric in ("ndcg_at_10", "recall_at_10"):
                c = {"reader":reader, "metadata_mode":mode, "metric":metric,
                     "contrast":f"crossed_minus_matched_{mode}_minus_aligned",
                     "terms":terms, "cohort":"all", "family":"post_scan_metadata_interactions_8"}
                delta = [sum(w * lookup[reader, rid, method][metric] for method,w in terms.items())
                         for rid in ids]
                c.update(boot(delta, args.bootstrap_replicates, json.dumps(c,sort_keys=True), True))
                contrasts.append(c)
    holm(contrasts)
    for c in contrasts:
        c["family_size"] = 8
    result = {
        "status":"Post-scan exploratory follow-up on the same inspected 64 users; not independent confirmation.",
        "reason":"Directly test whether the crossed-minus-matched source effect changes with metadata; separate significant/nonsignificant within-mode tests cannot establish moderation.",
        "definition":"For each user, 0.5*(AB+BA-AA-BB) under omitted/permuted metadata minus the same contrast under aligned metadata.",
        "statistics":{"paired_user_bootstrap_replicates":args.bootstrap_replicates,
                      "signflip_replicates":20000,"holm_family_size":8,
                      "family":"2 readers x 2 metrics x 2 metadata changes",
                      "main_124_family_unchanged":True},
        "interpretation_limits":["This follow-up was specified after reading the main results.",
                                 "Omission changes context length; its interaction does not isolate correct semantic alignment.",
                                 "Permutation preserves metadata text multiset but breaks its correspondence to candidate identity.",
                                 "A statistical interaction does not identify the model's internal mechanism."],
        "inputs":{str(root/name):hashlib.sha256((root/name).read_bytes()).hexdigest()
                  for name in ("audit.json","logical_results.json","contrasts.json")},
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "contrasts":contrasts
    }
    out = root / "metadata_interaction_followup.json"
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    secondary = {
        "status":"Secondary paired baseline comparisons copied from the completed main report; no new tests and no redefinition of correction families.",
        "source":str(root/"contrasts.json"),
        "source_sha256":result["inputs"][str(root/"contrasts.json")],
        "families":"Per reader/metric/cohort:15 baseline challenges; per metric/cohort:6 backend variants.",
        "comparisons":[c for c in main_contrasts if c["family_kind"] != "primary"]
    }
    (root/"d1_secondary_baseline_challenges.json").write_text(json.dumps(secondary,ensure_ascii=False,indent=2)+"\n")
    print("POST-SCAN INTERACTIONS reader metadata metric mean CI-low CI-high p-Holm8")
    for c in contrasts:
        print(c["reader"],c["metadata_mode"],c["metric"],
              *[round(c[k],6) for k in ("mean","ci_low","ci_high","p_holm")])
    print("SECONDARY D1 all-user memory vs same-state direct: reader contrast mean CI-low CI-high p-Holm")
    for c in secondary["comparisons"]:
        if c["family_kind"]=="baseline_challenge" and c["cohort"]=="all" and c["metric"]=="ndcg_at_10" and ("facts_minus_state_direct" in c["contrast"] or "summary_minus_state_direct" in c["contrast"]):
            print(c["reader"],c["contrast"],*[round(c[k],6) for k in ("mean","ci_low","ci_high","p_holm")])

if __name__ == "__main__":
    main()

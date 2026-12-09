#!/usr/bin/env python3
"""Build a local pseudonymized outcome-analysis artifact; no model calls.

This packaging utility is outside all frozen inference/analysis protocols.
The private identifier map is deliberately kept outside the paper/artifact tree.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "reports/memory_revision_v1"
PAPER = REPO / "paper/aaai_workshop_memory_audit_v2"
ARTIFACT = PAPER / "artifact"


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


LABELS = {
    "C": r"C", "C_hard5": r"C^{h}", "L0": r"L_0", "LF": r"L_F", "LM": r"L_M",
    "LD": r"L_D", "LDF": r"L_{DF}", "LF_hard5": r"L_F^{h}", "LM_hard5": r"L_M^{h}",
    "BF_legacy": r"B_F^{\mathrm{legacy}}", "BM_legacy": r"B_M^{\mathrm{legacy}}",
    "BD_legacy": r"B_D^{\mathrm{legacy}}", "BF_end": r"B_F^{\mathrm{end}}",
    "BM_end": r"B_M^{\mathrm{end}}", "BD_end": r"B_D^{\mathrm{end}}",
    "BF_competitive_legacy": r"B_F^{\mathrm{legacy,sel}}", "BM_competitive_legacy": r"B_M^{\mathrm{legacy,sel}}",
    "BF_competitive_end": r"B_F^{\mathrm{end,sel}}", "BM_competitive_end": r"B_M^{\mathrm{end,sel}}",
}


def terms_label(terms):
    parts = []
    for name, coefficient in terms.items():
        assert coefficient in (-1, 1)
        sign = "+" if coefficient > 0 else "-"
        if not parts and sign == "+":
            sign = ""
        parts.append(sign + LABELS[name])
    return "$" + "".join(parts) + "$"


def choose_secondary(effects):
    wanted = [
        {"BM_end": 1, "BF_end": -1}, {"BM_end": 1, "BD_end": -1},
        {"BM_end": 1, "C": -1}, {"BF_end": 1, "C": -1},
        {"LM_hard5": 1, "LF_hard5": -1}, {"LDF": 1, "L0": -1},
        {"LF": 1, "LDF": -1, "LM": -1, "LD": 1},
        {"LM": 1, "L0": -1, "BM_end": -1, "C": 1},
    ]
    selected = []
    for terms in wanted:
        matches = [e for e in effects if e["terms"] == terms and e["metric"] == "ndcg10"
                   and e["policy"] == "cf_fallback" and e["stratum"] == "all"
                   and abs(e["confidence_level"] - .95) < 1e-12]
        if len(matches) > 1:
            raise RuntimeError("Duplicate secondary report contrast")
        selected.extend(matches)
    return selected


def write_tables(analysis, primary_and_sensitivity, secondary):
    lines = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Condition & NDCG@10 & HR@10 & Invalid \\", r"\midrule"]
    for row in analysis["means"]:
        lines.append("$" + LABELS[row["condition"]] + "$ & " + f"{row['ndcg10']:.5f} & {row['hr10']:.5f} & {row['invalid_outputs']}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
        r"\caption{All 19 original/revision conditions on 840 IO users. $h$ denotes the hard-five pool; legacy/end denotes the embedding adapter; sel denotes development-selected fusion. Reader invalid outputs use the corresponding pool's CF fallback.}",
        r"\label{tab:s-revision-means}", r"\end{table}"])
    for role, label, caption in [
        ("revision_primary", "tab:s-revision-primary", "The three frozen revision primaries and their 98.333\\% CIs. All use 840 users and 420 donor components."),
        ("primary_sensitivity", "tab:s-revision-sensitivity", "Prespecified revision sensitivities retain 98.333\\% CIs. Component identities are retained after filtering; the table gives the selected population size."),
    ]:
        lines.extend([r"\begin{table*}[t]", r"\centering", r"\begin{tabular}{llrrl}", r"\toprule",
                      r"Contrast & Policy & Users & Estimate & 98.333\% CI \\", r"\midrule"])
        policy_labels = {"cf_fallback": "CF fallback", "strict_zero": "Strict zero",
                         "common_valid": "Common valid", "no_own_summary_fallback": "No own-summary fallback"}
        for row in primary_and_sensitivity:
            if row["role"] != role:
                continue
            lines.append(f"${row['contrast']}$ & {policy_labels[row['policy']]} & {row['n_users']} & ${row['estimate']:+.5f}$ & $[{row['ci_low']:+.5f},{row['ci_high']:+.5f}]$" + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}", "\\caption{" + caption + "}",
                      "\\label{" + label + "}", r"\end{table*}"])
    lines.extend([r"\begin{table*}[t]", r"\centering", r"\begin{tabular}{lrl}", r"\toprule",
                  r"Explanatory contrast & Estimate & 95\% CI \\", r"\midrule"])
    for row in secondary:
        lines.append(terms_label(row["terms"]) + f" & ${row['estimate']:+.5f}$ & $[{row['ci_low']:+.5f},{row['ci_high']:+.5f}]$" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  r"\caption{Selected explanatory revision contrasts, without promotion into the three-primary family. In particular, the positive end-adapter own-summary versus donor comparison does not establish a benefit over CF or isolate personalized transfer from donor mismatch.}",
                  r"\label{tab:s-revision-secondary}", r"\end{table*}"])
    target = PAPER / "data/supplement_revision_tables.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")


def main():
    analysis = load(REPORT / "analysis.json")
    independent = load(REPORT / "INDEPENDENT_CHECK.json")
    assert analysis["status"] == "complete" and independent["status"] == "passed"
    with (REPORT / "per_user.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    assert len(rows) == 840
    assert len({row["user_id"] for row in rows}) == 840
    assert len({row["donor_component_id"] for row in rows}) == 420
    private_path = REPORT / "artifact_private_ids.json"
    if private_path.exists():
        private = load(private_path)
        assert set(private["users"]) == {row["user_id"] for row in rows}
        assert set(private["components"]) == {row["donor_component_id"] for row in rows}
    else:
        private = {"scope": "PRIVATE: never place in the anonymous artifact",
                   "users": {row["user_id"]: "U" + secrets.token_hex(8) for row in rows},
                   "components": {key: "G" + secrets.token_hex(8) for key in dict.fromkeys(row["donor_component_id"] for row in rows)}}
        save(private_path, private)
        os.chmod(private_path, 0o600)
    assert len(set(private["users"].values())) == 840
    assert len(set(private["components"].values())) == 420
    data = ARTIFACT / "data"
    data.mkdir(parents=True, exist_ok=True)
    renamed = {"user_id": "evaluation_id", "donor_component_id": "component_id"}
    with (data / "per_user.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[renamed.get(field, field) for field in fields])
        writer.writeheader()
        for row in rows:
            cleaned = {renamed.get(key, key): value for key, value in row.items()}
            cleaned["evaluation_id"] = private["users"][row["user_id"]]
            cleaned["component_id"] = private["components"][row["donor_component_id"]]
            writer.writerow(cleaned)
    selected = [effect for effect in analysis["effects"] if effect["contrast"] in {"E", "H", "P"}
                and effect["metric"] == "ndcg10" and effect["stratum"] == "all"
                and effect["role"] in {"revision_primary", "primary_sensitivity"}]
    assert len([effect for effect in selected if effect["role"] == "revision_primary"]) == 3
    secondary = choose_secondary(analysis["effects"])
    keys = ["contrast", "terms", "metric", "policy", "role", "stratum", "estimate", "ci_low", "ci_high",
            "confidence_level", "n_users", "n_components"]
    save(data / "expected_results.json", {"means": analysis["means"],
        "effects": [{key: effect[key] for key in keys} for effect in selected + secondary]})
    save(data / "statistical_specification.json", {
        "users": 840, "donor_components": 420, "replicates": 10000, "seed": 20261111,
        "primary_contrasts": {"E": "BM_end - BM_legacy", "H": "LM_hard5 - LF_hard5 - LM + LF", "P": "LF - LDF"},
        "primary_confidence_level": 1 - .05 / 3, "secondary_confidence_level": .95,
        "strata": "target domain, lexical order", "within_stratum_component_order": "first occurrence in retained CSV order",
        "sampler": "numpy.default_rng(seed); multinomial(number of components, uniform probabilities), blocks of 250 replicates",
        "filtered_masks": "retain original component identity; resample surviving components, including their surviving members",
        "domain_weights": "number of retained users in domain divided by total retained users",
        "interval": "percentile, numpy.quantile linear interpolation",
        "random_number_generator_independently_validated": False,
        "legacy_original_primary_J_historical_interval_not_reestimated_here": True})
    save(data / "historical_followup_aggregates.json", {
        "scope": "Aggregates transcribed from the retained historical supplement; per-user model/domain followups are not in this package",
        "reader_means": [
            {"setting": "Mistral reader IO", "n": 840, "C": [.23672,.38810], "L0": [.22561,.37857], "LF": [.21469,.36548], "LM": [.20969,.35595]},
            {"setting": "Explicit CF fields removed IO", "n": 840, "C": [.23672,.38810], "L0": [.16033,.31786], "LF": [.17157,.31190], "LM": [.16437,.30833]},
            {"setting": "Mistral writer IO", "n": 840, "C": [.23672,.38810], "L0": [.23366,.38095], "LF": [.23656,.39524], "LM": [.22722,.37381]},
            {"setting": "Disjoint CV", "n": 372, "C": [.26523,.45699], "L0": [.26278,.45430], "LF": [.25915,.44355], "LM": [.26109,.44624]}],
        "metric_order": ["NDCG@10", "HR@10"]})
    ai = load(REPORT / "ai_review_report.json")
    save(data / "ai_review_summary.json", {key: ai[key] for key in ["n_cases", "reviewers", "human_annotation",
        "reviewer_model_and_version", "labels", "cross_tabulation", "sample_interpretation", "limits"]})
    for name in ["ai_review_agreement.csv", "ai_review_3x3_tables.csv", "hit_transitions.csv"]:
        shutil.copyfile(REPORT / name, data / name)
    save(data / "audit_scope.json", {
        "historical_named_formal_stages": {"original_confirmation":4200, "Mistral_reader":2520,
            "CF_fields_removed":2520, "Mistral_writer":840, "new_summary_reader":840, "CV_writer":372, "CV_reader":1116},
        "historical_named_stage_total":12408, "last_two_experiments_four_stage_subset":3168,
        "historical_metric_scalar_subset":11376, "historical_total_is_not_all_lifetime_physical_executions":True,
        "revision_formal_reader_executions":2520, "revision_reader_replays":6,
        "revision_writer_executions":0, "formal_embedding_chunk_passes":33856, "technical_embedding_chunk_passes":72,
        "revision_metric_scalars_checked":31920, "original_metric_scalars_included":13440,
        "corrected_fusion_grid_rankings_checked":12600, "metric_mismatches":0,
        "original_global_server_log_reconciliation":"partial; not repaired by this package",
        "legacy_encoder_cache_complete_precision_attention_batching_provenance":"not established",
        "ending_token_causal_effect_isolated":False,
        "donor_records_after_recipient_target_event":161,
        "donor_time_mismatch_also_limits_summary_donor_contrasts":True,
        "ai_review_has_human_gold_labels":False, "public_release_claimed":False,
        "full_inference_reproduction_included":False})
    (ARTIFACT / "README.txt").write_text("""LOCAL ANONYMOUS OUTCOME-ANALYSIS ARTIFACT

Scope
  840 original IO users, 420 matched donor components, 19 original/revision
  conditions. Per-user metric aggregation, the three revision E/H/P contrasts,
  their prespecified sensitivities, and selected explanatory contrasts are
  reconstructed offline. Historical writer/reader/CV followups are aggregates
  only. This is a locally prepared package, not a claim of public release.

Run (Python 3.10+ and NumPy already installed)
  python reproduce.py --verify --output reproduced_results.json
  No GPU, network, model weights, API, service, or inference is used.

Data and identities
  data/per_user.csv contains retained per-user NDCG@10/HR@10, validity and
  own-summary-fallback flags, target domains, and artifact-local random IDs.
  User pairing and donor-component membership are preserved. Original IDs and
  their private mapping are excluded. Row order is preserved for deterministic
  component ordering. This is pseudonymization, not a formal privacy guarantee.

Statistics
  The script independently aggregates component-count bootstrap resamples using
  the frozen sampling specification. It compares means, effects, and interval
  endpoints with retained results at tolerance 1e-12. It does not independently
  validate the NumPy random-number generator. Confidence levels are explicit:
  E/H/P and their sensitivities 98.333%; selected explanatory contrasts 95%.
  Historical original-J confidence intervals are not silently redefined.
  Uncertain effects do not prove equality or no information.

What is NOT reproduced
  This package starts from retained per-user metrics. It does not regenerate
  candidates, CF, summaries, reader outputs, embeddings, or rankings, nor infer
  execution provenance from matching aggregate numbers. The study's separate
  ranking-to-metric and physical-call audits are summarized, not replaced.
  Original global server-log reconciliation remains partial. Numerical checks
  cannot establish all legacy embedding-cache precision/backend/batch settings.
  The revision therefore estimates an adapter replacement, not a proven pure
  ending-token causal effect. Donor time mismatch affects 161 recipients.
  AI labels have no human gold standard; reviewer model/version was not retained.

Full-inference reconstruction requirements
  A complete reconstruction additionally needs licensed Amazon23 interactions
  and metadata, event/eligibility rules and original prepared inputs, the exact
  CF checkpoint and fold-in state, source/donor construction, all prompt/payload
  templates and parser rules, pinned model/tokenizer files, and execution
  identity/log records. Those inputs and model weights are not included here.
  Missing historical execution records cannot be recovered by new inference.
  The analysis package alone is not a complete inference/code/data release.

Files
  MANIFEST.json binds bundled files by SHA256. data/expected_results.json carries
  verification targets; statistical_specification.json defines the resampling.
  audit_scope.json separates formal calls, replays, embedding passes and metric
  scalars. AI agreement tables preserve uncertain labels as a third category.
""")
    write_tables(analysis, selected, secondary)
    files = [p for p in ARTIFACT.rglob("*") if p.is_file() and p.name not in {"MANIFEST.json", "reproduced_results.json"}
             and "__pycache__" not in p.parts]
    forbidden = [b"$HOME_FS/", b"/home/", b"$HOME_FS"]
    raw_ids = [key.encode() for key in private["users"]] + [key.encode() for key in private["components"]]
    for path in files:
        payload = path.read_bytes()
        if any(token in payload for token in forbidden + raw_ids):
            raise RuntimeError("Identifier/path scan failed: " + str(path.relative_to(ARTIFACT)))
    save(ARTIFACT / "MANIFEST.json", {"schema":"anonymous-outcome-analysis-v1",
        "files_sha256": {str(p.relative_to(ARTIFACT)): sha(p) for p in sorted(files)},
        "source_report_sha256": {name:sha(REPORT/name) for name in ["analysis.json","per_user.csv","INDEPENDENT_CHECK.json"]},
        "identifier_and_local_path_scan":"passed", "private_mapping_included":False,
        "public_release":False, "full_inference_reproduction":False})
    env = {**os.environ, "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    subprocess.run([sys.executable, str(ARTIFACT / "reproduce.py"), "--verify", "--output",
                    str(REPORT / "artifact_reproduction.json")], check=True, cwd=ARTIFACT, env=env)
    archive = PAPER / "anonymous_analysis_artifact.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files + [ARTIFACT / "MANIFEST.json"]):
            bundle.write(path, arcname="offline_analysis/" + str(path.relative_to(ARTIFACT)))
    with tempfile.TemporaryDirectory(prefix="memory-analysis-artifact-") as temporary:
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(temporary)
        clean = Path(temporary) / "offline_analysis"
        subprocess.run([sys.executable, str(clean / "reproduce.py"), "--verify", "--output",
                        str(REPORT / "artifact_clean_directory_reproduction.json")], check=True, cwd=clean, env=env)
    save(PAPER / "artifact_manifest.json", {"artifact":archive.name, "sha256":sha(archive),
        "bytes":archive.stat().st_size, "local_preparation_only":True,
        "source_report_sha256":sha(REPORT / "analysis.json"),
        "direct_reproduction":load(REPORT / "artifact_reproduction.json")["status"],
        "clean_directory_reproduction":load(REPORT / "artifact_clean_directory_reproduction.json")["status"],
        "private_identifier_mapping_excluded":True, "full_inference_reproduction":False})
    print(json.dumps(load(PAPER / "artifact_manifest.json"), indent=2))


if __name__ == "__main__":
    main()

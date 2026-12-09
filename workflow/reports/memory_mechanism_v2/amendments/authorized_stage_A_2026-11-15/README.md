# v2 offline taxonomy and measurement plan

Start with `mechanism_report_v2.md` and `decision.md`. New model calls: **0**. All proposed pilot/main outputs are **NOT_RUN**. Historical protocols and results remain read-only. Human review is pending.

## Contents

- `loss_path_taxonomy.csv`: 24 lost, 8 gained, 24 matched NDCG-unchanged controls; overlapping labels plus a mutually exclusive CF×LF-rank display.
- `loss_path_summary.md`, `loss_path_aggregate.csv`, `loss_path_intersections.csv`: descriptive profiles, literal coverage, swaps and overlaps.
- `matching_pairs.csv`, `matching_balance.json`: without-replacement matches; 23/24 exact CF rank, 18/24 exact source count.
- `algorithmic_path_agreement.csv`, `human_review_sheet.csv`: independent deterministic classification agreement; no human agreement or factuality truth claimed.
- `sample_manifest.csv`, `technical_sample_manifest.csv`, `sampling_capacity.csv`: fixed input-stratified frames; main320, nested pilot96, nested format60, four separate technical cases.
- `measurement_ladder.md`, `pilot_format_control.md`, `pre_analysis_plan_v2.md`: measurement limits, exact stages, gates, intervention and statistics. These are plans before new calls, not retrospective preregistrations of old findings.
- `pilot_top20_results.csv`, `perturbation_response_results.csv`: intentionally header-only; no synthetic or imputed observations.
- `precision_context.csv/json`: historical HR-gap planning context, not power for the unknown presentation interaction.
- `offline_specification.json`, `input_manifest.json`, `input_inventory.csv`, `scripts_manifest.json`, `output_manifest.json`, `VALIDATION.json`, `STATUS.json`: definitions, provenance, checks and execution status.

## Reproduction

From the repository root, use Python with numpy/scipy for the builder; the validator uses only the standard library:

```bash
python scripts/build_memory_mechanism_v2.py
python scripts/validate_memory_mechanism_v2.py
```

The builder writes only v2 artifacts and does not access a model endpoint or load a model. Do not rerun it after actual model results are added without first versioning the output directory: it creates header-only not-run results as part of the offline delivery. Narrative plan/report files are not overwritten by the builder.

Artifacts contain local user/product identifiers and retained source texts. They are local research files, not an anonymized publication release. Original global server-log reconciliation and human factuality validation remain outside this audit.

## Target-competition amendment

`target_competition_report.md` describes the added comparison of each swapped candidate with the target. `target_competition_pairs.csv` contains164 in/out rows, `target_competition_by_user.csv` retains56 users, and `target_competition_summary.csv` gives descriptive group denominators. The original v2 case and plan files are retained under `amendments/competition_coding_2026-11-15/`. No sample or old taxonomy field is changed.

`scripts/code_memory_target_competition_v2.py` reproduces the amendment without models and independently checks the candidate CSV against original ranking JSON, prepared CF, and corrected dense scores. Do not rerun the base taxonomy builder alone and assume it retains these added columns; rerun the amendment after it if reproducing from scratch.

`scripts/prepare_memory_measurement_pilot_v2.py` prepares bounded request payloads only:16 technical plus360 format requests. It does not send requests or start a server. The prepared protocol remains NOT_AUTHORIZED_NOT_RUN, with target labels kept outside inference payloads. Exact hashes are reported in `pilot_preparation_validation.json`.

# v2 taxonomy and first-stage measurement audit

Start with `mechanism_report_v2.md`, `pilot_execution_report.md`, and `decision.md`. Authorized first stage: **376 reader calls, 0 writer, 0 encoder**. Current status: **STOP_FORMAT_FAILED**. Same-prompt top10 repetition matched120/120; top10/top20 ordered prefixes matched49/120, below114/120. No extension or main study ran. Human review remains pending.

## Contents

- `loss_path_taxonomy.csv`: 24 lost, 8 gained, 24 matched NDCG-unchanged controls; overlapping labels plus a mutually exclusive CF×LF-rank display.
- `loss_path_summary.md`, `loss_path_aggregate.csv`, `loss_path_intersections.csv`: descriptive profiles, literal coverage, swaps and overlaps.
- `matching_pairs.csv`, `matching_balance.json`: without-replacement matches; 23/24 exact CF rank, 18/24 exact source count.
- `algorithmic_path_agreement.csv`, `human_review_sheet.csv`: independent deterministic classification agreement; no human agreement or factuality truth claimed.
- `sample_manifest.csv`, `technical_sample_manifest.csv`, `sampling_capacity.csv`: fixed input-stratified frames; main320, nested pilot96, nested format60, four separate technical cases.
- `measurement_ladder.md`, `pilot_format_control.md`, `pre_analysis_plan_v2.md`: measurement limits, exact stages, gates, intervention and statistics. These are plans before new calls, not retrospective preregistrations of old findings.
- `pilot_top20_results.csv`:376 first-stage records (technical/formal, top10/top20), with unavailable ranks NA. `perturbation_response_results.csv` remains header-only.
- `pilot_analysis.json`, `pilot_execution_report.md`: independent parsing, frozen gates, and new-task descriptions.
- `pilot_execution_validation.json`:376 physical completions matched and1,128 metric cells checked (877 numeric,251 undefined), zero discrepancies.
- `pilot_prefix_descriptive.json`: post-gate descriptive membership/order and target-hit changes; no tests or gate changes.
- `pilot_analyzer_validation.json`, `pilot_analyzer_fixture_check.py`:34 offline fixtures and2 real-record compatibility checks.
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

## Executed-stage reproduction and status

The old validator's header-only checks apply to the archived offline delivery. Reproduce the completed stage's offline analysis only with:

```bash
python scripts/analyze_memory_measurement_pilot_v2.py
python scripts/validate_memory_measurement_execution_v2.py
```

Do not relaunch inference. Runtime authorization, frozen hashes, raw outputs and physical receipts are in `runs/memory_mechanism_v2/pilot_runtime/`. Prepared protocol and frozen planning documents retain their original NOT_RUN/not-authorized wording as historical snapshots. Current authorization/execution status is in runtime `AUTHORIZATION.json`/`STATUS.json`, report `STATUS.json`, and `decision.md`. Pre-execution reports are archived under `amendments/authorized_stage_A_2026-11-15/`. This phase does not close original historical global-log or human-factuality gaps.

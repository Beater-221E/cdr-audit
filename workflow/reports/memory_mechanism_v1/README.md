# Offline mechanism audit

Start with [mechanism_report.md](mechanism_report.md). This directory contains a post-hoc audit, not a new model experiment. New inference calls: **0**. Historical protocols/results were read only. See `VALIDATION.json` for the completed independent checks and their limits.

## Outputs

- `dag.md`, `variable_dictionary.csv`: causal boundaries and 67 variable definitions.
- `process_table.csv`: one row per unique user, IO 840 + CV 372.
- `candidate_table.csv`: 452,400 candidate-condition rows. Includes original LF/LM, available L0/LD/LDF, hard5 and hash-order outputs; `candidate_pool` separates changed pools. This is a large CSV and contains retained product/user identifiers; it is a local research artifact, not an anonymized public release.
- `case_control_table.csv`: all lost/gained/unchanged users, no result-dependent subsampling. `case_group` is hit-membership status, not NDCG change.
- `swap_summary.csv`, `decomposition.csv`, `risk_sets.csv`: swaps, metric accounting and denominators.
- `similarity_table.csv`, `cache_audit.csv`, `semantic_associations.csv`: corrected-cache scores, identity checks, and post-hoc proxy contrasts. Missing vectors are NA and were not regenerated.
- `inclusion_model_summary.csv`, `inclusion_strata.csv`, `model_diagnostics.json`: fixed three-feature candidate association diagnostic. It is a paired user-fixed-effects linear model, not conditional logistic or causal mediation. Missing-brand exclusions are explicit.
- `fusion_path_table.csv`, `fusion_crossing_pairs.csv`: exact retained RRF path accounting, separate from the reader.
- `retained_rankings.csv`: exported candidate-level ranks/validity sufficient to check the reported scalar metrics; not full model response provenance.
- `ai_label_associations.csv`: existing selected AI labels only, not human ground truth. NA, U and DISAGREE remain distinct.
- `mediator_ranking.csv`, `pre_analysis_plan.md`: evidence ledger and STOP decision. No new experiment is selected or authorized.
- `target_loss_paths.*`, `similarity_distributions.*`: standalone PDF/PNG scientific figures.
- `input_inventory.csv`, `read_manifest.json`, `integrity.json`, `VALIDATION.json`: input access, checksums, reconstruction and independent checks.

## Reproduction

Use an environment containing Python, numpy and pandas. Plotting additionally needs matplotlib. These scripts do not load a model, access an inference endpoint, or generate embeddings.

```bash
python scripts/build_memory_mechanism.py
python scripts/model_memory_mechanism.py
python scripts/validate_memory_mechanism.py
python scripts/plot_memory_mechanism.py
```

Run from the repository root. The original retained inputs must be present. Output tables are written only to this new audit directory. The initial diagnostic specification and the pre-fit measurement-availability rule are recorded separately; neither is represented as a prospective preregistration of previously unknown outcomes.

## Interpretation corrections

1. IO has 750 unchanged **NDCG values**, 808 unchanged **target-hit states**, and 373 unchanged **top10 member sets**.
2. Out-of-top10 target ranks are censored/NA, not ranks 11 or 51.
3. Similarity uses the corrected Qwen3 adapter: dense target hits F=234, M=232. Legacy counts 201/171 describe another adapter.
4. CV has no retained F/M embeddings in the supplied cache; NA never means zero similarity.
5. Some small conditional strata cannot support the fixed domain-stratified component interval; their CI is NA with a reason.
6. Historical CV 97.5% intervals retain their original status; new 95% intervals are separately labelled descriptive diagnostics.
7. Source entity coverage here is a fixed lexical heuristic. It is neither semantic factuality nor directly interchangeable with earlier surface-audit regex definitions.
8. No NDCG 0.01 threshold is applied to cosine margins, conditional risks or regression coefficients.

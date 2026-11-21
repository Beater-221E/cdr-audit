# Fresh196: outcomes-only statistical artifact

This package reconstructs the frozen independent-cohort statistics from
pseudonymized target outcomes. It makes no model or network calls. It does not
include source histories, generated profiles, item identifiers, full rankings,
model responses, service logs, or a reverse map to the original users.
Pseudonymization and data minimization are not a guarantee against linkage to
other data: domain membership and outcome patterns remain visible.

## Run

Use Python 3.9 or later and NumPy 1.24.4:

```sh
python -m pip install -r requirements.txt
python reproduce.py
python check_public_bundle.py
```

The analysis itself is entirely offline. Installing the dependency is unnecessary
when this NumPy version is already available. The exact tested Python and NumPy
versions are recorded in `validation.json` after a successful run. `reproduce.py`
exits nonzero on inconsistent target metrics or any reference-result difference
greater than 1e-12. The presence of the scripts alone is not successful
replication: check `validation.json` for `passed: true`.

## Data and scope

* `users.csv`: 196 user pseudonyms; 98 reciprocal donor components; donor
  pseudonym; target domain; repeat and writer-fallback flags; direct-CF target
  rank, HR@10, and NDCG@10. Each domain has 98 users and 49 components.
* `outcomes.csv`: 3,136 rows, consisting of 2,744 core rows (196 users, seven
  arms, two readers) and 392 Qwen layout rows (two presentations per user).
  Invalid outputs receive HR=NDCG=0 under strict-zero scoring. Empty target rank
  means no target in the valid top ten, or an invalid output; `valid`
  distinguishes these situations. It does not mean that a catalog rank is known.
* `expected_results.json`: selected statistics copied from the saved final
  continuation analysis, not recomputed benchmarks or newly chosen contrasts.
* `recomputed_results.json`: the same statistics reconstructed from the CSVs.
* `analysis_masks.csv`: the exact user masks for each reader and failure policy.
* `validation.json`: numerical comparison, metric checks, software versions, and
  checksums of the public inputs.
* `prompt_templates.json`: original generic instruction literals and a
  placeholder payload schema. The illustrative one-candidate schema represents
  a 50-candidate input; no real candidate or user text is included. This is
  documentation of the prompts, not a runnable reproduction of model serving.
* `provenance.json`: research-checkout-relative source locations and analysis
  code hashes; no private payload or user-identifier hashes.

Qwen means Qwen2.5-7B-Instruct; Mistral means
Mistral-7B-Instruct-v0.3. All summary writing used Qwen. `F` is source facts,
`N` is complete-sentence neutral text matched to M1's Qwen-tokenizer token
count, `M1` is the initial own summary, `M3` and `M4` are two
instruction-specific rewrites of that summary, `D1` is the temporally compatible
donor's initial summary, and `M1r` is the same-input repeat. The rewrite
instructions request preservation; this package does not establish that the
resulting texts preserve meaning. `C` is direct target-domain CF. There is no
fresh-cohort no-evidence reader arm. `LINE` and `PARAGRAPH` use the registered
layout intervention on source records.

The cohort has target-domain history. Evaluation is conditional ranking in a
fixed positive-injected 50-item candidate pool, not natural retrieval or
end-to-end recommendation. The study covers Industrial and Scientific and
Office Products in both directions. These files support a bounded comparison
within that design, not population-wide claims about memory.

## Registered estimands and shared masks

For user u, let h(u,a) be target HR@10 under arm a. The two primary contrasts
are reconstructed separately for each reader:

* A = mean[h(u,M1) - h(u,D1)].
* S = mean[(I[h(M1) != h(M3)] + I[h(M1) != h(M4)] +
  I[h(M3) != h(M4)]) / 3 - I[h(M1) != h(M1r)]].

S measures variability of target inclusion across these summary constructions
relative to the registered same-input repeat. A positive S does not establish
any particular semantic or internal model mechanism, and zero observed repeat
changes do not establish population determinism.

Both primary intervals use 97.5% confidence. The seven secondary contrasts
`F-M1`, `M3-M1`, `M4-M1`, `M1-N`, `F-C`, `N-C`, and `M1-C` use 95% intervals for
HR and NDCG. These secondary comparisons are not promoted to registered
primary tests. No absolute-mean confidence intervals are invented.

Three policies reproduce the frozen analysis:

1. `strict_zero`: retain all 196 users and score invalid responses as zero.
2. `common_valid`: use one shared mask requiring all six non-repeat core arms
   F/N/M1/M3/M4/D1 to be valid. S additionally requires a valid M1r. Pairwise
   valid-only masks are not substituted for this shared mask.
3. `no_writer_fallback_common_valid`: apply the same shared mask and exclude
   users when either their own or their donor's writer had any recorded
   fallback. S again requires a valid repeat.

The expected core mask counts are 196/194/192 for Qwen and 196/193/191 for
Mistral. Layout has its own two-arm common-valid mask. The script writes the
individual masks, so these counts and exclusions can be inspected directly.

## Bootstrap implementation

The interval kernel is copied verbatim from the audited frozen analysis.
It uses NumPy `default_rng(20261117)`, 10,000 bootstrap replicates, and percentile
quantiles. Within each target domain it resamples donor components with
replacement, retaining every included member of a selected component. After
common-valid or fallback exclusions a component may contribute only one member.
Each bootstrap domain estimate divides by its resampled member count; the two
domain estimates always receive equal weight. The point contrast likewise gives
each domain weight 1/2, including when masks leave different domain counts.
The generator is reset to the same seed for every contrast.

Component pseudonyms preserve the original lexicographic component order. This
is necessary to reproduce the finite seeded bootstrap draws; arbitrary new
component ordering could produce slightly different Monte Carlo quantiles.
User pseudonyms preserve input row order. The domain/recipient/component maps
permit direct inspection of the resampling units without publishing the
original identifiers. Arm means remain the original unweighted cohort means.

`zero_repeat_binomial_upper95_descriptive` is reproduced only because it is in
the original analysis. It is an independence-based descriptive bound, ignores
donor-pair dependence, and must not replace the component bootstrap or be read
as proof of equivalence.

## Validation boundary

The expected reconstruction contains 12 primary intervals, 84 secondary core
intervals, and four layout intervals. The script also recomputes HR and NDCG
from all 3,136 exported target ranks and 196 direct-CF ranks. It compares all
included statistics to the saved report at absolute tolerance 1e-12.

The public artifact does **not** independently revalidate JSON parsing, exact
request identity, full-list changes, writer fidelity, donor chronology, model
inference, or physical server receipts: the necessary private text and logs are
not included. The exported validity/fallback labels and target ranks are inputs
to this reconstruction. Synthetic positive-control and historical/SRES studies
are outside this artifact's scope. It is not evidence that the omitted checks
were performed by a public replicator.

## Anonymous distribution

Use `PUBLIC_FILES.txt` as the allowlist. `check_public_bundle.py` requires every
listed file, a passing statistical validation, and a small path/identity scan;
it then writes `manifest.json` with SHA-256 checksums. Do not package the whole
directory by wildcard. `export_private_sources.py` is a local preparation tool
and is deliberately excluded, along with any private inputs and reverse maps.
The path/identity scan is a guardrail, not a formal privacy guarantee. Public
release still requires the authors to check venue anonymity and applicable
data-sharing terms; this package supplies no new license for source data.

# SRES offline statistical and provenance revision v2

This is a retrospective, zero-model-call audit. Original frozen files are not modified. The corrected intervals do not turn reused data into an independent or newly preregistered confirmation.

## Main correction

- H1 own3 minus donor M1, target-domain-stratified 97.5% interval, HR percentage points: n=833: -0.4402 [-1.6006, +0.6803].
- H2 within the same repeat subset, summary-pair hit disagreement minus repeat hit disagreement, stratified 97.5% interval, percentage points: n=199: +1.6750 [+0.3350, +3.3501].
- The original PAP specified domain stratification and 97.5% intervals for two primary comparisons. The original runner instead used unstratified 95% intervals and did not estimate H2's direct difference. H2's matched-subset definition is an explicit retrospective clarification.
- H1 averages three own representations against one donor representation. It does not isolate user identity at a fixed representation.

## Exploratory contrasts

- Same-version M1 minus donor, stratified unadjusted 95% interval, HR percentage points: n=835: +0.0000 [-1.0778, +1.0778].
- Facts minus M1, same interval: n=834: +1.9185 [+0.5995, +3.2374].
- M1 minus M4, same interval: n=835: +1.4371 [+0.2395, +2.6347].
- Extractive minus M1, same interval: n=836: +0.5981 [-0.4785, +1.5550].

## Provenance and interpretation

- All 10/10 historical arm means are reproduced from rankings and target aliases. Independent raw-response and output-format checks are separately reported in response_validation_summary.json.
- Local reader files: 3226; new-arm subtotal: 2720; fresh baseline subtotal: 506. The earlier 2,720 figure is the new-arm subtotal, not total SRES reader records. Physical-server reconciliation remains unverified.
- Writer records are attempted-call records, not all successful model responses. M3 has 123 failures and M4 has 124 failures. The actual downstream fallback text is checked in writer_fallback_audit.json; these execution failures must not be called evidence of stable rewriting or content degradation.
- Historical hybrid source choices, including substitution after invalid new output, are exported per record. Sensitivities separate fresh-only, always-v5 baselines, common-valid, and strict-zero analyses. Missing output is not treated as observed failure.
- Current contrasts.py cannot generate the saved contrasts.json schema: the artifact contains normal-approximation SE fields while the script implements bootstrap. Numerical reconstruction of normal intervals does not recover the original script version.
- Donor graph has 2 connected components with sizes [368, 472]. The prescribed user bootstrap does not address this shared-source dependence. A component bootstrap has insufficient clusters within target domain and would not provide a valid repair.
- 157 recipients have 422 underlying donor facts that are not strictly earlier than the recipient target. This is an eligibility mismatch, not proof those facts are all included in the summary. The time-eligible subset sensitivity is exploratory.
- Same-text hit disagreements in the matched H2 subset: 0/199. When zero, the one-sided exact 95% binomial upper bound is 0.014941187058895244; this is an iid Bernoulli reference, not proof that all reader randomness is absent.
- M4 is one profile-instruction rewrite. No human labels or validated pure-style manipulation are introduced here.

## Remaining limits

No independent cohort, no model calls, no human factuality labels, no causal mechanism identification, no physical server-log reconciliation, and no valid donor-component population interval are added by this audit. All exploratory contrast intervals remain unadjusted and must not be presented as members of the original two-test primary family.

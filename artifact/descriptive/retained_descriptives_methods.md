# Trace for retained-output descriptive calculations

These analyses implement the `Offline calculation specification` fixed in
`CHANGE_PLAN.md`. They add no users, arms, model calls, embeddings, tokenizer
calls, significance tests, bootstrap intervals, or meaning-preservation labels.
Existing primary statistics are not rerun or changed.

| Input | Calculation | Output |
|---|---|---|
| Retained `source_texts.json`; donor mapping in prepared cohort | For F/N/M1/M3/M4/D1, `len(text.split())` and `len(text)` | `text_lengths_per_user.csv`, `text_lengths_summary.json` |
| Own M1 and reciprocal donor M1; existing anonymous component map | Unicode casefold, regex `\w+`, word-count vectors and cosine; each of 98 pairs once | `own_donor_lexical_pairs.csv`, `own_donor_lexical_summary.json` |
| Two retained record directories, core only; saved CF top ten | Valid-output intersection/10 and Jaccard, arm-valid and shared-valid masks | `cf_list_per_user.csv`, `cf_list_summary.json` |
| Core `valid` flags | Valid/invalid counts by reader and arm | `reader_invalid_counts.csv` |
| Planned individual illustration | Omitted after privacy/publication approval rejection | No case file is part of the public output allowlist |
| Every used source file and selected core record | SHA-256; private core filenames omitted, content hashes sorted | `retained_descriptives_manifest.json` |

Lengths describe the **actual input strings**, including registered fallbacks;
they do not describe only successful writer outputs. Characters are Unicode
codepoints, not bytes or grapheme clusters. Whitespace word counts are not model
tokens. The summary reports min, median, max, arithmetic mean, population SD,
and additional Q1/Q3 for traceability. Linear quantiles use position `(n-1)p`
in the sorted values. No length matching or length adjustment is introduced.
M1 and D1 have identical marginal length distributions because the donor
assignment permutes the cohort's M1 strings; this is checked explicitly.

Lexical tokens include Unicode letters/digits/underscores as defined by Python
`re` and use no stopword removal, stemming, TF-IDF weighting, or sentence model.
Cosine is the count-vector dot product divided by the two L2 norms. All texts
must have nonzero norms. Exact equality is byte-independent Python string
equality before casefolding. Similarity is computed once per reciprocal donor
component, not 196 times as if owner/donor directions were independent.
The result is a lexical description, not semantic/factual similarity and not
evidence that a rewrite preserves a user's preferences.

For list statistics, the intersection is the number of aliases shared by the
retained reader top ten and that user's CF top ten. Because both valid lists
contain ten unique aliases, Jaccard is `intersection / (20-intersection)`.
`arm_valid` uses each arm's own valid outputs. `common_valid` requires validity
in all six non-repeat arms F/N/M1/M3/M4/D1 and additionally in the arm being
summarized; the extra condition matters in principle for M1r. This preserves
the prior shared-mask definition. Invalid output rows have empty overlap,
Jaccard, and target-rank cells; they are never replaced by CF. An absent target
in a valid top ten is also represented by empty target rank, distinguishable
through `valid`. No full fifty-item output ranking is inferred.

The script checks validity and valid target ranks against the existing public
outcomes artifact. Anonymous identifiers follow its existing mapping; no
reverse mapping is written. The selected illustration is outcome-selected and
cannot establish prevalence, representativeness, factuality, or mechanism.
Any shortened or redacted text must be identified as an excerpt, and private
review material must not be packaged in the public artifact.

Hashes attest to the retained inputs used for this arithmetic, not to the truth
of their raw text or the reproducibility of private serving. The original
validity decisions, CF outputs, and source strings remain inputs. Package
release must exclude private raw records and any identifier reverse map.

## Privacy review and omitted case

Automatic approval review rejected the attempted insertion of exact user-derived purchase-history excerpts and outcome-selected rankings into the manuscript, citing unapproved privacy/publication exposure outside the explicitly approved artifact scope. The accepted alternative is aggregate-only text: this revision omits the case rather than fabricating a substitute. The retained descriptive script no longer selects, writes, or publishes case text or per-case alias lists. Any pre-existing `selected_case*.json` files and private temporary review material are excluded from the public package. This restriction does not affect the reported aggregate calculations.

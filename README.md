# CDR Audit — Anonymous Artifact

Anonymous artifact for the submission **"User Specificity and Rewrite
Sensitivity of Source Summaries in Cross-Domain Reranking."**

The repository has three parts: the project data and reproduction code, the
manuscript source in `paper/`, and the research workflow in `workflow/`.

## Layout

| Path | Purpose |
| --- | --- |
| `paper/` | Manuscript source: `main.tex`, `supplementary.tex`, bibliography, AAAI style files, figures, docs, provenance, and build/check scripts |
| `workflow/` | Research pipeline code and frozen run protocols; context only, not required for reproduction (see `workflow/EXCLUSIONS.md`) |
| `artifact/fresh196/` | Frozen outcomes-only package for the 196 held-out users |
| `artifact/descriptive/` | Descriptive checks: input lengths, donor lexical overlap, invalid-output counts, and CF-list overlap |
| `artifact/` | Historical 840-user package: per-user metrics, matched-donor components, revision contrasts, and the candidate-order module |
| `evidence/` | Retained aggregate results and execution summaries |
| `THIRD_PARTY_NOTICES.txt` | Data and third-party licensing boundaries |

## Manuscript

```sh
cd paper
bash build.sh      # build/main.pdf and build/supplementary.pdf
make check         # offline dependencies, citations, hashes, aggregates
make package       # dist/cdr-manuscript.zip for Overleaf
```

The main text is 7 pages, 8 pages including references; the supplement is 5
pages. Target: Second Workshop on New Frontiers in Information Retrieval
(FrontierIR), AAAI 2027, which allows 4–7 main-text pages excluding references
and appendices. See `paper/docs/SUBMISSION.md` for the pagination check.

## Research workflow

`workflow/` publishes the execution and analysis code, frozen run protocols,
and aggregate audit records behind the frozen outcomes. It is built on the
InteRecAgent baseline from `microsoft/RecAI` (MIT); the upstream checkout is not
vendored. Artifact reproduction does not depend on this directory.

Raw interactions and reviews, user and item identifiers, candidate and ranking
tables, prompts, responses, service logs, embeddings, and model weights are
withheld. Local paths, institutional endpoints, internal addresses, and item
IDs are redacted; see `workflow/EXCLUSIONS.md` and `workflow/README.md`.

## Project data and reproduction

All scripts are offline: no model calls, no network access, no GPU.

```sh
cd artifact/fresh196
python3 -m pip install -r requirements.txt   # NumPy 1.24.4
python3 reproduce.py
python3 check_public_bundle.py
```

```sh
cd artifact/descriptive
python3 reproduce_descriptive_summaries.py
```

```sh
cd artifact
python3 reproduce.py --verify --output reproduced_results.json
python3 reproduce_order.py --verify --output reproduced_order_results.json
```

A successful run writes `validation.json` / `recomputed_results.json` and exits
zero; any mismatch beyond 1e-12 exits nonzero. The presence of scripts alone is
not replication—check the recorded `passed` flags.

## Data scope

The packages contain pseudonymous identifiers and generic instruction templates
only. Raw Amazon interactions and reviews, source histories, item identifiers,
full candidate rankings, personalized prompts, model responses, service logs,
model weights, and the identifier reverse map are not included. Statistical
reconstruction does not regenerate inference or independently reconcile the
historical physical-call logs; see `artifact/fresh196/README.md` and
`artifact/README.txt` for the exact limits.

## Privacy and ethics

Pseudonymization and data minimization are not a formal privacy guarantee:
domain membership and outcome patterns remain visible. Use of the underlying
Amazon Reviews 2023 data is subject to its own terms and licenses. The study
involves public interaction records, not human-subject recruitment.

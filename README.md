# CDR Audit — Anonymous Data and Code

Anonymous artifact for the submission **"User Specificity and Rewrite
Sensitivity of Source Summaries in Cross-Domain Reranking."**

This repository contains only the experiment data and the offline reproduction
code. It does not include the manuscript source, paper figures, bibliography, or
the manuscript build files.

## Contents

| Path | Purpose |
| --- | --- |
| `artifact/fresh196/` | Frozen outcomes-only package for the 196 held-out users: pseudonymous users, per-arm outcomes, analysis masks, expected/recomputed statistics, generic prompt templates, and validation records |
| `artifact/descriptive/` | Descriptive checks for the held-out study: input lengths, donor lexical overlap, invalid-output counts, and CF-list overlap |
| `artifact/` | Historical 840-user package: per-user metrics, matched-donor components, revision contrasts, and the candidate-order module |
| `evidence/` | Retained aggregate results and execution summaries for the fresh study and historical contrasts |
| `THIRD_PARTY_NOTICES.txt` | Data and third-party licensing boundaries |

## Reproduce the statistics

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

Python 3.10+ is recommended. A successful run writes `validation.json` /
`recomputed_results.json` and exits zero; any mismatch beyond 1e-12 exits
nonzero. The presence of scripts alone is not replication—check the recorded
`passed` flags.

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

## Third-party assets

Model weights for Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3 are not
bundled. See `THIRD_PARTY_NOTICES.txt` for data and licensing boundaries.

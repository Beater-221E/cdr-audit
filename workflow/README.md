# Research workflow (code and frozen protocols)

This directory contains the experiment pipeline that produced the frozen
outcomes in `../artifact/`. It is **not required** to reproduce the paper's
statistical results; `artifact/` and `paper/` remain self-contained and offline.

The pipeline is published for methodological transparency: what was executed,
under which frozen protocols, and how outcomes were aggregated.

## Layout

| Path | Purpose |
| --- | --- |
| `scripts/` | Preparation, execution, analysis, and audit scripts (~285 files) |
| `integrations/interecagent/` | Adaptation layer around the upstream InteRecAgent baseline (~97 files) |
| `personal_rec/` | Experimental package: CF priors, constrained decoding, choice probes, attention steering |
| `configs/` | Frozen protocol and plan JSON |
| `runs/` | Per-run protocol, freeze, gate, and manifest metadata (evidence payloads excluded) |
| `reports/` | Selected aggregate analyses, integrity checks, and audits (raw tables excluded) |
| `DATASETS.md` | Dataset sources, download commands, preprocessing rules, and model assets |

## Upstream baseline

The implementation was built on **InteRecAgent** from
[microsoft/RecAI](https://github.com/microsoft/RecAI), commit
`0959ecb05b0794748426e73e6efc1b6b35ec433d` (MIT). The upstream checkout is not
vendored here; fetch that commit and place it at `third_party/RecAI/InteRecAgent`
to satisfy imports used by `integrations/interecagent/`.

Upstream paper: *Recommender AI Agent: Integrating Large Language Models for
Interactive Recommendations*, ACM TOIS 43(4):96, 2025,
[doi:10.1145/3731446](https://doi.org/10.1145/3731446).

Dataset acquisition and preprocessing are documented in `DATASETS.md`; no raw
data or model weights are bundled.

## Redactions applied for anonymous release

| Placeholder | Meaning |
| --- | --- |
| `$PROJECT_HOME` | Local absolute project path |
| `$LLM_ENDPOINT` | Institutional model-serving endpoint |
| `<ITEM_ID>` | Catalog item identifier |
| `127.0.0.1` | Local model server address (internal pod IP replaced) |

No item identifiers, user identifiers, raw interactions, reviews, prompts,
model responses, service logs, embeddings, or model weights are included.

## Environment

Python 3.9 with NumPy 1.24.4 for the offline analyses; the execution stages
additionally require GPUs and the pinned serving dependencies listed in
`integrations/interecagent/requirements-*.txt`. No credentials are included.

## Boundaries

`EXCLUSIONS.md` records what was deliberately withheld and why. The paper's
claims are supported by `../paper/` and `../artifact/`; this code is context,
not a substitute for the retained-evidence checks.

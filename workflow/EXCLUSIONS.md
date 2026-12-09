# Exclusions and data-scope boundary

This repository publishes **code, frozen protocols, and aggregate evidence**.
It does not publish execution payloads or identifiable data. Excluded material
remains only on the research server and is not part of any public release.

## Excluded from this release

| Category | Examples | Reason |
| --- | --- | --- |
| Raw interactions and reviews | Amazon Reviews 2023 records, source histories, review text | Dataset terms; user identifiability |
| Original identifiers | Amazon user IDs, ASINs, artifact-local ID reverse maps | Anonymity; non-redistributable identifiers |
| Candidate and ranking tables | Full candidate pools, per-user rankings, score tables | Identifiability plus volume (hundreds of MB) |
| Prompts and model I/O | Personalized prompts, requests, raw responses, payload manifests | Anonymity; not redistributable |
| Execution logs | Service logs, call ledgers with paths, GPU pod logs, `*.log` | Infrastructure disclosure |
| Embeddings and weights | `*.npz`, encoder caches, model checkpoints | Volume; licensing |
| Per-user and per-item tables | `per_user.csv`, `candidate_table.csv`, `similarity_table.csv`, `train_events.json` | Identifiability; size |
| Environment and vendor trees | `.venvs/`, `.vendor/`, `.tools/`, `.cache/`, `third_party/` | Volume; upstream has its own distribution |
| Notebook and build intermediates | `__pycache__`, LaTeX build outputs, HTML renderings | Noise |

## Redactions applied to included material

- Local absolute paths → `$PROJECT_HOME` / `$HOME_FS`
- Institutional model endpoint → `$LLM_ENDPOINT`
- Internal pod addresses → `127.0.0.1`
- Catalog item identifiers (927 occurrences, 3 files) → `<ITEM_ID>`

## What remains verifiable

The retained-evidence chain is in `../artifact/` and `../evidence/`; the
manuscript's claims and their limits are stated in `../paper/docs/CLAIMS.md`.
Including execution code does not reconstruct inference: the frozen protocols
here describe what was run, not what the models returned.

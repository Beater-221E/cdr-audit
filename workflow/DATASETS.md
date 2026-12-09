# Datasets and model assets

This directory ships **code and download instructions only**. No raw
interactions, reviews, metadata, prompts, or model weights are included.

## Amazon Reviews 2023

- Official project: https://amazon-reviews-2023.github.io/
- Raw file root used by the downloader:
  `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw`
- Per-domain files: `review_categories/{Domain}.jsonl.gz` and
  `meta_categories/meta_{Domain}.jsonl.gz`

Domains:

| Role | Domains |
| --- | --- |
| Primary cross-domain experiment | `Office_Products` → `Industrial_and_Scientific` |
| Horizontal replication | `CDs_and_Vinyl` ↔ `Video_Games` |

Download is driven by the frozen plan in
`scripts/prepare_memory_horizontal_domain_v1.py`, which records exact URLs,
resumes interrupted downloads, and verifies completion receipts:

```sh
python3 scripts/prepare_memory_horizontal_domain_v1.py freeze     # write the URL manifest
python3 scripts/prepare_memory_horizontal_domain_v1.py download   # fetch *.jsonl.gz with resume
python3 scripts/prepare_memory_horizontal_domain_v1.py preprocess
python3 scripts/prepare_memory_horizontal_domain_v1.py prepare
```

Raw files land under `data/memory_horizontal_v1/amazon23/` relative to the
project root that contains this workflow directory. Adjust the plan output
path if you place the data elsewhere. The primary-pair scripts expect the same
files under `data/`; place them according to the path recorded in their frozen
protocols.

Preprocessing, as frozen in the protocols:

- rating threshold 4.0, iterative 5-core (`min_uc=5`, `min_sc=5`),
  `min_history=2`
- timestamps converted from milliseconds to seconds
- metadata normalized to title, categories, brand/store; items missing
  metadata removed after the 5-core pass
- item text fields `title`, `description`, truncated at 512 characters
- leave-one-out split drops users with fewer than `min_history + 2 = 4` events;
  split labels are not used for CF cutoff or event selection

Dataset use is subject to the Amazon Reviews 2023 terms; the data is **not
redistributed** here.

## Encoder

- `thenlper/gte-base`, fetched through Hugging Face via
  `integrations/interecagent/download_gte.py` (downloads into
  `$PROJECT_HOME/.cache/interecagent-hf`, does not construct or run a model).

## Local generators and rerankers

| Role | Model |
| --- | --- |
| Summary writer, primary reader | `Qwen2.5-7B-Instruct` |
| Replication reader | `Mistral-7B-Instruct-v0.3` |

Both are public Hugging Face models. They were served locally behind a fixed
user-to-replica assignment; no weights, service configuration, or personalized
payloads are included.

## Not included

Raw `*.jsonl.gz`, item metadata, user histories, candidate pools, full
rankings, prompts, model responses, embeddings, and weights. See
`EXCLUSIONS.md`.

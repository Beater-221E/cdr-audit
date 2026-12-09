#!/usr/bin/env python3
"""Download a pinned public model snapshot into this experiment's workspace."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path,
                        default=Path("data/models/Qwen2.5-0.5B-Instruct"))
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    destination = args.output.expanduser().resolve()
    workspace = Path(__file__).resolve().parents[1]
    if not destination.is_relative_to(workspace):
        raise ValueError(f"--output must remain inside {workspace}")
    info = HfApi().model_info(args.model_id, revision=args.revision, token=False)
    if not info.sha:
        raise RuntimeError("Public repository did not expose a commit SHA")
    snapshot_download(
        repo_id=args.model_id, revision=info.sha, local_dir=str(destination),
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken",
                        "*.jinja", "LICENSE", "README.md"],
    )
    manifest = {
        "model_id": args.model_id, "requested_revision": args.revision,
        "resolved_commit": info.sha,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "destination": str(destination), "public_anonymous_download": True,
    }
    (destination / "personal_rec_download.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

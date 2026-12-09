#!/usr/bin/env python3
"""Download the public GTE files into ST 2.2.2's cache; never construct a model."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=None, help="Optional exact HF revision; resolved commit is recorded")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/interecagent_reproduction/gte_download.json")
    args = parser.parse_args()
    hf_home = ROOT / ".cache/interecagent-hf"
    st_home = hf_home / "sentence_transformers"
    st_home.mkdir(parents=True, exist_ok=True)
    os.environ.update(HF_HOME=str(hf_home), SENTENCE_TRANSFORMERS_HOME=str(st_home),
                      HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DOWNLOAD_TIMEOUT="120",
                      CUDA_VISIBLE_DEVICES="")
    report = {"schema": "interecagent-gte-download-v1", "repo_id": "thenlper/gte-base",
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope": "Download/cache files only; no model construction or inference",
              "model_instances_created": 0, "inference_calls": 0,
              "HF_HOME": str(hf_home), "SENTENCE_TRANSFORMERS_HOME": str(st_home)}
    try:
        from huggingface_hub import HfApi
        from sentence_transformers.util import snapshot_download
        info = HfApi().model_info(report["repo_id"], revision=args.revision,
                                 files_metadata=True, token=False, timeout=30)
        report["revision"] = info.sha
        names = {item.rfilename for item in info.siblings}
        weight = "model.safetensors" if "model.safetensors" in names else "pytorch_model.bin"
        assert weight in names, "No supported single-file PyTorch checkpoint"
        keep = {name for name in names if name.endswith((".json", ".txt", ".model"))}
        keep.add(weight)
        assert {"modules.json", "config.json"}.issubset(keep)
        assert {"tokenizer.json", "vocab.txt"}.intersection(keep)
        ignore = sorted(names - keep)
        report["selected_weight"] = weight
        report["ignored_files"] = ignore
        destination = Path(snapshot_download(
            report["repo_id"], revision=info.sha, cache_dir=str(st_home),
            ignore_files=ignore, use_auth_token=False))
        report["local_path"] = str(destination)
        report["files"] = []
        remote_by_name = {item.rfilename: item for item in info.siblings}
        for name in sorted(keep):
            path = destination / name
            assert path.is_file(), "Missing downloaded file: " + name
            digest = sha256(path)
            remote_lfs = getattr(remote_by_name[name], "lfs", None)
            expected = remote_lfs.get("sha256") if isinstance(remote_lfs, dict) else getattr(remote_lfs, "sha256", None)
            if expected:
                assert digest == expected, "Remote LFS SHA256 mismatch: " + name
            report["files"].append({"name": name, "bytes": path.stat().st_size,
                                    "sha256": digest, "remote_lfs_sha256": expected})
        report["total_bytes"] = sum(item["bytes"] for item in report["files"])
        report["modules"] = json.loads((destination / "modules.json").read_text())
        report["status"] = "downloaded"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc(limit=10))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report.get(key) for key in
                      ["status", "revision", "local_path", "total_bytes", "error"]}))
    return 0 if report["status"] == "downloaded" else 1


if __name__ == "__main__":
    raise SystemExit(main())

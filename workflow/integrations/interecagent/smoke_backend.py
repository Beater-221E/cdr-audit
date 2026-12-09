#!/usr/bin/env python3
"""Real official UniRec checkpoint, synthetic requests, CPU only; no quality metrics."""
import argparse
import contextlib
import datetime
import hashlib
import importlib.metadata
import inspect
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import traceback
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_packages(path):
    normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    installed = {normalize(d.metadata["Name"]): d.version
                 for d in importlib.metadata.distributions()}
    expected = dict(line.split("==", 1) for line in path.read_text().splitlines()
                    if line and not line.startswith("#"))
    expected = {normalize(k): v for k, v in expected.items()}
    changes = {k: {"expected": v, "actual": installed.get(k)}
               for k, v in expected.items() if installed.get(k) != v}
    return {"core_lock_sha256": sha256(path), "core_package_count": len(expected),
            "core_changes": changes, "installed_package_count": len(installed),
            "added_packages": {k: v for k, v in sorted(installed.items()) if k not in expected}}


def evaluate(args, report):
    import numpy as np
    import torch
    from unirec.utils import general

    report["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                          "numpy": np.__version__, "unirec": importlib.metadata.version("unirec"),
                          "compiled_cuda": torch.version.cuda}
    assert sys.version_info[:2] == (3, 9), "Expected isolated upstream Python 3.9"
    assert torch.__version__ == "1.13.1+cpu" and torch.version.cuda is None
    report["dependencies"] = audit_packages(args.core_lock)
    assert not report["dependencies"]["core_changes"], "Verified core dependency changed"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    report["checkpoint"] = {"path": str(args.checkpoint), "bytes": args.checkpoint.stat().st_size,
                            "sha256": sha256(args.checkpoint)}
    loader = Path(inspect.getfile(general)).resolve()
    report["loader"] = {"call": "unirec.utils.general.load_model_freely(checkpoint, 'cpu')",
                        "path": str(loader), "sha256": sha256(loader)}
    start = time.perf_counter()
    model, config = general.load_model_freely(str(args.checkpoint), "cpu")
    report["load_seconds"] = time.perf_counter() - start
    model = model.to("cpu").eval()
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert type(model).__name__ == "SASRec", "Checkpoint is not SASRec"
    report["model_class"] = type(model).__module__ + "." + type(model).__name__
    report["model_config"] = config
    report["parameter_count"] = sum(p.numel() for p in model.parameters())
    report["embedding_tables"] = [
        {"name": name, "rows": m.num_embeddings, "dimension": m.embedding_dim, "padding_idx": m.padding_idx}
        for name, m in model.named_modules() if isinstance(m, torch.nn.Embedding)]
    # Upstream uses strict=False; verify that no checkpoint tensors were silently omitted.
    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    incompatible = model.load_state_dict(checkpoint["state_dict"], strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    report["state_dict"] = {"strict_load_passed": True, "tensor_count": len(checkpoint["state_dict"]),
                            "missing_keys": list(incompatible.missing_keys),
                            "unexpected_keys": list(incompatible.unexpected_keys)}
    del checkpoint
    n_items = int(config["n_items"])
    assert n_items >= 12
    history, alternate_history, candidates = [1, 2, 3], [1, 2, 4], list(range(5, 12))
    assert all(0 < x < n_items for x in history + alternate_history + candidates)
    assert any(t["rows"] == n_items for t in report["embedding_tables"])
    report["id_audit"] = {"vocabulary_size_including_padding": n_items, "padding_id_excluded": 0,
                          "history_ids": history, "alternate_history_ids": alternate_history,
                          "candidate_ids": candidates,
                          "note": "Arbitrary non-padding vocabulary IDs, not real users or held-out targets"}

    def predict(sequence):
        values = {"item_seq": torch.tensor([sequence], dtype=torch.long),
                  "item_seq_len": torch.tensor([len(sequence)], dtype=torch.int),
                  "item_id": torch.tensor(candidates, dtype=torch.long)}
        with torch.inference_mode():
            result = model.predict(values)
        if isinstance(result, torch.Tensor):
            result = result.detach().cpu().numpy()
        scores = np.asarray(result)
        assert scores.size == len(candidates), (scores.shape, len(candidates))
        assert np.isfinite(scores).all(), "Non-finite backend scores"
        return scores.reshape(-1), list(scores.shape)

    start = time.perf_counter()
    scores, shape = predict(history)
    repeat, _ = predict(history)
    alternate, _ = predict(alternate_history)
    report["prediction_seconds_three_calls"] = time.perf_counter() - start
    report["prediction"] = {
        "output_shape": shape, "raw_scores": scores.tolist(), "repeat_raw_scores": repeat.tolist(),
        "alternate_history_raw_scores": alternate.tolist(),
        "ranked_candidate_ids": [candidates[i] for i in np.argsort(-scores, kind="stable")],
        "all_finite": True, "exact_repeat_equal": bool(np.array_equal(scores, repeat)),
        "max_repeat_absolute_difference": float(np.abs(scores - repeat).max()),
        "max_alternate_history_absolute_difference": float(np.abs(scores - alternate).max()),
        "candidate_score_range": float(np.ptp(scores)), "predict_calls": 3}
    assert np.array_equal(scores, repeat), "Repeated CPU evaluation is not exactly deterministic"
    assert np.ptp(scores) > 0, "All candidate scores are identical"
    assert report["network_attempts"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT /
                        "third_party/artifacts/interecagent/resources/beauty_product/SASRec-SASRec.pth")
    parser.add_argument("--core-lock", type=Path, default=ROOT /
                        "integrations/interecagent/requirements-cpu-contracts.lock.txt")
    parser.add_argument("--output", type=Path, default=ROOT /
                        "reports/interecagent_reproduction/backend_smoke.json")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.checkpoint, args.core_lock = args.checkpoint.resolve(), args.core_lock.resolve()
    if args.threads < 1:
        parser.error("--threads must be positive")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    report = {"schema": "interecagent-real-backend-smoke-v1",
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope": "Real official checkpoint, synthetic CPU scoring requests; no recommendation-quality evaluation",
              "synthetic_requests": True, "real_checkpoint": True, "device": "cpu",
              "recommendation_metrics": None, "llm_calls": 0, "network_attempts": 0}
    captured = io.StringIO()

    def deny_network(*unused, **kwargs):
        report["network_attempts"] += 1
        raise RuntimeError("Network disabled during backend smoke")

    try:
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured), \
                mock.patch.object(socket.socket, "connect", deny_network), \
                mock.patch.object(socket.socket, "connect_ex", deny_network), \
                mock.patch.object(socket, "create_connection", deny_network):
            evaluate(args, report)
        report.update(status="passed", backend_ready_for_cpu_scoring=True)
    except Exception as exc:
        report.update(status="missing_dependencies" if isinstance(exc, ModuleNotFoundError) else "failed",
                      backend_ready_for_cpu_scoring=False, error_type=type(exc).__name__,
                      error=str(exc), traceback=traceback.format_exc(limit=12))
    report["captured_output"] = captured.getvalue()[-16000:]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "backend_ready_for_cpu_scoring": report["backend_ready_for_cpu_scoring"],
                      "output": str(args.output.resolve()), "error": report.get("error")}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

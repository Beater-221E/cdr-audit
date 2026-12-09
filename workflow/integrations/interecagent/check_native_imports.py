#!/usr/bin/env python3
"""Compile/import actual upstream tool classes, without constructing any model."""
import argparse
import compileall
import contextlib
import datetime
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import socket
import sys
import traceback
from unittest import mock

from smoke_backend import audit_packages, sha256

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/interecagent_reproduction/native_import_smoke.json")
    args = parser.parse_args()
    vendor = ROOT / "third_party/RecAI/InteRecAgent"
    sys.path.insert(0, str(vendor))
    sys.pycache_prefix = str(ROOT / ".cache/interecagent-native-pycache")
    os.environ.update(DOMAIN="beauty_product", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    report = {"schema": "interecagent-native-tool-import-smoke-v1",
              "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope": "Actual six tool classes: compile/import only; no gallery/model construction or LLM",
              "checks": [], "model_instances_created": 0, "llm_calls": 0, "network_attempts": 0,
              "compiled_bytecode_root": sys.pycache_prefix}
    modules = [("buffer_store", "llm4crs.utils", "FuncToolWrapper"),
               ("lookup", "llm4crs.query", "QueryTool"),
               ("hard_filter", "llm4crs.retrieval", "SQLSearchTool"),
               ("soft_filter", "llm4crs.retrieval", "SimilarItemTool"),
               ("ranking", "llm4crs.ranking", "RecModelTool"),
               ("mapping", "llm4crs.mapper", "MapTool")]
    captured = io.StringIO()

    def deny(*args, **kwargs):
        report["network_attempts"] += 1
        raise RuntimeError("Network disabled for native tool import smoke")

    try:
        report["dependencies"] = audit_packages(ROOT / "integrations/interecagent/requirements-backend.lock.txt")
        assert not report["dependencies"]["core_changes"], "Previously verified package versions changed"
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured), \
                mock.patch.object(socket.socket, "connect", deny), \
                mock.patch.object(socket.socket, "connect_ex", deny), \
                mock.patch.object(socket, "create_connection", deny):
            for name, module_name, class_name in modules:
                entry = {"tool": name, "module": module_name, "class": class_name}
                try:
                    cls = getattr(importlib.import_module(module_name), class_name)
                    source = Path(inspect.getfile(cls)).resolve()
                    source.relative_to(vendor.resolve())
                    assert compileall.compile_file(str(source), force=True, quiet=1)
                    entry.update(status="passed", source=str(source), source_sha256=sha256(source))
                except Exception as exc:
                    entry.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                                 missing_module=getattr(exc, "name", None),
                                 traceback=traceback.format_exc(limit=8))
                report["checks"].append(entry)
        report["status"] = "passed" if all(c["status"] == "passed" for c in report["checks"]) and not report["network_attempts"] else "failed"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc(limit=8))
    report["passed_count"] = sum(c["status"] == "passed" for c in report["checks"])
    report["test_count"] = len(report["checks"])
    report["captured_output"] = captured.getvalue()[-12000:]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "passed_count": report["passed_count"],
                      "test_count": report["test_count"], "checks": report["checks"],
                      "added_packages": report.get("dependencies", {}).get("added_packages"),
                      "output": str(args.output)}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Archive only allowlisted generated files; restore without overwriting files."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CACHES = ["personal_rec/__pycache__", "scripts/__pycache__",
          "scripts/frozen/__pycache__", "tests/__pycache__",
          "reports/memory_boundary_v6/__pycache__"]
BUILD_FILES = [f"paper/main.{ext}" for ext in ("aux", "bbl", "blg", "log", "out")]
BUILD_FILES += [f"paper/local_v7_v8/main.{ext}" for ext in ("aux", "log", "out")]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_path(relative):
    path = ROOT / relative
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Path outside workspace: {relative}")
    return path


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def protected():
    paths = {ROOT / p for p in ("README.md", "pyproject.toml", "requirements.txt")}
    for directory, patterns in (("scripts", ("*.py", "*.sh")),
                                ("personal_rec", ("*.py",)),
                                ("tests", ("*.py",)),
                                ("configs", ("*.json",)),
                                ("paper", ("*.tex", "*.bib", "*.pdf"))):
        for pattern in patterns:
            paths.update((ROOT / directory).rglob(pattern))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)
            if p.is_file() and not p.is_symlink()}


def archive(relative):
    destination = safe_path(relative)
    if destination.exists():
        raise FileExistsError(f"Archive already exists: {destination}")
    candidates = [safe_path(p) for p in BUILD_FILES if safe_path(p).is_file()]
    for name in CACHES:
        folder = safe_path(name)
        if folder.exists():
            candidates.extend(p for p in folder.rglob("*") if p.is_file())
    candidates = sorted(set(candidates))
    if any(p.is_symlink() for p in candidates):
        raise ValueError("Refusing symlink in generated-file allowlist")
    rows = [{"source": str(p.relative_to(ROOT)), "bytes": p.stat().st_size,
             "sha256": digest(p), "state": "planned"} for p in candidates]
    before = protected()
    destination.mkdir(parents=True)
    manifest_path = destination / "manifest.json"
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Python caches and LaTeX intermediate files only",
                "workspace_root_at_archive": str(ROOT), "status": "planned",
                "files": rows, "protected_sha256_before": before}
    write_json(manifest_path, manifest)
    for row in rows:
        source = safe_path(row["source"])
        target = destination / "files" / row["source"]
        if digest(source) != row["sha256"]:
            raise RuntimeError(f"File changed during archive: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        row["state"] = "archived"
        write_json(manifest_path, manifest)
    for name in CACHES:
        folder = safe_path(name)
        if folder.exists():
            for p in sorted(folder.rglob("*"), key=lambda x: len(x.parts), reverse=True):
                if p.is_dir() and not any(p.iterdir()):
                    p.rmdir()
            if not any(folder.iterdir()):
                folder.rmdir()
    after = protected()
    manifest["protected_files_unchanged"] = all(after.get(p) == sha for p, sha in before.items())
    manifest["new_protected_paths_during_cleanup"] = sorted(set(after) - set(before))
    manifest["archived_files_verified"] = all(
        digest(destination / "files" / row["source"]) == row["sha256"] for row in rows)
    manifest["status"] = "complete" if manifest["protected_files_unchanged"] and manifest["archived_files_verified"] else "verification_failed"
    manifest["total_bytes"] = sum(r["bytes"] for r in rows)
    manifest["restore_command"] = f"python scripts/organize_workspace.py restore --manifest {manifest_path.relative_to(ROOT)}"
    write_json(manifest_path, manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "total_bytes", "protected_files_unchanged", "archived_files_verified", "restore_command")}, indent=2))
    print(f"Archived {len(rows)} files; verified {len(before)} protected files.")
    if manifest["status"] != "complete":
        raise RuntimeError("Cleanup integrity verification failed")


def restore(relative, check_only):
    manifest_path = safe_path(relative)
    obj = json.loads(manifest_path.read_text())
    pending = []
    for row in obj["files"]:
        if row["state"] not in ("archived", "restored"):
            continue
        source = manifest_path.parent / "files" / row["source"]
        target = safe_path(row["source"])
        if target.exists():
            if not target.is_file() or digest(target) != row["sha256"]:
                raise FileExistsError(f"Restore would overwrite changed file: {target}")
            continue
        if not source.is_file() or digest(source) != row["sha256"]:
            raise RuntimeError(f"Archive missing or modified: {source}")
        pending.append((row, source, target))
    if not check_only:
        for row, source, target in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            row["state"] = "restored"
            write_json(manifest_path, obj)
        obj["status"] = "restored"
        write_json(manifest_path, obj)
    print(json.dumps({"check_only": check_only, "restore_candidates": len(pending),
                      "conflicts": 0, "status": "validated" if check_only else "restored"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    ap = subs.add_parser("archive")
    ap.add_argument("--output", required=True)
    rp = subs.add_parser("restore")
    rp.add_argument("--manifest", required=True)
    rp.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.action == "archive":
        archive(args.output)
    else:
        restore(args.manifest, args.check_only)

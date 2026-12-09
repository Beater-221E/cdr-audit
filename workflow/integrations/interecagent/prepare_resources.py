#!/usr/bin/env python3
"""Safely unpack the publisher-linked InteRecAgent resource archive.

No inference or executable checkpoint loading occurs here. Existing files must
match the archive; this script never overwrites different contents.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SHA256 = "3b640d44458674bbde19c51949cf8141d9ec3bcd223410bcd29eecef22f45863"
DOMAINS = ("beauty_product", "game", "movie")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT / "third_party/artifacts/interecagent/all_resources.zip")
    p.add_argument("--domain", choices=DOMAINS + ("all",), default="beauty_product")
    p.add_argument("--link-upstream", action="store_true")
    args = p.parse_args()
    archive_sha = digest(args.archive)
    if archive_sha != EXPECTED_SHA256:
        raise ValueError("Archive differs from the locally recorded download; audit it before extraction")
    dest = ROOT / "third_party/artifacts/interecagent/resources"
    dest.mkdir(parents=True, exist_ok=True)
    selected = set(DOMAINS if args.domain == "all" else [args.domain])
    files, inventory = [], []
    with zipfile.ZipFile(args.archive) as z:
        infos = z.infolist()
        if sum(i.file_size for i in infos) > 2_000_000_000:
            raise ValueError("Unexpected unpacked size")
        seen = set()
        for info in infos:
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in info.filename or not name.parts or name.parts[0] not in DOMAINS:
                raise ValueError("Unexpected archive path: " + info.filename)
            if stat.S_ISLNK(info.external_attr >> 16) or info.filename in seen:
                raise ValueError("Symlink or duplicate archive path")
            seen.add(info.filename)
            if info.is_dir():
                continue
            inventory.append({"path": info.filename, "bytes": info.file_size, "compressed_bytes": info.compress_size})
            if name.parts[0] not in selected:
                continue
            target = dest.joinpath(*name.parts)
            if dest.resolve() not in target.resolve().parents or target.is_symlink():
                raise ValueError("Destination escapes resource directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".extracting")
            with z.open(info) as source, open(temp, "xb") as out:
                shutil.copyfileobj(source, out, 1024 * 1024)
            checksum = digest(temp)
            if target.exists():
                if digest(target) != checksum:
                    temp.unlink()
                    raise ValueError("Refusing to replace different resource: " + str(target))
                temp.unlink()
            else:
                os.replace(temp, target)
            files.append({"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size, "sha256": checksum, "zip_crc_verified": True})
    for domain in selected:
        settings = json.loads((dest / domain / "settings.json").read_text())
        for field in ("GAME_INFO_FILE", "TABLE_COL_DESC_FILE", "MODEL_CKPT_FILE", "ITEM_SIM_FILE"):
            if not (dest / domain / settings[field]).is_file():
                raise ValueError("Missing resource referenced by settings: " + field)
    link = ROOT / "third_party/RecAI/InteRecAgent/resources"
    if args.link_upstream:
        if link.is_symlink():
            if link.resolve() != dest.resolve():
                raise ValueError("Existing resources symlink points elsewhere")
        elif link.exists():
            raise ValueError("Existing upstream resources directory; refusing replacement")
        else:
            link.symlink_to(os.path.relpath(dest, link.parent), target_is_directory=True)
    report = {
        "archive_sha256": archive_sha,
        "publisher_checksum_available": False,
        "archive_source": "Official InteRecAgent README Google Drive resource link",
        "checksum_scope": "Locally recorded download identity, not a publisher-signed checksum",
        "archive_inventory": inventory,
        "selected_domains": sorted(selected),
        "extracted_files": files,
        "evaluation_requests_or_labels_in_archive": False,
        "checkpoint_execution": False,
        "upstream_resources_symlink": str(link) if args.link_upstream else None,
        "scope": "Artifact preparation and integrity only; no model or recommendation validation",
    }
    report_path = ROOT / "reports/interecagent_reproduction" / ("resources_" + args.domain + ".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(report_path), "files_extracted": len(files), "bytes": sum(f["bytes"] for f in files)}))


if __name__ == "__main__":
    main()

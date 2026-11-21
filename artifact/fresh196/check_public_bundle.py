#!/usr/bin/env python3
"""Fail closed before packing the explicit anonymous-artifact allowlist."""
import hashlib
import json
from pathlib import Path
import re


def main():
    folder = Path(__file__).resolve().parent
    names = (folder / "PUBLIC_FILES.txt").read_text().splitlines()
    assert len(names) == len(set(names)) and names
    assert "export_private_sources.py" not in names
    records = []
    for name in names:
        assert Path(name).name == name, "Only local allowlisted basenames are permitted"
        path = folder / name
        assert path.is_file(), "Missing public file: " + name
        payload = path.read_bytes()
        text = payload.decode("utf-8")
        # Patterns are assembled to avoid the scanner matching its own source.
        prohibited = ["/" + "dsmlp/", "C:" + "\\Users\\", "/" + "home/", "Bearer" + " "]
        assert not any(token in text for token in prohibited), "Private path/token marker: " + name
        assert not re.search(r"https?://(?:127\.0\.0\.1|localhost|10\.\d+\.\d+\.\d+)", text), "Private service URL: " + name
        records.append({"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
    validation = json.loads((folder / "validation.json").read_text())
    assert validation["passed"] is True
    assert validation["differences"] == []
    manifest = {
        "schema": 1, "public_files": records,
        "exclude_local_preparation_tool": "export_private_sources.py",
        "statistical_validation_passed": True,
        "privacy_boundary": "Outcome-only pseudonyms; no original identifiers, user text, or service logs are intended. This scanner is not a formal privacy guarantee.",
        "packing": "Package exactly the listed public_files plus this manifest.json; no wildcard directory inclusion.",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Public allowlist and statistical validation checked; manifest.json written.")


if __name__ == "__main__":
    main()

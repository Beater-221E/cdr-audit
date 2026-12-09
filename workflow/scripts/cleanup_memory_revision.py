#!/usr/bin/env python3
"""Remove only enumerated, reproducible build files; retain a deletion receipt."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    files = []
    for base in [project / 'scripts', project / 'paper']:
        for file in base.rglob('*'):
            if file.is_symlink() or not file.is_file():
                continue
            reason = None
            if file.suffix == '.pyc' and file.parent.name == '__pycache__':
                stem = file.name.split('.cpython-')[0]
                if (file.parent.parent / (stem + '.py')).is_file():
                    reason = 'Rebuildable Python bytecode; Python source present'
            if base.name == 'paper' and file.suffix in {'.aux', '.blg', '.fls', '.fdb_latexmk', '.toc', '.out'}:
                if (file.parent / (file.stem + '.tex')).is_file():
                    reason = 'Rebuildable TeX auxiliary file; TeX source present'
            # Retain all logs, even compiler logs, as inexpensive troubleshooting evidence.
            if reason:
                files.append({'path': str(file.relative_to(project)), 'bytes': file.stat().st_size,
                              'sha256': hashlib.sha256(file.read_bytes()).hexdigest(), 'reason': reason})
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = {'created_utc': stamp, 'applied': args.apply, 'files': files,
              'bytes': sum(f['bytes'] for f in files),
              'retained': 'All run/report data, model and encoder caches, source data, manifests, logs, PDFs, and source files'}
    if args.apply:
        target = project / 'reports/memory_revision_v1/cleanup' / (stamp + '.json')
        target.parent.mkdir(parents=True, exist_ok=True)
        # Save provenance before the first deletion and recheck each file.
        target.write_text(json.dumps(report, indent=2) + '\n')
        deleted = []
        for row in files:
            path = project / row['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise RuntimeError('File changed during cleanup: ' + row['path'])
            path.unlink()
            deleted.append(row['path'])
        report['deleted'] = deleted
        report['status'] = 'complete'
        target.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'receipt': str(target), 'files_removed': len(deleted), 'bytes': report['bytes']}))
    else:
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

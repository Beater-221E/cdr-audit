#!/usr/bin/env python3
"""Create an offline, root-entry-point Overleaf source ZIP for the manuscript."""
import hashlib
import json
import zipfile
from pathlib import Path
from check_repository import check

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent

TOP = ['main.tex', 'abstract_v2.tex', 'descriptive_results.tex',
       'supplementary.tex', 'references.bib', 'additional.bib', 'aaai2027.sty',
       'aaai2027.bst', 'latexmkrc', 'build.sh',
       'provenance/current_manuscript.json', 'provenance/template_provenance.json']


def main():
    result = check()
    if result['status'] != 'PASS':
        raise SystemExit(json.dumps(result, indent=2))
    files = [(PAPER / name, name) for name in TOP]
    for folder in ['figures', 'docs']:
        for path in (PAPER / folder).rglob('*'):
            if path.is_file():
                files.append((path, path.relative_to(PAPER).as_posix()))
    files.append((ROOT / 'THIRD_PARTY_NOTICES.txt', 'THIRD_PARTY_NOTICES.txt'))
    files = sorted(files, key=lambda item: item[1])

    dist = PAPER / 'dist'
    dist.mkdir(exist_ok=True)
    target = dist / 'cdr-manuscript.zip'
    hashes = {}
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            content = path.read_bytes()
            hashes[name] = hashlib.sha256(content).hexdigest()
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, content)
        note = ('CDR AUDIT — OVERLEAF SOURCE\n\n'
                'Import this ZIP as a new project. Select main.tex and pdfLaTeX.\n'
                'Select supplementary.tex to compile the separate supplement.\n'
                'All document dependencies are included; no shell escape or model calls.\n'
                'For a local TeX installation, run bash build.sh.\n\n'
                'This ZIP contains the manuscript only. The project repository also\n'
                'contains artifact/fresh196 and artifact/descriptive for offline\n'
                'statistical reconstruction; those data exclude source histories,\n'
                'personalized prompts, model responses, and physical logs.\n'
                'The inherited AAAI2027 style is unchanged. Target: FrontierIR, AAAI 2027.\n'
                'Full papers allow 4–7 main-text pages, excluding references and appendices.\n'
                'See docs/SUBMISSION.md for the current local pagination check.\n')
        info = zipfile.ZipInfo('README.txt', date_time=(2026, 11, 17, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, note.encode())
        hashes['README.txt'] = hashlib.sha256(note.encode()).hexdigest()
    manifest = {'zip': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'file_count': len(hashes), 'files_sha256': hashes,
                'main_documents': ['main.tex', 'supplementary.tex'],
                'compiler': 'pdfLaTeX', 'network_requests': 0,
                'scope': 'Manuscript source, figures, and provenance; project data and evidence stay in the repository.'}
    (dist / 'package_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files_sha256'}, indent=2))


if __name__ == '__main__':
    main()

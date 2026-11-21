#!/usr/bin/env python3
"""Check the manuscript and artifact bundles offline; no inference or network access."""
import hashlib
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent


def read_json(path):
    return json.loads(path.read_text())


def check():
    errors = []
    counts = {}
    paper_required = ['main.tex', 'abstract_v2.tex', 'descriptive_results.tex',
                      'supplementary.tex', 'references.bib', 'additional.bib',
                      'aaai2027.sty', 'aaai2027.bst', 'build.sh', 'latexmkrc',
                      'Makefile', 'provenance/current_manuscript.json']
    project_required = ['README.md', 'artifact/MANIFEST.json',
                        'artifact/fresh196/reproduce.py', 'artifact/fresh196/users.csv',
                        'artifact/fresh196/outcomes.csv', 'artifact/fresh196/manifest.json',
                        'artifact/descriptive/reproduce_descriptive_summaries.py',
                        'evidence/fresh_study_aggregates.json',
                        'evidence/fresh_study_audit.json']
    for name in paper_required:
        if not (PAPER / name).is_file():
            errors.append('Missing required paper file: ' + name)
    for name in project_required:
        if not (ROOT / name).is_file():
            errors.append('Missing required project file: ' + name)
    if errors:
        return {'status': 'FAIL', 'errors': errors}

    def expand(name, seen):
        if name in seen:
            errors.append('Repeated/cyclic TeX input: ' + name)
            return ''
        seen.add(name)
        path = PAPER / name
        if not path.is_file():
            errors.append('Missing TeX input: ' + name)
            return ''
        content = path.read_text()
        for child in re.findall(r'\\(?:input|include)\{([^}]+)\}', content):
            child = child if child.endswith('.tex') else child + '.tex'
            content += '\n' + expand(child, seen)
        return content

    for doc in ['main.tex', 'supplementary.tex']:
        text = expand(doc, set())
        bibkeys = set()
        for group in re.findall(r'\\bibliography\{([^}]+)\}', text):
            for name in group.split(','):
                path = PAPER / (name.strip() + '.bib')
                if not path.is_file():
                    errors.append(doc + ': missing bibliography ' + str(path.name))
                    continue
                bibkeys.update(re.findall(r'@\w+\s*\{\s*([^,\s]+)', path.read_text()))
        labels = re.findall(r'\\label\{([^}]+)\}', text)
        refs = re.findall(r'\\(?:ref|eqref|pageref)\{([^}]+)\}', text)
        for label in sorted(set(refs) - set(labels)):
            errors.append(doc + ': undefined label ' + label)
        if len(labels) != len(set(labels)):
            errors.append(doc + ': duplicate labels')
        cited = set()
        for group in re.findall(r'\\cite\w*\*?(?:\[[^]]*\])*\{([^}]+)\}', text):
            cited.update(x.strip() for x in group.split(','))
        for key in sorted(cited - bibkeys):
            errors.append(doc + ': undefined citation ' + key)
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', text):
            if not any((PAPER / (name + suffix)).is_file() for suffix in ['', '.pdf', '.png', '.jpg']):
                errors.append(doc + ': missing graphic ' + name)
        if '\\author{Anonymous Authors}' not in text:
            errors.append(doc + ': anonymous author declaration missing')
        counts[doc + '_citations'] = len(cited)

    provenance = read_json(PAPER / 'provenance/template_provenance.json')
    for name, spec in provenance['files'].items():
        if hashlib.sha256((PAPER / name).read_bytes()).hexdigest() != spec['sha256']:
            errors.append('Inherited template changed: ' + name)
    counts['template_files'] = len(provenance['files'])

    manifest = read_json(ROOT / 'artifact/MANIFEST.json')
    for name, expected in manifest['files_sha256'].items():
        path = ROOT / 'artifact' / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append('Historical artifact mismatch: ' + name)
    counts['historical_artifact_files'] = len(manifest['files_sha256'])

    current = read_json(PAPER / 'provenance/current_manuscript.json')
    for name, expected in current['source_files_sha256'].items():
        path = PAPER / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append('Current manuscript source mismatch: ' + name)
    counts['current_source_files'] = len(current['source_files_sha256'])

    fresh = ROOT / 'artifact/fresh196'
    for name in ['outcomes.csv', 'users.csv', 'reproduce.py',
                 'expected_results.json', 'analysis_masks.csv',
                 'prompt_templates.json', 'manifest.json']:
        if not (fresh / name).is_file():
            errors.append('Fresh artifact file missing: ' + name)
    artifact_files = [p for p in (ROOT / 'artifact').rglob('*') if p.is_file()]
    for path in artifact_files:
        if path.suffix in ['.json', '.csv', '.txt', '.md', '.py']:
            content = path.read_text()
            if any(marker in content for marker in ['/dsmlp/', '/home/yuw', 'C:\\Users\\']):
                errors.append('Local identity/path in artifact: ' + str(path.relative_to(ROOT)))
    counts['artifact_files'] = len(artifact_files)

    a = read_json(ROOT / 'evidence/fresh_study_aggregates.json')
    audit = read_json(ROOT / 'evidence/fresh_study_audit.json')
    if a['cohort_n'] != 196 or a['integrity_status'] != 'PASS':
        errors.append('Fresh cohort size or integrity mismatch')
    for model in ['Qwen', 'Mistral']:
        z = a['models'][model]
        if z['status'] != 'COMPLETE' or z['n'] != 196:
            errors.append(model + ': incomplete family')
        for policy in z['policies'].values():
            for key in ['H1_M1_minus_D1', 'H2_variant_minus_repeat_disagreement']:
                if policy[key]['confidence'] != .975:
                    errors.append(model + ': wrong primary confidence family')
    if audit['records'] != 3956 or audit['physical_records_matched'] != 3956 or audit['metric_values_recomputed'] != 6272:
        errors.append('Fresh-study audit count mismatch')
    if audit['historical840_user_global_log_gap_closed']:
        errors.append('Fresh audit incorrectly closes historical provenance gap')
    for arm in ['original_run', 'continuation_run']:
        if sum(audit[arm]['by_stage'].values()) != audit[arm]['records']:
            errors.append(arm + ': stage ledger does not sum')
    counts['fresh_study_physical_calls'] = audit['records']

    scan_files = [PAPER / name for name in ['main.tex', 'abstract_v2.tex',
                  'descriptive_results.tex', 'supplementary.tex',
                  'references.bib', 'additional.bib']]
    scan_files.append(ROOT / 'README.md')
    for folder in [PAPER / 'provenance', PAPER / 'docs', PAPER / 'figures',
                   ROOT / 'evidence', ROOT / 'artifact']:
        scan_files.extend(p for p in folder.rglob('*')
                          if p.is_file() and p.suffix in ['.json', '.csv', '.tex', '.txt', '.md'])
    for path in scan_files:
        text = path.read_text()
        if any(marker in text for marker in ['/dsmlp/', '/home/yuw', 'C:\\Users\\']):
            errors.append('Local identity/path in ' + str(path.relative_to(ROOT)))
    return {'status': 'PASS' if not errors else 'FAIL', 'checks': counts,
            'model_calls': 0, 'network_requests': 0, 'errors': errors,
            'scope': 'Bundle dependencies, citations, template/artifact hashes and aggregate consistency; not a rerun of inference or all bootstrap estimates.'}


if __name__ == '__main__':
    result = check()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['status'] == 'PASS' else 1)

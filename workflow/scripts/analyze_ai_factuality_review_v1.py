#!/usr/bin/env python3
"""Validate evidence citations and summarize two explicitly AI-only reviews."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/memory_boundary_supplement_v1/ai_review'
HUMAN = ROOT / 'runs/memory_boundary_supplement_v1/human_review'
CASES = HUMAN / 'reviewer_materials/cases.json'
FIELDS = ('unsupported_claim', 'factual_contradiction', 'omitted_product_or_brand',
          'omitted_model_or_specification', 'omitted_rating', 'omitted_date')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def rows(obj):
    if isinstance(obj, list):
        return obj
    for key in ('cases', 'records', 'rows'):
        if key in obj and isinstance(obj[key], list):
            return obj[key]
    raise ValueError('Unknown case container')


def prepare():
    protocol = OUT / 'AI_REVIEW_PROTOCOL.json'
    manifest = {'schema': 'ai-review-input-manifest-v1',
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'input_sha256': sha(CASES), 'protocol_sha256': sha(protocol),
                'n_cases': len(rows(read(CASES))), 'human_annotation': False}
    if manifest['n_cases'] != 95:
        raise ValueError('Fixed sample must contain exactly 95 cases')
    destination = OUT / 'INPUT_MANIFEST.json'
    if destination.exists():
        previous = read(destination)
        if any(previous[k] != manifest[k] for k in ('input_sha256', 'protocol_sha256', 'n_cases')):
            raise ValueError('AI input or rubric changed')
    else:
        write(destination, manifest)
    print(json.dumps({'prepared': True, 'n_cases': manifest['n_cases']}))


def evidence_examples(cases, lookup):
    """Deterministic examples, chosen by review ID, never by ranking outcome."""
    examples = {}
    for field in FIELDS:
        agreed = [rid for rid in sorted(cases)
                  if lookup['A'][rid][field] == lookup['B'][rid][field] == '1']
        examples[field] = [{'review_id': rid, 'source_facts': cases[rid]['source_facts'],
                            'summary': cases[rid]['summary'],
                            'findings_A': [f for f in lookup['A'][rid]['findings'] if f['type'] == field],
                            'findings_B': [f for f in lookup['B'][rid]['findings'] if f['type'] == field]}
                           for rid in agreed[:3]]
    return examples


def validate(cases, doc, label):
    errors = []
    if doc.get('human_annotation') is not False or doc.get('blinded_to_outcomes') is not True:
        errors.append('Reviewer must explicitly identify AI-only outcome-blinded annotation')
    records = doc.get('records', [])
    ids = [r.get('review_id') for r in records]
    if len(ids) != len(set(ids)) or set(ids) != set(cases):
        errors.append('Review IDs must cover all fixed cases exactly once')
    for r in records:
        rid = r.get('review_id')
        if rid not in cases:
            continue
        c = cases[rid]
        evidence = Counter()
        for i, finding in enumerate(r.get('findings', [])):
            typ = finding.get('type')
            sq, mq = finding.get('source_quote'), finding.get('summary_quote')
            if typ not in FIELDS:
                errors.append(f'{rid}: unknown finding type {typ!r}')
                continue
            evidence[typ] += 1
            if not isinstance(sq, str) or not sq or sq not in c['source_facts']:
                errors.append(f'{rid}: finding {i} source quote is not an exact nonempty substring')
            if not isinstance(mq, str) or (mq and mq not in c['summary']):
                errors.append(f'{rid}: finding {i} summary quote is not an exact substring')
            if typ in ('unsupported_claim', 'factual_contradiction') and not mq:
                errors.append(f'{rid}: finding {i} assertion requires a summary quote')
            if not finding.get('explanation'):
                errors.append(f'{rid}: finding {i} has no explanation')
        for field in FIELDS:
            if r.get(field) not in ('0', '1', 'U'):
                errors.append(f'{rid}: invalid {field} label')
            elif r[field] in ('1', 'U') and not evidence[field]:
                errors.append(f'{rid}: missing evidence for {field}={r[field]}')
    return {'reviewer': label, 'n_records': len(records), 'passed': not errors, 'errors': errors}


def count_labels(records):
    n = len(records)
    return {field: {'n': n, 'counts': {v: sum(r[field] == v for r in records) for v in ('0', '1', 'U')},
                    'clear_present_fraction': sum(r[field] == '1' for r in records) / n if n else None,
                    'uncertain_fraction': sum(r[field] == 'U' for r in records) / n if n else None}
            for field in FIELDS}


def analyze():
    manifest = read(OUT / 'INPUT_MANIFEST.json')
    if sha(CASES) != manifest['input_sha256'] or sha(OUT / 'AI_REVIEW_PROTOCOL.json') != manifest['protocol_sha256']:
        raise ValueError('Review input/rubric changed after manifest')
    cases = {c['review_id']: c for c in rows(read(CASES))}
    docs = {k: read(OUT / f'reviewer_{k}.json') for k in ('A', 'B')}
    validation = [validate(cases, docs[k], k) for k in docs]
    write(OUT / 'VALIDATION.json', {'passed': all(v['passed'] for v in validation), 'reviews': validation})
    if not all(v['passed'] for v in validation):
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        raise SystemExit('Review citations/coverage require repair; no aggregate produced')
    lookup = {k: {r['review_id']: r for r in docs[k]['records']} for k in docs}
    agreements, disagreements = {}, []
    for field in FIELDS:
        cross = Counter((lookup['A'][rid][field], lookup['B'][rid][field]) for rid in cases)
        agreements[field] = {'n': len(cases), 'same_label': sum(a == b for a, b in
                             ((lookup['A'][rid][field], lookup['B'][rid][field]) for rid in cases)),
                             'cross_tab': {a: {b: cross[a, b] for b in ('0', '1', 'U')} for a in ('0', '1', 'U')},
                             'both_clear_present': cross['1', '1'],
                             'either_clear_present': sum(v for (a, b), v in cross.items() if '1' in (a, b))}
        for rid in cases:
            a, b = lookup['A'][rid], lookup['B'][rid]
            if a[field] != b[field]:
                disagreements.append({'review_id': rid, 'field': field, 'A': a[field], 'B': b[field],
                                      'findings_A': [f for f in a['findings'] if f['type'] == field],
                                      'findings_B': [f for f in b['findings'] if f['type'] == field]})
    result = {'schema': 'ai-review-summary-v1', 'completed_utc': datetime.now(timezone.utc).isoformat(),
              'n_cases': len(cases), 'n_ai_reviews': 2, 'human_annotation': False,
              'summary_factuality_independently_human_verified': False,
              'inputs': {'cases_sha256': sha(CASES), 'protocol_sha256': sha(OUT / 'AI_REVIEW_PROTOCOL.json'),
                         'review_A_sha256': sha(OUT / 'reviewer_A.json'), 'review_B_sha256': sha(OUT / 'reviewer_B.json')},
              'per_reviewer': {k: count_labels(docs[k]['records']) for k in docs},
              'agreement': agreements, 'disagreement_count_by_label': len(disagreements),
              'n_cases_with_disagreement': len({d['review_id'] for d in disagreements}),
              'limits': read(OUT / 'AI_REVIEW_PROTOCOL.json')['limits'] + [
                  'Both reviewers are AI and may make correlated errors. Agreement is not adjudicated truth.',
                  'All pooled counts describe this selected sample, not prevalence among all 840 users.',
                  'Uncertain labels are reported separately, never converted to confirmed errors.']}
    # Outcomes are joined only after both complete blind reviews pass validation.
    key_path = HUMAN / 'ADMIN_ONLY_OUTCOME_KEY.json'
    key = {r['review_id']: r for r in rows(read(key_path))}
    if set(key) != set(cases):
        raise ValueError('Outcome key does not exactly cover the fixed review sample')
    result['inputs']['outcome_key_sha256'] = sha(key_path)
    groups = {}
    for stratum in ('improved', 'unchanged', 'worsened'):
        selected = [rid for rid in cases if key[rid]['outcome_stratum'] == stratum]
        groups[stratum] = {
            'n': len(selected),
            'fallback_affected': sum(bool(key[rid]['fallback_affected']) for rid in selected),
            'per_reviewer': {k: count_labels([lookup[k][rid] for rid in selected]) for k in docs},
            'both_clear_present': {field: sum(lookup['A'][rid][field] == lookup['B'][rid][field] == '1'
                                              for rid in selected) for field in FIELDS}}
    result['outcome_strata_descriptive_only'] = groups
    result['outcome_join_note'] = ('Post-review descriptive comparison of a deliberately stratified sample; '
                                   'no population-prevalence or causal interpretation. No adjudication of AI disagreements.')
    write(OUT / 'DISAGREEMENTS.json', {'human_annotation': False, 'records': disagreements})
    write(OUT / 'AGREED_LABEL_EXAMPLES.json', {'selection': 'First three review IDs per agreed-present label; no outcome selection',
                                             'human_annotation': False, 'examples': evidence_examples(cases, lookup)})
    write(OUT / 'summary.json', result)
    print(json.dumps({'passed': True, 'n_cases': len(cases), 'disagreement_cases': result['n_cases_with_disagreement']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    prepare() if args.prepare else analyze()

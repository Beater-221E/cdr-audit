#!/usr/bin/env python3
"""Freeze v7 donor and score-noise diagnostics before confirmation reader calls.

Noise scale uses ONLY development direct-tool labels. Donor matching never uses
the recipient's target label or any reader output. These are exploratory controls.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRID = (0., .05, .1, .2, .4, .8, 1.6)
SELECTION_SEED = 'coverage-v7-aux-20261107'
NOISE_SEED = 'coverage-v7-noise-20261107'
DONOR_SEED = 'coverage-v7-donor-20261107'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def hashed(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index_scores(value):
    return value if isinstance(value, dict) else {r['request_id']: r for r in value}


def allocate(counts, n):
    total = sum(counts.values())
    quota = {d: n * count / total for d, count in counts.items()}
    result = {d: int(x) for d, x in quota.items()}
    for d in sorted(counts, key=lambda d: (-(quota[d] - result[d]), d))[:n-sum(result.values())]:
        result[d] += 1
    return result


def rank(scores):
    return sorted(scores, key=lambda i: (-scores[i], i))


def ndcg(ranking, target):
    return 1 / math.log2(ranking.index(target)+2) if target in ranking[:10] else 0.


def noisy(q, raw, sigma, scale):
    # Generate in native-ID order so changing display order cannot change noise.
    ids = sorted(q['candidates'])
    seed = int(hashed(NOISE_SEED, q['user_id'], q['target_domain'])[:16], 16)
    epsilon = np.random.default_rng(seed).normal(size=len(ids))
    return {i: float(raw[i] + scale * sigma * epsilon[k]) for k, i in enumerate(ids)}


def calibrate(development, scores, calibration):
    output = {}
    for domain in sorted({q['target_domain'] for q in development}):
        group = [q for q in development if q['target_domain'] == domain]
        sigma = calibration[domain]['sigma']
        target_quality = float(np.mean([ndcg(scores[q['id']]['masked']['ranking'], q['target_id']) for q in group]))
        rows = []
        for scale in GRID:
            quality = float(np.mean([ndcg(rank(noisy(q, scores[q['id']]['full']['raw_scores'], sigma, scale)), q['target_id']) for q in group]))
            rows.append(dict(scale=scale, ndcg_at_10=quality,
                             matching_error=quality-target_quality))
        chosen = min(rows, key=lambda r: (abs(r['matching_error']), r['scale']))
        output[domain] = dict(scale=chosen['scale'], masked_direct_ndcg=target_quality,
                              grid_results=rows, users=len(group),
                              selection='minimum absolute direct-tool NDCG mismatch; smaller scale breaks ties')
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', default='runs/evidence_coverage_v7/prepared')
    p.add_argument('--scored', default='runs/evidence_coverage_v7/scored')
    p.add_argument('--confirmation', required=True)
    p.add_argument('--output', default='runs/evidence_coverage_v7/auxiliary')
    p.add_argument('--tokenizer', default='data/models/Qwen2.5-7B-Instruct')
    a = p.parse_args()
    prepared, scored, out = Path(a.prepared), Path(a.scored), Path(a.output)
    if (out/'DONE.json').exists():
        raise FileExistsError('Frozen auxiliary assets exist; do not overwrite')
    from scripts.prepare_evidence_coverage_text import render_facts
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    items = read(prepared/'items.json')
    development = read(prepared/'development/requests.json')
    pool = read(prepared/'confirmation_pool/requests.json')
    confirmation = read(a.confirmation)
    dev_scores = index_scores(read(scored/'development/scores.json'))
    pool_scores = index_scores(read(scored/'confirmation_pool/scores.json'))
    calibration = read(scored/'score_calibration.json')
    if 'domains' in calibration:
        calibration = calibration['domains']
    scale_plan = calibrate(development, dev_scores, calibration)
    counts = Counter(q['target_domain'] for q in confirmation)
    allocation = allocate(counts, min(128, len(confirmation)))
    selected = []
    for domain, n in sorted(allocation.items()):
        selected.extend(sorted([q for q in confirmation if q['target_domain'] == domain],
                               key=lambda q: (hashed(SELECTION_SEED, q['user_id']), q['id']))[:n])

    def facttext(q):
        value = render_facts(q, items, tokenizer)
        if isinstance(value, str):
            return value
        if isinstance(value, tuple):
            return value[0]
        return value['facts_text']

    # Donors are their preselected B facts, not newly selected favorable snippets.
    donors = []
    for q in development + pool:
        text = facttext(q)
        events = q.get('b_history', [e for e in q['history'] if e['item_id'] in set(q['b_item_ids'])])
        donors.append(dict(q=q, text=text, count=len(tokenizer.encode(text, add_special_tokens=False)),
                           events=events, groups={e['item_id'] for e in events},
                           max_timestamp=max(e['timestamp'] for e in events)))
    jobs, provenance = {}, []
    for q in selected:
        scores = pool_scores[q['id']]
        domain = q['target_domain']
        facts = facttext(q)
        ref_count = len(tokenizer.encode(facts, add_special_tokens=False))
        k = len(set(q['b_item_ids']))
        candidate_ids = set(q['candidates'])
        # Enforce identical-item exclusion, plus exact full-title mention exclusion.
        titles = [' '.join(str(items[i].get('title', '')).lower().split()) for i in candidate_ids]
        choices = []
        for donor in donors:
            dq = donor['q']
            if dq['user_id'] == q['user_id'] or dq['target_domain'] != domain:
                continue
            if donor['max_timestamp'] >= q['target_timestamp'] or len(donor['groups']) != k:
                continue
            if donor['groups'] & candidate_ids:
                continue
            normalized = ' '.join(donor['text'].lower().split())
            if any(title and title in normalized for title in titles):
                continue
            distance = abs(math.log(max(1, donor['count']) / max(1, ref_count)))
            choices.append((distance, hashed(DONOR_SEED, q['user_id'], dq['user_id']), donor))
        methods = {}
        donor_record = dict(available=False, eligible_donors=len(choices))
        if choices:
            distance, _, donor = min(choices, key=lambda x: (x[0], x[1]))
            for state in ('full', 'masked'):
                methods[state+'_donor'] = dict(memory_text=donor['text'], tool_state=state,
                    display_scores=scores[state]['display_scores'], ranking=scores[state]['ranking'])
            donor_record.update(available=True, donor_user_id=donor['q']['user_id'],
                donor_request_id=donor['q']['id'], donor_group_count=len(donor['groups']),
                donor_reference_tokens=donor['count'], recipient_reference_tokens=ref_count,
                absolute_log_length_ratio=distance, max_donor_timestamp=donor['max_timestamp'],
                donor_item_ids=sorted(donor['groups']), text_sha256=hashlib.sha256(donor['text'].encode()).hexdigest())
        params = calibration[domain]
        scale = scale_plan[domain]['scale']
        raw = noisy(q, scores['full']['raw_scores'], params['sigma'], scale)
        display = {i: round((v-params['mu'])/params['sigma'], 6) for i, v in raw.items()}
        ranking = rank(raw)
        for suffix, memory in (('none', ''), ('facts', facts)):
            methods['noisy_full_'+suffix] = dict(memory_text=memory, tool_state='noisy_full',
                                                 display_scores=display, ranking=ranking)
        jobs[q['id']] = methods
        provenance.append(dict(request_id=q['id'], user_id=q['user_id'], domain=domain,
            donor=donor_record, noise_scale=scale,
            full_direct_ndcg=ndcg(scores['full']['ranking'], q['target_id']),
            masked_direct_ndcg=ndcg(scores['masked']['ranking'], q['target_id']),
            noisy_direct_ndcg=ndcg(ranking, q['target_id']), noise_raw_scores=raw))
    write(out/'noise_calibration.json', scale_plan)
    write(out/'jobs.json', jobs)
    write(out/'provenance.json', provenance)
    inputs = [Path(a.confirmation), prepared/'development/requests.json',
              prepared/'confirmation_pool/requests.json', prepared/'items.json',
              scored/'score_calibration.json', scored/'development/scores.json',
              scored/'confirmation_pool/scores.json', Path(__file__),
              ROOT/'scripts/prepare_evidence_coverage_text.py']
    manifest = dict(schema='evidence-coverage-v7-auxiliary-v1', users=len(selected),
        allocation=allocation, reader_jobs=sum(len(x) for x in jobs.values()),
        unavailable_donors=sum(not r['donor']['available'] for r in provenance),
        selection_seed=SELECTION_SEED, noise_seed=NOISE_SEED, donor_seed=DONOR_SEED,
        grid=list(GRID), source_sha256={str(x): filehash(x) for x in inputs},
        uses_confirmation_reader_outcomes=False,
        limitations=['Average quality matching does not control all confidence or ranking-strength differences.',
                     'Donor text can share broad domain preferences; it is not a semantic-irrelevance oracle.',
                     'Missing donors do not remove users from the six primary cells.'])
    write(out/'manifest.json', manifest)
    write(out/'DONE.json', dict(manifest_sha256=filehash(out/'manifest.json'), jobs_sha256=filehash(out/'jobs.json')))
    print(json.dumps({k:manifest[k] for k in ('users','allocation','reader_jobs','unavailable_donors')}, indent=2))


if __name__ == '__main__':
    main()

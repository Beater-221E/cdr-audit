#!/usr/bin/env python3
"""Audit v7 state manipulations on OLD v6 users/checkpoint, with no API calls.

This is a development implementation/strength diagnostic, NOT the new-checkpoint
v7 pilot, confirmation, power calculation, or evidence of text-memory benefit.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool
from personal_rec.evidence_coverage import (ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE,
    DEVELOPMENT_SEED, candidate_scores, compare_rankings, rank_items,
    select_mask_groups, stable_hash, state_intervention, within_tolerance)

DOMAINS = ('Industrial_and_Scientific', 'Office_Products')
CUTOFF = 1609459200


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def distribution(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return dict(n=0)
    return dict(n=len(values), mean=float(values.mean()), min=float(values.min()),
                p25=float(np.quantile(values, .25)), median=float(np.median(values)),
                p75=float(np.quantile(values, .75)), max=float(values.max()))


def aggregate(rows):
    result = dict(users=len(rows))
    for key in ('full_ndcg_at_10', 'masked_ndcg_at_10', 'full_recall_at_10',
                'masked_recall_at_10', 'ndcg_change', 'recall_change',
                'top10_overlap_count', 'top10_set_jaccard'):
        result[key] = float(np.mean([r[key] for r in rows]))
    for key in ('state_l2_change', 'state_relative_l2_change', 'score_max_absolute_change',
                'score_rms_change', 'score_kendall_tau_b', 'target_rank_change'):
        result[key + '_distribution'] = distribution([r[key] for r in rows])
    result['top10_order_unchanged'] = sum(r['ordered_top10_equal'] for r in rows)
    result['top10_set_unchanged'] = sum(r['top10_overlap_count'] == 10 for r in rows)
    result['all_ranks_unchanged'] = sum(r['all_ranks_equal'] for r in rows)
    result['zero_candidate_score_change'] = sum(r['score_max_absolute_change'] == 0 for r in rows)
    result['target_rank_improved'] = sum(r['target_rank_change'] < 0 for r in rows)
    result['target_rank_worsened'] = sum(r['target_rank_change'] > 0 for r in rows)
    result['target_rank_unchanged'] = sum(r['target_rank_change'] == 0 for r in rows)
    result['ndcg_improved'] = sum(r['ndcg_change'] > 0 for r in rows)
    result['ndcg_worsened'] = sum(r['ndcg_change'] < 0 for r in rows)
    result['ndcg_unchanged'] = sum(r['ndcg_change'] == 0 for r in rows)
    result['ndcg_positive_contribution_all_user_denominator'] = sum(max(0, r['ndcg_change']) for r in rows) / len(rows)
    result['ndcg_negative_contribution_all_user_denominator'] = sum(min(0, r['ndcg_change']) for r in rows) / len(rows)
    transitions = Counter(('hit' if r['full_recall_at_10'] else 'miss') + '_to_' +
                          ('hit' if r['masked_recall_at_10'] else 'miss') for r in rows)
    result['recall_transitions'] = {k: transitions[k] for k in ('hit_to_hit', 'miss_to_hit', 'hit_to_miss', 'miss_to_miss')}
    result['recall_transition_identity_error'] = abs(result['recall_change'] -
        (transitions['miss_to_hit'] - transitions['hit_to_miss']) / len(rows))
    result['restored_rank_mismatch_count'] = sum(not r['restored_all_ranks_equal'] for r in rows)
    result['restored_display_score_mismatch_count'] = sum(not r['restored_display_scores_equal'] for r in rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', default='runs/memory_boundary_v6/prepared')
    p.add_argument('--checkpoint', default='runs/verification_v5/backend/cf.npz')
    p.add_argument('--output', default='reports/evidence_coverage_v7/state_development_audit')
    p.add_argument('--per-domain', type=int, default=48)
    p.add_argument('--replace-development-audit', action='store_true',
                   help='Archive and replace ONLY this old-checkpoint development audit; never formal artifacts.')
    a = p.parse_args()
    src, out, checkpoint = Path(a.prepared), Path(a.output), Path(a.checkpoint)
    if a.per_domain <= 0:
        raise ValueError('per-domain must be positive')
    previous_audit = None
    if (out / 'DONE.json').exists():
        if not a.replace_development_audit:
            raise FileExistsError('Completed audit is immutable; provide a fresh --output to rerun.')
        previous = read(out / 'manifest.json')
        if previous.get('version') != 'evidence-coverage-v7-old-checkpoint-development-audit-1' or previous.get('api_calls') != 0:
            raise ValueError('Only the original API-free development precision check can be replaced.')
        previous_summary = read(out / 'summary.json')
        archive = out / 'float32_pre_fix'
        archive.mkdir(exist_ok=False)
        previous_audit = dict(scope=previous['scope'], archive='float32_pre_fix',
            prior_state_arithmetic=previous['state_arithmetic'],
            prior_display_rounding_mismatch_users=previous_summary['overall']['restored_display_score_mismatch_count'],
            prior_restoration_rank_mismatches=previous_summary['overall']['restored_rank_mismatch_count'],
            reason='Float32 reordered accumulation produced small restoration errors amplified by domain score normalization at six-decimal rounding boundaries. Freeze float64 arithmetic before inference; no mask/user/candidate selection changed.')
        for path in sorted(out.iterdir()):
            if path.is_file():
                shutil.move(str(path), str(archive / path.name))
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    requests = read(src / 'requests.json')
    if not requests or any(not q['id'].startswith('v6-') for q in requests):
        raise ValueError('Only the previously evaluated v6 requests may be used by this development script.')
    if len({q['user_id'] for q in requests}) != len(requests):
        raise ValueError('The v6 request source must contain one request per user.')
    tool = RankingTool.load(checkpoint)
    catalog = read(src / 'catalog.json')
    if tool.item_ids != catalog:
        raise ValueError('Checkpoint/catalog identity mismatch.')
    items = read(src / 'items.json')
    first_seen = read(src / 'catalog_first_seen.json')
    heldout = set(read(src / 'heldout_users.json'))
    eligible, selected = {}, []
    for domain in DOMAINS:
        pool = [q for q in requests if q['target_domain'] == domain and
                len({e['item_id'] for e in q['history'] if e['item_id'] in tool.index}) >= 2]
        eligible[domain] = len(pool)
        if len(pool) < a.per_domain:
            raise ValueError(('Insufficient OLD v6 eligible users', domain, len(pool)))
        pool.sort(key=lambda q: (stable_hash(DEVELOPMENT_SEED, q['user_id']), q['user_id']))
        for original in pool[:a.per_domain]:
            q = dict(original)
            q['original_v6_request_sha256'] = object_hash(original)
            q['original_v6_cohort_split'] = original.get('cohort_split')
            q['cohort_split'] = 'old_checkpoint_development_audit'
            q['original_v6_candidates'] = list(q['candidates'])
            q['candidates'] = sorted(q['candidates'], key=lambda item:
                (stable_hash('coverage-v7-candidate-order-20261107', q['user_id'], item), item))
            q['development_selection_sha256'] = stable_hash(DEVELOPMENT_SEED, q['user_id'])
            q['evidence_coverage_b_item_ids'] = select_mask_groups(tool, q['history'], q['user_id'], domain)
            selected.append(q)
    selected.sort(key=lambda q: (q['target_domain'], q['development_selection_sha256']))
    selected_users = {q['user_id'] for q in selected}
    assert selected_users <= heldout
    # This is an explicit all-training-record audit, not merely trusting the bank label.
    train = read(src / 'train_events.json')
    overlap = selected_users & {e['user_id'] for e in train}
    assert not overlap, 'Development identity occurred in CF training.'
    assert max(e['timestamp'] for e in train) < CUTOFF
    train_events, train_users = len(train), len({e['user_id'] for e in train})
    del train
    raw, numerical_checks = [], []
    for j, q in enumerate(selected):
        q['request_index'] = j
        history, candidates = q['history'], q['candidates']
        assert len(candidates) == len(set(candidates)) == 50
        assert q['target_id'] in candidates
        assert not set(candidates) & {e['item_id'] for e in history}
        assert q['target_timestamp'] >= CUTOFF
        assert all(e['timestamp'] < q['target_timestamp'] for e in history + q['source_history'])
        assert all(e['user_id'] == q['user_id'] for e in history + q['source_history'])
        assert all(e['domain'] == q['target_domain'] for e in history)
        assert all(e['source'] == 'Amazon23/' + e['domain'] for e in history)
        assert all(4 <= float(e['rating']) <= 5 for e in history)
        assert all(items[i]['domain'] == q['target_domain'] and first_seen[i] < CUTOFF for i in candidates)
        b_items = q['evidence_coverage_b_item_ids']
        state = state_intervention(tool, history, b_items)
        null = state_intervention(tool, history, [])
        assert state['a_event_indices'] and state['b_event_indices']
        assert any(history[i]['item_id'] in tool.index for i in state['a_event_indices'])
        assert not ({history[i]['item_id'] for i in state['a_event_indices']} & set(b_items))
        scores = {k: candidate_scores(tool, state[k], candidates) for k in ('full', 'masked', 'b', 'restored')}
        null_scores = candidate_scores(tool, null['masked'], candidates)
        legacy_state = tool.user_state(history)
        legacy_scores = np.asarray([float(tool.embeddings[tool.index[item]] @ legacy_state) for item in candidates])
        checks = dict(request_id=q['id'],
            original_tool_full_state_within_tolerance=within_tolerance(state['full'], legacy_state),
            original_tool_full_scores_within_tolerance=within_tolerance(scores['full'], legacy_scores),
            original_tool_full_ranking_exact=rank_items(candidates, scores['full']) == rank_items(candidates, legacy_scores),
            vector_contribution_identity=within_tolerance(state['full'] - state['masked'], state['b']),
            score_contribution_identity=within_tolerance(scores['full'] - scores['masked'], scores['b']),
            restoration_state=within_tolerance(state['restored'], state['full']),
            restoration_scores=within_tolerance(scores['restored'], scores['full']),
            null_state_exact=bool(np.array_equal(null['masked'], state['full'])),
            null_scores_exact=bool(np.array_equal(null_scores, scores['full'])),
            null_ranking_exact=rank_items(candidates, null_scores) == rank_items(candidates, scores['full']))
        if not all(v for k, v in checks.items() if k != 'request_id'):
            raise AssertionError(checks)
        numerical_checks.append(checks)
        b_events = [history[i] for i in state['b_event_indices']]
        row = dict(request_id=q['id'], user_id=q['user_id'], target_domain=q['target_domain'],
            cohort_split=q['cohort_split'], selection_sha256=q['development_selection_sha256'],
            target_timestamp=q['target_timestamp'], target_id=q['target_id'],
            history_length=len(history), warm_unique_items=len({e['item_id'] for e in history if e['item_id'] in tool.index}),
            warm_event_count=sum(e['item_id'] in tool.index for e in history), oov_event_count=state['oov_events'],
            a_event_count=len(state['a_event_indices']), b_event_count=len(b_events),
            b_group_count=len(b_items), b_repeat_event_count=len(b_events) - len(b_items),
            b_item_ids=b_items, a_event_indices=state['a_event_indices'], b_event_indices=state['b_event_indices'],
            history_sha256=object_hash(history), candidates_sha256=object_hash(candidates),
            b_events_sha256=object_hash(b_events), b_selection_hashes={i:stable_hash('coverage-v7-mask-20261107', q['user_id'], q['target_domain'], i) for i in b_items},
            state_denominator=state['denominator'],
            state_l2_change=float(np.linalg.norm(state['full'] - state['masked'])),
            state_relative_l2_change=float(np.linalg.norm(state['full'] - state['masked']) / max(float(np.linalg.norm(state['full'])), 1e-30)),
            restoration_state_max_absolute_error=float(np.max(np.abs(state['restored'] - state['full']))),
            restoration_score_max_absolute_error=float(np.max(np.abs(scores['restored'] - scores['full']))),
            legacy_float32_state_max_absolute_error=float(np.max(np.abs(state['full'] - legacy_state))),
            legacy_float32_score_max_absolute_error=float(np.max(np.abs(scores['full'] - legacy_scores))),
            restored_all_ranks_equal=rank_items(candidates, scores['restored']) == rank_items(candidates, scores['full']),
            b_field_availability={field:sum(bool(items[e['item_id']].get(field)) for e in b_events) for field in ('title','brand','categories')},
            **compare_rankings(candidates, scores['full'], scores['masked'], q['target_id']))
        row['restored_target_rank'] = rank_items(candidates, scores['restored']).index(q['target_id']) + 1
        row['restored_ndcg_at_10'] = 1 / np.log2(row['restored_target_rank'] + 1) if row['restored_target_rank'] <= 10 else 0.0
        row['restored_recall_at_10'] = int(row['restored_target_rank'] <= 10)
        raw.append((q, row, scores))
    calibration = {}
    for domain in DOMAINS:
        values = np.concatenate([scores['full'] for q, _, scores in raw if q['target_domain'] == domain])
        mean, sd = float(values.mean()), float(values.std())
        calibration[domain] = dict(mu=mean, sigma=sd if sd > 1e-12 else 1.0,
                                   near_zero_sigma=sd <= 1e-12, full_candidate_scores=len(values))
    rows, score_rows = [], []
    for q, row, scores in raw:
        c = calibration[q['target_domain']]
        display = {k: [format((float(s) - c['mu']) / c['sigma'], '.6f') for s in scores[k]]
                   for k in ('full', 'masked', 'restored')}
        row['restored_display_scores_equal'] = display['restored'] == display['full']
        if not row['restored_display_scores_equal']:
            raise AssertionError(('Restoration display-score mismatch; resolve before inference', q['id']))
        row['restored_display_score_differing_items'] = sum(a != b for a, b in zip(display['restored'], display['full']))
        row['null_display_scores_exact'] = True  # null raw arrays were required byte-identical above
        score_rows.append(dict(request_id=q['id'], candidates=q['candidates'],
            aliases=['C%02d' % (j + 1) for j in range(50)],
            raw_scores={k: v.tolist() for k, v in scores.items()}, displayed_scores=display))
        rows.append(row)
    summary = dict(scope='OLD checkpoint / OLD v6-user development audit; not v7 final-checkpoint pilot or confirmation',
        users=len(rows), api_calls=0, training_performed=False, confirmation_users_consumed=0,
        eligible_old_v6_by_domain=eligible, overall=aggregate(rows),
        by_domain={d:aggregate([r for r in rows if r['target_domain'] == d]) for d in DOMAINS},
        by_history_length={b:aggregate([r for r in rows if ('1-4' if r['history_length'] <= 4 else '5+') == b])
                           for b in ('1-4','5+') if any(('1-4' if r['history_length'] <= 4 else '5+') == b for r in rows)},
        calibration=calibration, calibration_scope='This old-checkpoint developer calibration is not the future formal v7 calibration.',
        b_group_counts=dict(Counter(r['b_group_count'] for r in rows)),
        b_repeat_events=sum(r['b_repeat_event_count'] for r in rows),
        field_availability={k:sum(r['b_field_availability'][k] for r in rows) for k in ('title','brand','categories')},
        interpretation='Mask changes are implementation/strength diagnostics. Masking may improve some users and none are excluded. No LLM outcome or text-memory benefit is measured.',
        readiness='Numerical controls pass. Actual fact rendering, full reader-payload byte checks, retrained-checkpoint assets, and API preflight remain pending.')
    inputs = [src / n for n in ('requests.json','items.json','catalog.json','catalog_first_seen.json','heldout_users.json','train_events.json')]
    inputs.append(checkpoint)
    manifest = dict(version='evidence-coverage-v7-old-checkpoint-development-audit-1',
        scope=summary['scope'], requests=len(rows), train_events=train_events, train_users=train_users,
        training_user_overlap_count=len(overlap), training_cutoff=CUTOFF,
        selection='First 48 eligible old v6 users per domain under SHA256(coverage-v7-dev-20261107|user); at least two warm unique items.',
        mask='SHA256(coverage-v7-mask-20261107|user|domain|item); k=min(3,floor(warm_unique/2)); all repeat events grouped',
        candidate_order='Same original50 membership; score/target-independent SHA256(coverage-v7-candidate-order-20261107|user|item) order.',
        state_arithmetic='float64 original-event-order rating/5 contributions and dots; stored float32 item embeddings cast before all arithmetic; fixed full len(history) denominator; OOV zero contribution',
        legacy_cf_arithmetic='Original personal_rec/cf.py remains float32. Full-state/score equivalence within tolerance and identical native-ID-tiebroken rankings checked on every selected development user.',
        precision_change_audit=previous_audit,
        tolerance=dict(absolute=ABSOLUTE_TOLERANCE, relative=RELATIVE_TOLERANCE),
        api_calls=0, training_performed=False, new_confirmation_users=0,
        input_sha256={str(x):sha(x) for x in inputs},
        code_sha256={str(x):sha(x) for x in (Path(__file__), Path('personal_rec/evidence_coverage.py'), Path('personal_rec/cf.py'))},
        elapsed_seconds=time.perf_counter()-start)
    for name, value in [('requests.json',selected), ('per_user.json',rows), ('scores.json',score_rows),
                        ('summary.json',summary), ('numerical_checks.json',numerical_checks), ('manifest.json',manifest)]:
        write(out / name, value)
    scalar_fields = [k for k,v in rows[0].items() if not isinstance(v, (dict,list))]
    with (out / 'per_user.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows({k:r[k] for k in scalar_fields} for r in rows)
    table = ''.join('<tr><td>%s</td><td>%d</td><td>%.6f</td><td>%.6f</td><td>%.6f</td><td>%.4f</td><td>%.4f</td></tr>' %
        (html.escape(label), v['users'], v['full_ndcg_at_10'], v['masked_ndcg_at_10'],v['ndcg_change'],v['full_recall_at_10'],v['masked_recall_at_10'])
        for label,v in [('All',summary['overall'])] + list(summary['by_domain'].items()))
    result = '<!doctype html><meta charset="utf-8"><title>Old-checkpoint state audit</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;line-height:1.6}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}</style>'
    result += '<h1>V7 state intervention: old-checkpoint development audit</h1><p><strong>Previously evaluated v6 users and the old frozen CF only. No training, API call, new confirmation user, or text-memory claim.</strong></p>'
    result += '<table><tr><th>Domain</th><th>N</th><th>Full NDCG@10</th><th>Masked NDCG@10</th><th>Masked−full</th><th>Full Recall@10</th><th>Masked Recall@10</th></tr>' + table + '</table>'
    result += '<p>All users are retained, including unchanged and improved rankings. Numerical mask/restoration and null-intervention controls passed. Restored display rounding differences, if any, are recorded separately; full reader payload serialization is not implemented by this audit.</p><pre>' + html.escape(json.dumps(summary,indent=2,ensure_ascii=False)) + '</pre>'
    result += '<p>Files: <a href="requests.json">requests</a>, <a href="per_user.csv">per-user CSV</a>, <a href="scores.json">scores</a>, <a href="numerical_checks.json">numerical checks</a>, <a href="manifest.json">source and code hashes</a>.</p>'
    (out / 'index.html').write_text(result)
    write(out / 'DONE.json', dict(status='completed_old_checkpoint_development_audit',
        output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'DONE.json'},
        api_calls=0, training_performed=False))
    print(json.dumps(dict(output=str(out), users=len(rows), overall=summary['overall']),indent=2))


if __name__ == '__main__':
    main()

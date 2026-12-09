#!/usr/bin/env python3
"""Post-hoc CF geometry audit; frozen v7 inputs, no training or model calls.

Geometry is computed for every development/confirmation user before loading any
reader outcomes. Development-only tertiles are saved before the outcome join.
All associations are exploratory and describe coordinates, not semantic coverage.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys
import warnings
import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from personal_rec.cf import RankingTool
from personal_rec.evidence_coverage import candidate_scores, rank_items, select_mask_groups, state_intervention

BASE = ROOT / 'runs/evidence_coverage_v7'
ACTIVE = BASE / 'local_qwen7b_v1_epoch2'
FINAL = ROOT / 'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/results.json'
RCOND = 1e-10
EPS = 1e-30
METHODS = ('full_none', 'full_facts', 'full_summary', 'masked_none', 'masked_facts', 'masked_summary')
FEATURES = (
    'item_id_projection_energy_fraction', 'state_b_relative_a_norm',
    'state_orthogonal_energy_fraction', 'retained_span_residual_energy_fraction',
    'retained_nnls_residual_energy_fraction', 'candidate_centered_shift_relative_a',
    'candidate_orthogonal_energy_fraction', 'candidate_orthogonal_relative_a',
    'candidate_parallel_coefficient', 'top10_overlap_count')
OUTCOMES = ('P1', 'P2')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > EPS else None


def projection(vector, direction):
    denom = float(direction @ direction)
    if denom <= EPS:
        return np.zeros_like(vector), vector.copy(), None
    coefficient = float(vector @ direction / denom)
    parallel = coefficient * direction
    return parallel, vector - parallel, coefficient


def reconstruct(b, columns):
    """Use unit-norm columns and unit-norm b; positive cones/spans unchanged."""
    bnorm = np.linalg.norm(b)
    norms = np.linalg.norm(columns, axis=0)
    kept = norms > EPS
    x = columns[:, kept] / norms[kept]
    if bnorm <= EPS or not x.shape[1]:
        return dict(retained_span_rank=0, retained_span_condition_number=None,
            retained_span_residual_energy_fraction=None, retained_nnls_residual_energy_fraction=None,
            nnls_status='undefined_zero_target_or_basis', nnls_minus_linear_residual_fraction=None)
    y = b / bnorm
    coefficients, _, rank, singular = np.linalg.lstsq(x, y, rcond=RCOND)
    residual = y - x @ coefficients
    linear = float(residual @ residual)
    positive, residual_norm = nnls(x, y, maxiter=max(10000, 10 * x.shape[1]))
    nonnegative = float(residual_norm ** 2)
    if nonnegative + 1e-8 < linear:
        raise ValueError('NNLS cannot outperform the unrestricted linear projection')
    return dict(retained_span_rank=int(rank),
        retained_span_condition_number=float(singular[0] / singular[rank - 1]) if rank else None,
        retained_span_residual_energy_fraction=linear,
        retained_nnls_residual_energy_fraction=nonnegative,
        nnls_status='converged', nnls_minus_linear_residual_fraction=nonnegative - linear,
        unrestricted_negative_coefficient_count=int(np.sum(coefficients < -1e-10)),
        nnls_nonzero_coefficient_count=int(np.sum(positive > 1e-10)))


def geometry(tool, *, history, user_id, domain, candidates, b_items, frozen_scores, frozen_state, calibration):
    """No target label/ID or reader output is accepted by this function."""
    assert select_mask_groups(tool, history, user_id, domain) == b_items
    state = state_intervention(tool, history, b_items)
    a, b, full = state['masked'], state['b'], state['full']
    np.testing.assert_allclose(a + b, full, rtol=1e-10, atol=1e-12)
    for name in ('full', 'masked', 'b', 'restored'):
        np.testing.assert_allclose(state[name], frozen_state[name], rtol=1e-10, atol=1e-12)
    scores = {name: candidate_scores(tool, state[name], candidates) for name in ('full', 'masked', 'b')}
    max_error = 0.
    for name in ('full', 'masked'):
        expected = np.array([frozen_scores[name]['raw_scores'][item] for item in candidates])
        max_error = max(max_error, float(np.max(np.abs(scores[name] - expected))))
        np.testing.assert_allclose(scores[name], expected, rtol=1e-10, atol=1e-12)
        assert rank_items(candidates, scores[name]) == frozen_scores[name]['ranking']
        display = [float('%.6f' % ((x - calibration['mu']) / calibration['sigma'])) for x in scores[name]]
        assert display == [frozen_scores[name]['display_scores'][item] for item in candidates]
    np.testing.assert_allclose(scores['full'] - scores['masked'], scores['b'], rtol=1e-10, atol=1e-12)
    retained = sorted({event['item_id'] for event in history
                       if event['item_id'] not in b_items and event['item_id'] in tool.index})
    columns = np.array([tool.embeddings[tool.index[item]] for item in retained], dtype=float).T
    _, b_orth, state_coefficient = projection(b, a)
    b2, a2 = float(b @ b), float(a @ a)
    da = scores['masked'] - scores['masked'].mean()
    db = scores['b'] - scores['b'].mean()
    db_parallel, db_orth, score_coefficient = projection(db, da)
    da2, db2 = float(da @ da), float(db @ db)
    rank_full = rank_items(candidates, scores['full'])
    rank_masked = rank_items(candidates, scores['masked'])
    overlap = len(set(rank_full[:10]) & set(rank_masked[:10]))
    weights = {}
    for event in history:
        if event['item_id'] in b_items:
            weights[event['item_id']] = weights.get(event['item_id'], 0.) + float(event['rating']) / 5.
    z = sum((weight * np.asarray(tool.embeddings[tool.index[item]], dtype=float)
             for item, weight in weights.items()), start=np.zeros_like(b))
    x2 = sum(weight ** 2 for weight in weights.values())
    np.testing.assert_allclose(z / len(history), b, rtol=1e-10, atol=1e-12)
    leverage = {item: float(np.sum(np.asarray(tool.embeddings[tool.index[item]], dtype=float) ** 2)) for item in weights}
    row = dict(history_length=len(history), warm_unique_history_length=len(retained) + len(b_items),
        retained_warm_items=len(retained), b_item_count=len(b_items), b_event_count=len(state['b_event_indices']),
        oov_events=state['oov_events'], frozen_score_max_abs_error=max_error,
        state_a_norm=float(np.sqrt(a2)), state_b_norm=float(np.sqrt(b2)),
        state_b_relative_a_norm=ratio(np.sqrt(b2), np.sqrt(a2)),
        state_parallel_coefficient=state_coefficient,
        state_orthogonal_energy=float(b_orth @ b_orth),
        state_orthogonal_energy_fraction=ratio(float(b_orth @ b_orth), b2),
        candidate_centered_a_norm=float(np.sqrt(da2)), candidate_centered_shift_norm=float(np.sqrt(db2)),
        candidate_centered_shift_relative_a=ratio(np.sqrt(db2), np.sqrt(da2)),
        candidate_shift_mean=float(scores['b'].mean()),
        candidate_parallel_coefficient=score_coefficient,
        candidate_parallel_component_norm=float(np.linalg.norm(db_parallel)),
        candidate_orthogonal_component_norm=float(np.linalg.norm(db_orth)),
        candidate_orthogonal_energy_fraction=ratio(float(db_orth @ db_orth), db2),
        candidate_orthogonal_relative_a=ratio(np.linalg.norm(db_orth), np.sqrt(da2)),
        candidate_positive_affine_scale=(1. + score_coefficient > 0) if score_coefficient is not None else None,
        top10_overlap_count=overlap, top10_set_jaccard=overlap / (20 - overlap),
        ordered_top10_equal=rank_full[:10] == rank_masked[:10], all_ranks_equal=rank_full == rank_masked,
        item_id_projection_energy_fraction=ratio(float(z @ z), x2),
        b_item_leverage_mean=float(np.mean(list(leverage.values()))),
        b_item_leverage_min=min(leverage.values()), b_item_leverage_max=max(leverage.values()),
        b_item_leverage_weighted_mean=sum(weights[item] ** 2 * lev for item, lev in leverage.items()) / x2)
    row.update(reconstruct(b, columns))
    return row


def finite(value):
    return isinstance(value, (float, int)) and np.isfinite(value)


def descriptive(values):
    values = np.asarray([v for v in values if finite(v)], dtype=float)
    if not len(values):
        return dict(n=0)
    return dict(n=len(values), mean=float(np.mean(values)), std=float(np.std(values)),
        minimum=float(np.min(values)), q10=float(np.quantile(values, .1)),
        q25=float(np.quantile(values, .25)), median=float(np.median(values)),
        q75=float(np.quantile(values, .75)), q90=float(np.quantile(values, .9)), maximum=float(np.max(values)))


def centered_correlation(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    numerator = np.sum(x * y, axis=-1)
    denominator = np.sqrt(np.sum(x*x, axis=-1) * np.sum(y*y, axis=-1))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > EPS)


def rank_correlations(x, y, history, domains):
    """Batch exact Spearman and partial rank correlation, last axis=user."""
    rx, ry = rankdata(x, axis=-1), rankdata(y, axis=-1)
    ordinary = centered_correlation(rx, ry)
    z = np.stack([rankdata(history, axis=-1), domains], axis=-1)
    z = z - z.mean(axis=-2, keepdims=True)
    rx = rx - rx.mean(axis=-1, keepdims=True); ry = ry - ry.mean(axis=-1, keepdims=True)
    gram = np.einsum('...ni,...nj->...ij', z, z)
    inverse = np.linalg.pinv(gram, rcond=1e-12)
    bx = np.einsum('...ij,...nj,...n->...i', inverse, z, rx)
    by = np.einsum('...ij,...nj,...n->...i', inverse, z, ry)
    residual_x = rx - np.einsum('...ni,...i->...n', z, bx)
    residual_y = ry - np.einsum('...ni,...i->...n', z, by)
    return ordinary, centered_correlation(residual_x, residual_y)


def bootstrap_indices(domains, count, rng):
    return np.concatenate([rng.choice(np.flatnonzero(domains == domain),
        size=(count, int(np.sum(domains == domain))), replace=True) for domain in sorted(set(domains))], axis=1)


def stable_rng(seed, label):
    return np.random.default_rng(int(hashlib.sha256((str(seed) + '|' + label).encode()).hexdigest()[:16], 16))


def interval(draws):
    good = np.asarray(draws)[np.isfinite(draws)]
    return dict(ci95=[float(v) for v in np.quantile(good, [.025, .975])] if len(good) else None,
                bootstrap_valid_draws=len(good), bootstrap_undefined_draws=len(draws)-len(good))


def associations(rows, label, repetitions, seed):
    results = []
    for feature in FEATURES:
        group = [row for row in rows if finite(row.get(feature))]
        x = np.array([r[feature] for r in group], dtype=float)
        history = np.array([r['history_length'] for r in group], dtype=float)
        domains = np.array([r['domain'] for r in group]); dnum = (domains == sorted(set(domains))[-1]).astype(float)
        for outcome in OUTCOMES:
            y = np.array([r[outcome] for r in group], dtype=float)
            rho, partial = rank_correlations(x, y, history, dnum)
            rng = stable_rng(seed, label+'|'+feature+'|'+outcome)
            boots, adjusted = [], []
            for start in range(0, repetitions, 64):
                indices = bootstrap_indices(domains, min(64, repetitions-start), rng)
                a, b = rank_correlations(x[indices], y[indices], history[indices], dnum[indices])
                boots.extend(a); adjusted.extend(b)
            result = dict(scope=label, feature=feature, outcome=outcome, users=len(group),
                undefined_geometry_users=len(rows)-len(group),
                spearman=float(rho) if np.isfinite(rho) else None,
                partial_rank_domain_history=float(partial) if np.isfinite(partial) else None,
                exploratory=True, causal=False, **interval(boots))
            result['partial_rank_interval'] = interval(adjusted)
            result['partial_rank_note'] = 'Pearson correlation of rank residuals after linear adjustment for domain indicator and ranked history length; not a causal estimate.'
            results.append(result)
    return results


def mean_intervals(group, repetitions, seed, label):
    if not group:
        return {name: dict(mean=None, ci95=None, users=0) for name in OUTCOMES}
    domains = np.array([r['domain'] for r in group]); rng = stable_rng(seed, label)
    values = np.array([[r[name] for name in OUTCOMES] for r in group], dtype=float)
    draws = []
    for start in range(0, repetitions, 128):
        ix = bootstrap_indices(domains, min(128, repetitions-start), rng)
        draws.append(values[ix].mean(axis=1))
    draws = np.concatenate(draws)
    return {name: dict(mean=float(values[:,j].mean()), users=len(group), **interval(draws[:,j]))
            for j, name in enumerate(OUTCOMES)}


def group_report(rows, thresholds, repetitions, seed):
    output = []
    for feature, rule in thresholds.items():
        low, high = rule['q_one_third'], rule['q_two_thirds']
        for label in ('low', 'middle', 'high', 'undefined'):
            def belongs(row):
                value = row.get(feature)
                if not finite(value):
                    return label == 'undefined'
                return (label == 'low' and value <= low) or (label == 'middle' and low < value <= high) or (label == 'high' and value > high)
            group = [row for row in rows if belongs(row)]
            output.append(dict(feature=feature, group=label, users=len(group),
                domain_counts={d:sum(r['domain']==d for r in group) for d in sorted({r['domain'] for r in rows})},
                history_length=descriptive([r['history_length'] for r in group]),
                retained_span_rank=descriptive([r['retained_span_rank'] for r in group]),
                outcomes=mean_intervals(group, repetitions, seed, feature+'|'+label),
                threshold_source='development96_geometry_only', rule=rule, exploratory=True))
    return output


def html_table(rows, fields):
    def cell(value):
        if isinstance(value, float):
            return f'{value:.6g}'
        return html.escape(str(value))
    return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+cell(row.get(k))+'</td>' for k in fields)+'</tr>' for row in rows)+'</table>'


def self_test():
    parallel, orthogonal, coefficient = projection(np.array([2.,0.]), np.array([1.,0.]))
    assert coefficient == 2 and np.linalg.norm(orthogonal) == 0
    _, orthogonal, _ = projection(np.array([0.,1.]), np.array([1.,0.]))
    assert np.array_equal(orthogonal, [0.,1.])
    fit = reconstruct(np.array([0.,1.]), np.array([[1.,1.],[0.,1.]]))
    assert fit['retained_span_residual_energy_fraction'] < 1e-20
    assert abs(fit['retained_nnls_residual_energy_fraction']-.5) < 1e-10
    zero = reconstruct(np.zeros(2), np.eye(2))
    assert zero['retained_span_residual_energy_fraction'] is None
    rho, partial = rank_correlations(np.array([1.,2.,3.,4.]), np.array([4.,3.,2.,1.]),
                                     np.array([1.,1.,2.,2.]), np.zeros(4))
    assert abs(float(rho)+1) < 1e-12 and abs(float(partial)+1) < 1e-12
    print('Geometry self-tests passed: projections, negative-vs-nonnegative span, zero state, rank association.', flush=True)


def main(args):
    self_test()
    out = Path(args.output).resolve()
    sources = [Path(__file__), ROOT/'personal_rec/cf.py', ROOT/'personal_rec/evidence_coverage.py',
        BASE/'backend/cf.npz', BASE/'scored/DONE.json', BASE/'scored/score_calibration.json',
        BASE/'prepared/development/requests.json', BASE/'prepared/confirmation_v3/requests.json',
        BASE/'scored/development/scores.json', BASE/'scored/development/states.json',
        BASE/'scored/confirmation_pool/scores.json', BASE/'scored/confirmation_pool/states.json',
        ACTIVE/'api/confirmation/predictions.jsonl', ACTIVE/'SCIENTIFIC_DONE.json', FINAL]
    plan = dict(schema='coverage-geometry-v9-exploratory', source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        features=list(FEATURES), outcomes=list(OUTCOMES), bootstrap_repetitions=args.bootstrap_repetitions, seed=args.seed,
        bootstrap='Paired users resampled within target domain; exact ranks recomputed per bootstrap; marginal percentile95% CI; no confirmatory p-values.',
        threshold_rule='Development96 pooled geometry quantiles1/3 and2/3, before outcome join. low<=q1; middle q1<x<=q2; high>q2; ties never forced apart.',
        linear_rcond=RCOND, nnls_maxiter='max(10000,10*retained_warm_items)',
        post_hoc_after_v7_outcomes=True, threshold_tuning_by_outcome=False,
        all_users_retained=True, model_calls=0, semantics_or_causality_claim=False,
        definitions=dict(a='masked CF32 state',b='removed warm-item weighted contribution with full-history denominator',
            state_orthogonal='||b-proj_a(b)||^2/||b||^2',span='Unrestricted linear reconstruction from retained unique warm item vectors, negative coefficients allowed.',
            nnls='Same basis with freely refitted nonnegative coefficients, not the actual fixed historical weights; algebraic substitutability, not semantic substitutability.',
            candidate='Center Cb over all50 fixed candidates; decompose along centered Ca and its perpendicular component.',
            item_id_projection='||V^T x_B||^2/||x_B||^2 for sparse per-item aggregated rating/5 weights. Original item-ID coordinate projection energy, not semantic or recommendation information retention.'),
        limitations=['Post-hoc many-metric exploration; intervals are marginal and do not create confirmed discoveries.',
            'CF coordinate geometry depends on chosen factorization and32-dimensional capacity.',
            'Candidate geometry conditions on the target-injected sampled50 pool without using relevance labels.',
            'History length, retained-span rank and domain can confound associations.',
            'An unchanged tool ordering can still have changed calibrated numeric scores and reader payload; ranking invariance is not input invariance.',
            'A small coordinate projection fraction cannot establish poor recommendations or semantic information loss.',
            'No gradients of the reader, mediation, new training, new model calls or target-selected subgroups.'])
    if (out/'DONE.json').exists():
        assert read(out/'plan.json') == plan
        for name, expected in read(out/'DONE.json')['output_sha256'].items():
            assert sha(out/name) == expected
        print('Existing complete geometry audit verified', out); return
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be new; do not overwrite a partial or different exploration')
    out.mkdir(parents=True, exist_ok=True); write(out/'plan.json', plan)
    done = read(ACTIVE/'SCIENTIFIC_DONE.json'); assert done['report_sha256'] == sha(FINAL)
    final = read(FINAL); assert final['users'] == 2000
    assert final['sources']['requests']['sha256'] == sha(BASE/'prepared/confirmation_v3/requests.json')
    assert final['checkpoint_sha256'] == sha(BASE/'backend/cf.npz')
    frozen = read(BASE/'scored/DONE.json')['output_sha256']
    for phase in ('development','confirmation_pool'):
        for name in ('scores.json','states.json'):
            assert sha(BASE/'scored'/phase/name) == frozen[phase+'/'+name]
    tool = RankingTool.load(BASE/'backend/cf.npz')
    v = np.asarray(tool.embeddings, dtype=float); gram = v.T @ v; identity = np.eye(v.shape[1])
    orthogonality = dict(catalog_size=len(v),dimensions=v.shape[1],
        gram_max_absolute_error=float(np.max(np.abs(gram-identity))),
        gram_frobenius_error=float(np.linalg.norm(gram-identity)),orthogonality_tolerance=1e-5,
        dimension_catalog_baseline=v.shape[1]/len(v),
        catalog_item_leverage=descriptive(np.sum(v*v,axis=1)))
    assert orthogonality['gram_max_absolute_error'] < 1e-5, 'V columns not orthonormal; raw energy is not an orthogonal projection'
    write(out/'embedding_audit.json', orthogonality)
    calibration = read(BASE/'scored/score_calibration.json'); by_phase = {}
    for phase, request_phase, score_phase in [('development','development','development'),('confirmation','confirmation_v3','confirmation_pool')]:
        requests = read(BASE/'prepared'/request_phase/'requests.json')
        saved_scores = read(BASE/'scored'/score_phase/'scores.json'); saved_states = read(BASE/'scored'/score_phase/'states.json')
        result = []
        for q in requests:
            rid = q['id']; domain = q['target_domain']
            row = geometry(tool,history=q['history'],user_id=q['user_id'],domain=domain,candidates=q['candidates'],
                b_items=q['b_item_ids'],frozen_scores=saved_scores[rid],frozen_state=saved_states[rid],calibration=calibration[domain])
            result.append(dict(request_id=rid,user_id=q['user_id'],domain=domain,phase=phase,**row))
        by_phase[phase] = result
        csv_write(out/(phase+'_geometry.csv'), result)
        print('Geometry and frozen-score checks passed',phase,len(result),flush=True)
    assert len(by_phase['development'])==96 and len(by_phase['confirmation'])==2000
    assert not {r['user_id'] for r in by_phase['development']} & {r['user_id'] for r in by_phase['confirmation']}
    thresholds = {}
    for feature in FEATURES:
        values = [r[feature] for r in by_phase['development'] if finite(r.get(feature))]
        q1,q2 = np.quantile(values,[1/3,2/3])
        thresholds[feature] = dict(q_one_third=float(q1),q_two_thirds=float(q2),development_users=len(values),ties_not_split=True)
    write(out/'development_geometry_thresholds.json',thresholds)
    # Outcome access starts only after all geometry and development thresholds exist.
    predictions = [json.loads(s) for s in (ACTIVE/'api/confirmation/predictions.jsonl').read_text().splitlines()]
    prediction_index = {(r['request_id'],r['method']):r for r in predictions if r['method'] in METHODS and r['replicate_id']==0}
    assert len(prediction_index)==12000
    confirmation = by_phase['confirmation']
    for row in confirmation:
        rid=row['request_id']; p={m:prediction_index[rid,m] for m in METHODS}
        assert all(x['user_id']==row['user_id'] for x in p.values())
        p2=p['masked_facts']['ndcg_at_10']-p['masked_none']['ndcg_at_10']
        gain=p['full_facts']['ndcg_at_10']-p['full_none']['ndcg_at_10']
        row.update(P1=p2-gain,P2=p2,full_facts_increment=gain,
            P1_common_valid=all(p[m]['valid'] for m in ('full_none','full_facts','masked_none','masked_facts')),
            P2_common_valid=p['masked_none']['valid'] and p['masked_facts']['valid'])
        for feature,rule in thresholds.items():
            value=row.get(feature)
            row[feature+'_tertile']='undefined' if not finite(value) else 'low' if value<=rule['q_one_third'] else 'middle' if value<=rule['q_two_thirds'] else 'high'
    assert {r['request_id'] for r in confirmation}=={r['request_id'] for r in predictions}
    for name in OUTCOMES:
        expected=next(t['estimate'] for t in final['primary_tests'] if t['id']==name)
        assert abs(np.mean([r[name] for r in confirmation])-expected)<1e-12
    csv_write(out/'per_user_geometry_and_outcomes.csv',confirmation)
    print('Outcome joins verified for all2000users; starting exploratory bootstrap',flush=True)
    correlations=associations(confirmation,'all_confirmation',args.bootstrap_repetitions,args.seed)
    for domain in sorted({r['domain'] for r in confirmation}):
        correlations.extend(associations([r for r in confirmation if r['domain']==domain],domain,args.bootstrap_repetitions,args.seed))
    groups=group_report(confirmation,thresholds,args.bootstrap_repetitions,args.seed)
    history_slices=[]
    for name,lo,hi in [('history2_4',2,4),('history5_9',5,9),('history10_19',10,19),('history20plus',20,10**9)]:
        group=[r for r in confirmation if lo<=r['history_length']<=hi]
        history_slices.append(dict(slice=name,users=len(group),
            geometry={f:descriptive([r[f] for r in group]) for f in FEATURES},
            outcomes=mean_intervals(group,args.bootstrap_repetitions,args.seed,name)))
    geometry_summary={f:descriptive([r[f] for r in confirmation]) for f in FEATURES}
    invariant=dict(users=2000,ordered_top10_unchanged=sum(r['ordered_top10_equal'] for r in confirmation),
        full50_order_unchanged=sum(r['all_ranks_equal'] for r in confirmation),
        top10_set_unchanged=sum(r['top10_overlap_count']==10 for r in confirmation),
        positive_affine_candidate_scale=sum(r['candidate_positive_affine_scale'] is True for r in confirmation),
        top10_overlap=descriptive([r['top10_overlap_count'] for r in confirmation]),
        top10_jaccard=descriptive([r['top10_set_jaccard'] for r in confirmation]))
    result=dict(status='completed_exploratory_geometry_audit',created_utc=datetime.now(timezone.utc).isoformat(),
        development_users=96,confirmation_users=2000,model_calls=0,all_users_retained=True,
        plan=plan,embedding_audit=orthogonality,geometry_summary=geometry_summary,ranking_invariance=invariant,
        dev_thresholds=thresholds,associations=correlations,geometry_groups=groups,history_slices=history_slices,
        verification=dict(frozen_scores_states_rankings_display_all_passed=True,max_raw_score_error=max(r['frozen_score_max_abs_error'] for r in confirmation),
            outcome_join_matches_frozen_P1_P2=True,nnls_converged_users=sum(r['nnls_status']=='converged' for r in confirmation)),
        interpretation='Algebraic representation/reconstruction and label-free score sensitivity; not semantic coverage, information preservation for recommendation, gradients or a causal account of reader gains.')
    write(out/'results.json',result);csv_write(out/'associations.csv',[{k:v for k,v in r.items() if k!='partial_rank_interval'}|{'partial_ci95':r['partial_rank_interval']['ci95']} for r in correlations])
    group_rows=[dict(feature=r['feature'],group=r['group'],users=r['users'],history_mean=r['history_length'].get('mean'),
                    P1_mean=r['outcomes']['P1']['mean'],P1_ci=r['outcomes']['P1']['ci95'],
                    P2_mean=r['outcomes']['P2']['mean'],P2_ci=r['outcomes']['P2']['ci95']) for r in groups]
    csv_write(out/'geometry_groups.csv',group_rows)
    doc='<html><meta charset="utf-8"><title>Exploratory coverage geometry</title><style>body{font:15px sans-serif;max-width:1500px;margin:2em auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.4em}</style><h1>CF geometry audit:2096users,0modelcalls</h1>'
    doc+='<p>All2000confirmation users retained. Thresholds derive only from96development geometry records. Post-hoc many-metric exploration; marginal intervals; no causal or semantic-coverage claim.</p>'
    doc+='<h2>Embedding and ranking audit</h2><pre>'+html.escape(json.dumps(dict(embedding=orthogonality,ranking=invariant),indent=2))+'</pre>'
    doc+='<h2>Geometry distributions</h2>'+html_table([dict(feature=k,**v) for k,v in geometry_summary.items()],['feature','n','mean','q25','median','q75','q90'])
    doc+='<h2>Pooled Spearman and history/domain-adjusted rank sensitivity</h2>'+html_table([r for r in correlations if r['scope']=='all_confirmation'],['feature','outcome','users','spearman','ci95','partial_rank_domain_history','partial_rank_interval'])
    doc+='<h2>Development-tertile groups</h2>'+html_table(group_rows,['feature','group','users','history_mean','P1_mean','P1_ci','P2_mean','P2_ci'])
    doc+='<p>Full domain associations and history slices: <a href="results.json">JSON</a>. <a href="per_user_geometry_and_outcomes.csv">All-user CSV</a>. <a href="plan.json">Definitions and source hashes</a>.</p></html>'
    (out/'index.html').write_text(doc)
    for name,expected in plan['source_sha256'].items():assert sha(ROOT/name)==expected,'Frozen source changed during audit: '+name
    write(out/'DONE.json',dict(status='completed_exploratory_geometry_audit',model_calls=0,
        output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='DONE.json'}))
    print(json.dumps(dict(status=result['status'],output=str(out),ranking_invariance=invariant,geometry_summary=geometry_summary)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(ROOT/'reports/coverage_mechanism_v9/geometry'))
    parser.add_argument('--bootstrap-repetitions',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261109)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:main(args)

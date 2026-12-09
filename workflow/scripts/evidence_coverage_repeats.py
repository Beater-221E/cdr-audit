#!/usr/bin/env python3
"""Plan and audit exact-input repetitions without making API calls.

Input predictions are JSONL: request_id, user_id, method, replicate_id,
payload_sha256, ranking (native item IDs), valid (bool), and optional provider
input_tokens/output_tokens. A transport retry is not an independent repetition.
This deliberately exposes variance, not treatment means, in development reports.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

METHODS = ('full_none', 'full_facts', 'masked_none', 'masked_facts')
SEED = 'coverage-v7-repeat-20261107'


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def make_plan(requests, per_domain=16, scope='old_checkpoint_development', domain_weights=None):
    if per_domain < 1:
        raise ValueError('per_domain must be positive')
    if len({q['user_id'] for q in requests}) != len(requests):
        raise ValueError('one request per user required')
    if len({q['id'] for q in requests}) != len(requests):
        raise ValueError('duplicate request ID')
    by_domain = defaultdict(list)
    for q in requests:
        if len(q['candidates']) != 50 or len(set(q['candidates'])) != 50:
            raise ValueError('expected fixed 50 distinct candidates')
        if q['target_id'] not in q['candidates']:
            raise ValueError('heldout target missing from sampled50')
        by_domain[q['target_domain']].append(q)
    if len(by_domain) != 2:
        raise ValueError('expected two domains')
    if scope == 'final_checkpoint_development' and domain_weights is None:
        raise ValueError('final-checkpoint planning requires frozen confirmation-domain weights')
    if domain_weights is None:
        domain_weights = {d: 1/len(by_domain) for d in by_domain}
        weight_source = 'balanced development only; not final confirmation weights'
    else:
        weight_source = 'explicit frozen confirmation-domain weights'
    if (set(domain_weights) != set(by_domain)
            or any(not math.isfinite(w) or w <= 0 for w in domain_weights.values())
            or not math.isclose(sum(domain_weights.values()), 1, abs_tol=1e-9)):
        raise ValueError('domain weights must be positive, finite and sum to one')
    chosen = []
    for domain, group in sorted(by_domain.items()):
        if len(group) < per_domain:
            raise ValueError('not enough development users in ' + domain)
        chosen.extend(sorted(group, key=lambda q: (sha(SEED+'|'+q['user_id']), q['id']))[:per_domain])
    cases = [{k: q[k] for k in ('id', 'user_id', 'target_domain', 'target_id', 'candidates')} for q in chosen]
    jobs = []
    for q in cases:
        for method in METHODS:
            for replicate in range(3):
                jobs.append(dict(request_id=q['id'], user_id=q['user_id'], method=method,
                                 replicate_id=replicate,
                                 cache_identity=['coverage-v7-repeat-v1', q['id'], method, replicate]))
    jobs.sort(key=lambda j: sha(SEED+'|'+json.dumps(j['cache_identity'])))
    return dict(schema='coverage-repeat-plan-v1', scope=scope, seed=SEED, cases=cases, jobs=jobs,
                users=len(cases), repeats=3, methods=list(METHODS), total_reader_calls=len(jobs),
                domain_weights=domain_weights, domain_weight_source=weight_source,
                additional_reader_calls_if_replicate0_reused=2*len(cases)*len(METHODS),
                ready_for_api=False,
                readiness='Attach audited frozen wire payloads and final model assets before execution. This file only fixes selection and repetition identities.',
                cache_rule='Job cache_identity is a planning identity only. Actual execution key must also include protocol hash, phase, request hash, model/configuration hash and wire-payload hash. Include replicate_id in execution cache identity, not wire payload. Exact-payload prior calls may be adopted only as replicate 0 with provenance.',
                inference_unit='user; repetitions are not independent users',
                selection_uses_outcomes=False)


def ndcg(ranking, target):
    return 1/math.log2(ranking.index(target)+2) if target in ranking[:10] else 0.


def top10_tau_b(first, second, candidates):
    """Kendall tau-b on a common universe; unreturned items tie at rank 11."""
    a = {item: i+1 for i, item in enumerate(first)}
    b = {item: i+1 for i, item in enumerate(second)}
    concordant = discordant = ties_a = ties_b = 0
    for left, right in itertools.combinations(candidates, 2):
        da = a.get(left, 11)-a.get(right, 11)
        db = b.get(left, 11)-b.get(right, 11)
        if da == 0 and db == 0:
            continue
        if da == 0:
            ties_a += 1
        elif db == 0:
            ties_b += 1
        elif da*db > 0:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant+discordant+ties_a)*(concordant+discordant+ties_b))
    return (concordant-discordant)/denominator if denominator else None


def audit(plan, rows):
    cases = {q['id']: q for q in plan['cases']}
    expected = {(j['request_id'], j['method'], j['replicate_id']) for j in plan['jobs']}
    got = {}
    for row in rows:
        key = (row['request_id'], row['method'], row['replicate_id'])
        if key not in expected or key in got:
            raise ValueError('unexpected or duplicate repetition: ' + repr(key))
        q = cases[row['request_id']]
        if row['user_id'] != q['user_id']:
            raise ValueError('user identity mismatch')
        ranking = row['ranking']
        if len(ranking) != 10 or len(set(ranking)) != 10 or not set(ranking) <= set(q['candidates']):
            raise ValueError('ranking/fallback must contain 10 distinct supplied items')
        if not isinstance(row.get('valid'), bool):
            raise ValueError('explicit reader validity flag required')
        payload_hash = row.get('payload_sha256', '')
        if len(payload_hash) != 64 or any(c not in '0123456789abcdef' for c in payload_hash):
            raise ValueError('SHA256 of exact frozen wire payload required')
        got[key] = row
    if set(got) != expected:
        raise ValueError(f'incomplete repetition audit: {len(got)} of {len(expected)} observations')
    result = dict(schema='coverage-repeat-audit-v1', scope=plan['scope'], users=len(cases),
                  reader_calls=len(rows), means_and_directions_blinded=True,
                  no_new_api_calls=True, per_method={}, primary_repeat_variance={},
                  domain_weights=plan['domain_weights'], domain_weight_source=plan['domain_weight_source'])
    counts = {d: sum(q['target_domain'] == d for q in cases.values()) for d in plan['domain_weights']}
    user_weights = [plan['domain_weights'][q['target_domain']]/counts[q['target_domain']] for q in cases.values()]
    pair_weights = [w/3 for w in user_weights for _ in range(3)]
    def weighted(values, weights):
        return sum(v*w for v, w in zip(values, weights))/sum(weights)
    for method in METHODS:
        agreement = []; jaccard = []; variances = []; invalid = 0
        set_agreement = []; taus = []; recall_variances = []; validity_disagreement = []
        for rid, q in cases.items():
            current = [got[rid, method, r] for r in range(3)]
            if len({r['payload_sha256'] for r in current}) != 1:
                raise ValueError('input drift across repetitions: ' + rid + '/' + method)
            values = [ndcg(r['ranking'], q['target_id']) for r in current]
            variances.append(statistics.variance(values))
            recall_variances.append(statistics.variance([float(v > 0) for v in values]))
            invalid += sum(not r['valid'] for r in current)
            for a, b in itertools.combinations(current, 2):
                agreement.append(float(a['ranking'] == b['ranking']))
                sa, sb = set(a['ranking']), set(b['ranking'])
                jaccard.append(len(sa & sb)/len(sa | sb))
                set_agreement.append(float(sa == sb))
                taus.append(top10_tau_b(a['ranking'], b['ranking'], q['candidates']))
                validity_disagreement.append(float(a['valid'] != b['valid']))
        result['per_method'][method] = dict(
            exact_ranking_pair_agreement=weighted(agreement, pair_weights),
            exact_top10_set_pair_agreement=weighted(set_agreement, pair_weights),
            top10_pair_jaccard=weighted(jaccard, pair_weights),
            top10_pair_tau_b=weighted(taus, pair_weights),
            mean_within_user_ndcg_variance=weighted(variances, user_weights),
            mean_within_user_recall_variance=weighted(recall_variances, user_weights),
            pair_validity_disagreement=weighted(validity_disagreement, pair_weights),
            invalid_calls=invalid, calls=3*len(cases))
    for contrast in ('P1', 'P2'):
        within = []; by_domain = defaultdict(list)
        for rid, q in cases.items():
            values = []
            for rep in range(3):
                scores = {m: ndcg(got[rid, m, rep]['ranking'], q['target_id']) for m in METHODS}
                value = scores['masked_facts'] - scores['masked_none']
                if contrast == 'P1':
                    value -= scores['full_facts'] - scores['full_none']
                values.append(value)
            variance = statistics.variance(values)
            within.append(variance); by_domain[q['target_domain']].append(variance)
        result['primary_repeat_variance'][contrast] = dict(
            mean_within_user_variance=weighted(within, user_weights),
            by_domain={d: statistics.mean(v) for d, v in sorted(by_domain.items())})
    known = []; missing = 0
    for row in rows:
        values = [row.get(k) for k in ('input_tokens', 'output_tokens')]
        if all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values):
            known.append(sum(values))
        else:
            missing += 1
    result['usage'] = dict(metered_tokens=sum(known), calls_with_unknown_usage=missing,
                           complete_invoice=False,
                           note='Completion rows only; transport attempts require the separate attempt ledger.')
    result['interpretation'] = ('Descriptive development stability audit, not an effect test or power pilot. '
        'No LLM treatment means, directions or significance are exposed. Preserve user clustering; '
        'technical configuration changes require a new protocol before confirmation.')
    return result


def self_test():
    requests = [dict(id=str(i), user_id='u'+str(i), target_domain=d, target_id='i0',
                     candidates=['i'+str(j) for j in range(50)]) for i, d in enumerate(('a', 'b'))]
    plan = make_plan(requests, 1, 'synthetic_unit_test_only')
    assert plan['total_reader_calls'] == 24 and plan['additional_reader_calls_if_replicate0_reused'] == 16
    assert plan['jobs'] == make_plan(list(reversed(requests)), 1, 'synthetic_unit_test_only')['jobs']
    rows = [dict(**{k:j[k] for k in ('request_id','user_id','method','replicate_id')},
                 payload_sha256=sha(j['request_id']+'|'+j['method']),
                 ranking=['i'+str(i) for i in range(10)], valid=True,
                 input_tokens=10, output_tokens=5) for j in plan['jobs']]
    report = audit(plan, rows)
    assert all(v['exact_ranking_pair_agreement'] == 1 for v in report['per_method'].values())
    assert all(v['mean_within_user_variance'] == 0 for v in report['primary_repeat_variance'].values())
    assert report['usage']['metered_tokens'] == 360
    assert all(v['top10_pair_tau_b'] == 1 for v in report['per_method'].values())
    for bad in (rows[:-1], rows + [rows[0]]):
        try:
            audit(plan, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('missing/duplicate calls accepted')
    drift = [dict(r) for r in rows]; drift[0]['payload_sha256'] = 'f'*64
    try:
        audit(plan, drift)
    except ValueError:
        pass
    else:
        raise AssertionError('payload drift accepted')
    changed = [dict(r) for r in rows]
    changed[0]['ranking'] = ['i'+str(i) for i in range(10,20)]
    assert any(v['mean_within_user_ndcg_variance'] > 0 for v in audit(plan, changed)['per_method'].values())
    print(json.dumps(dict(status='passed', scope='synthetic_unit_tests_only',
                          checks=['fixed selection', 'call accounting', 'stable input',
                                  'missing/duplicate rejection', 'payload drift rejection',
                                  'zero and nonzero within-user variance'])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('plan'); q.add_argument('--requests', required=True)
    q.add_argument('--output', required=True); q.add_argument('--per-domain', type=int, default=16)
    q.add_argument('--scope', choices=['old_checkpoint_development','final_checkpoint_development'], required=True)
    q.add_argument('--weights-json', help='JSON object of frozen confirmation-domain weights; required for final checkpoint')
    q = sub.add_parser('report'); q.add_argument('--plan', required=True)
    q.add_argument('--predictions', required=True); q.add_argument('--output', required=True)
    sub.add_parser('self-test')
    args = p.parse_args()
    if args.command == 'self-test':
        self_test(); return
    if args.command == 'plan':
        source = Path(args.requests)
        weights = json.loads(Path(args.weights_json).read_text()) if args.weights_json else None
        out = make_plan(json.loads(source.read_text()), args.per_domain, args.scope, weights)
        out['requests_file_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        out['requests_source'] = str(source.resolve())
    else:
        source = Path(args.predictions)
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        out = audit(json.loads(Path(args.plan).read_text()), rows)
        out['predictions_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        out['plan_sha256'] = hashlib.sha256(Path(args.plan).read_bytes()).hexdigest()
    out['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dump(args.output, out)
    print(json.dumps({k:out[k] for k in ('schema','scope','users')}, ensure_ascii=False))


if __name__ == '__main__':
    main()

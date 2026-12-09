#!/usr/bin/env python3
"""Frozen development-only feasibility experiment for target-history budgets.

No network or LLM calls. New confirmation identities are selected without
ranking/scoring their targets. Old protocols, checkpoints and results are read
only. A failed gate cannot be bypassed by this program.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
from pathlib import Path
from statistics import NormalDist
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np
from audit_cross_domain_transfer_users_v1 import (
    CUTOFF, DOMAINS, SEED as DOMAIN_SEED, digest, historical_users,
    load_data, read, sha,
)
from prepare_cross_domain_transfer_v1 import (
    ALPHAS, factual_memory, verify_backend, write_new, write_rows,
)
from personal_rec.cf import RankingTool

SEED = 'history-budget-v1-20261111'
BUDGETS = (0, 1, 2, 4)
SOURCE_CAP = 6
RETRIEVAL_K = 50
MIN_DEV_COVERED = 20
BOOTSTRAPS = 10000


def visible_history(history, budget):
    if budget not in BUDGETS:
        raise ValueError('Unregistered target history budget')
    return list(history[-budget:]) if budget else []


def assigned_domain(user):
    # Preserve the earlier identity assignment; no new seed to rescue users.
    return DOMAINS[int(digest([DOMAIN_SEED, 'domain', user]), 16) % 2]


def select_request(user, domain, histories, catalog):
    other = DOMAINS[1 - DOMAINS.index(domain)]
    grouped = defaultdict(list)
    for event in histories.get((user, domain), []):
        grouped[event['timestamp']].append(event)
    prefix, seen = [], set()
    for stamp, group in sorted(grouped.items()):
        if stamp >= CUTOFF and len(group) == 1 and len(prefix) >= max(BUDGETS):
            target = group[0]
            source = [e for e in histories.get((user, other), [])
                      if e['timestamp'] < stamp][-SOURCE_CAP:]
            if (target['item_id'] in catalog[domain]
                    and target['item_id'] not in seen and source):
                return dict(user_id=user, domain=domain, source_domain=other,
                            request_id='hb1-' + digest([SEED, user, domain])[:20],
                            prediction_timestamp=stamp, target_id=target['item_id'],
                            history=prefix[-max(BUDGETS):], source_history=source,
                            available_target_history_count=len(prefix))
        prefix.extend(group)
        seen.update(e['item_id'] for e in group)
    return None


def ordered_indices(ids, scores):
    # ids are already lexicographically sorted. Stable sorting fixes ties.
    return np.argsort(-np.asarray(scores), kind='stable')


def native_metric(order, ids, target):
    top10 = [ids[int(i)] for i in order[:10]]
    rank = top10.index(target) + 1 if target in top10 else None
    return dict(ndcg_at_10=1.0 / math.log2(rank + 1) if rank else 0.0,
                recall_at_10=float(rank is not None), top10=top10)


def budget_scores(tool, request, budget, catalog, popularity):
    history = visible_history(request['history'], budget)
    seen = {e['item_id'] for e in history}
    ids = [i for i in catalog[request['domain']] if i not in seen]
    matrix = tool.embeddings[[tool.index[i] for i in ids]]
    target_state = tool.user_state(history)
    source_state = tool.user_state(request['source_history'])
    target_scores, source_scores = matrix @ target_state, matrix @ source_state
    pop = np.asarray([popularity[i] for i in ids], dtype=np.float64)
    target_empty = not np.any(target_state)
    a = pop if target_empty else target_scores
    b = {}
    for alpha in ALPHAS:
        # With no target vector, alpha=0 means the actual no-transfer baseline.
        # A positive alpha uses source CF; identical positive scalings are tied
        # in calibration and the smallest alpha is selected.
        if target_empty:
            mixed = alpha * source_scores if alpha > 0 and np.any(source_state) else pop
        else:
            mixed = target_scores + alpha * source_scores
        b[alpha] = mixed
    return ids, a, b, target_empty


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT.parent / 'llm4rec-bias-Integrated/data/processed/amazon23')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/history_budget_v1/feasibility')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'runs/history_budget_v1'):
        raise ValueError('Output must remain in the new experiment directory')
    if out.exists():
        raise FileExistsError('Never overwrite an earlier or incomplete experiment')
    out.mkdir(parents=True)
    start = time.perf_counter()
    previous_selection = ROOT / 'runs/cross_domain_transfer_v1/fixture/selection.json'
    protocol = dict(
        schema='history-budget-feasibility-v1', created_utc=datetime.now(timezone.utc).isoformat(),
        seed=SEED, stage='development_only_no_llm', budgets=list(BUDGETS),
        source_history_cap=SOURCE_CAP, retrieval_k_per_backend=RETRIEVAL_K,
        maximum_union_candidates=2 * RETRIEVAL_K,
        question='Can source-domain textual history reduce the observable target-domain history needed for recommendation?',
        primary_budget_pair=[1, 4], domain_assignment_seed=DOMAIN_SEED,
        selection='First post-cutoff singleton unseen warm target with at least four earlier target events and at least one source event; inherited domain assignment, no alternate-domain rescue; never filter on rank or coverage.',
        development='All eligible identities in the previous 526-user selection; reconstruct the same registered target rule independently of prior results.',
        confirmation='All eligible inherited-bank identities absent from every historical preparation and the full previous 526-user selection; no confirmation ranking or metrics in this stage.',
        visibility='Nested most-recent k target records; source most-recent up to six before target fixed across k; only visible k enters CF, summary counts, candidate generation and seen-item filtering.',
        zero_history='A uses training-event popularity; B may use source CF. All-zero target vectors at nonzero k also use the same declared fallback.',
        methods={'A':'target-only CF/popularity', 'B':'target-plus-source CF with dev-calibrated alpha',
                 'C':'B scores and target text in fixed LLM reader', 'D':'C plus source factual text'},
        source_weight='One alpha per budget, equal-weight dev native full-catalog NDCG; fixed six-value grid; ties choose smallest alpha; zero permitted.',
        direct_reference='Choose A or B once using dev k=4 NDCG, ties choose A; keep this method at all budgets.',
        candidate_policy='Natural union of A and B top50 at each k; C/D share it; native A/B top10 preserved; no hidden-budget candidates and no target injection.',
        primary_metric='strict NDCG@10; invalid LLM outputs score zero; native-user averaging of two fixed display orders before inference.',
        planned_confirmatory_claim='All four one-sided bounds must pass: reference4-reference1 > delta; D1-C1 >0; D1-reference1 >0; D1-reference4 > -delta.',
        noninferiority='delta = 10% of development reference4 mean NDCG; a stated design tolerance, not an empirically established universal threshold.',
        family_alpha=0.05, primary_gates=4, one_sided_alpha_each=0.0125,
        development_bootstraps=BOOTSTRAPS,
        feasibility_gates={
            'baseline_learning':'development paired bootstrap 95% lower bound for reference4-reference1 > delta',
            'coverage':f'at least {MIN_DEV_COVERED} naturally covered development users at both k=1 and k=4; necessary screening only, not a power guarantee',
            'freshness':'fresh eligible confirmation users in both domains; no overlap with training or any historical prepared identity',
            'precision':'available fresh n >= planning n using 80% power, Bonferroni one-sided alpha, delta, and max SD of dev reference1, reference4 and their paired difference',
        },
        planning_variance_caveat='LLM paired variance is unknown; backend-based power is a planning proxy, not a guarantee. Passing this screen still requires a frozen variance/inference preflight before confirmation.',
        failed_gate_policy='Stop before confirmation scoring or LLM calls; preserve report; no auto-expansion, alternate direction, target injection, new K, or prompt tuning.',
        limitations=['Positive-rating full-period 5-core data; synthetic visible-history budgets, not observed first-ever entry.',
                     'Metadata is not a historical snapshot.',
                     'Current B is the audited joint SVD fusion baseline; failure is not evidence against all cross-domain algorithms.',
                     'Text input adds item semantics and serialization together; not a pure natural-language-format intervention.'],
        new_llm_calls=0, builder_sha256=sha(__file__),
    )
    write_new(out / 'protocol.json', protocol)
    prepared = ROOT / 'runs/evidence_coverage_v7/prepared'
    backend = ROOT / 'runs/evidence_coverage_v7/backend'
    bank = set(read(prepared / 'heldout_users.json'))
    old_rows = read(previous_selection)['requests']
    old_users = {r['user_id'] for r in old_rows}
    used, historical = historical_users([previous_selection])
    if len(old_users) != 526 or not old_users <= used:
        raise ValueError('Previous full 526-user exclusion missing')
    histories, user_sets, warm, raw_counts, raw_hashes, _ = load_data(args.data, bank)
    catalog = {d: sorted(values) for d, values in read(prepared / 'catalog_by_domain.json').items()}
    if any(set(catalog[d]) != warm[d] for d in DOMAINS):
        raise ValueError('Audited training catalog differs from raw data')
    availability = dict(dataset_root=str(args.data.resolve()), input_sha256=raw_hashes)
    inputs = verify_backend(backend, prepared, availability)
    development, fresh = [], []
    for user in sorted(bank):
        if user in used and user not in old_users:
            continue
        q = select_request(user, assigned_domain(user), histories, warm)
        if q is None:
            continue
        (development if user in old_users else fresh).append(q)
    development.sort(key=lambda q: q['request_id'])
    fresh.sort(key=lambda q: q['request_id'])
    fresh_ids = {q['user_id'] for q in fresh}
    if fresh_ids & used or not fresh_ids <= bank:
        raise ValueError('Confirmation identity is used or not excluded from training')
    selection = dict(
        development=[{k:q[k] for k in ('request_id','user_id','domain','prediction_timestamp')} for q in development],
        confirmation_candidates=[{k:q[k] for k in ('request_id','user_id','domain','prediction_timestamp')} for q in fresh],
        development_users=len(development), confirmation_candidate_users=len(fresh),
        development_by_domain=dict(Counter(q['domain'] for q in development)),
        confirmation_by_domain=dict(Counter(q['domain'] for q in fresh)),
        previous_selection_excluded=526, previous_selection_sha256=sha(previous_selection),
        historical_identity_files=historical, raw_input_sha256=raw_hashes,
        confirmation_targets_scored=0, eligibility_only=True,
    )
    write_new(out / 'selection.json', selection)
    write_new(out / 'PRE_SCORE_FREEZE.json', dict(
        protocol_sha256=sha(out / 'protocol.json'), selection_sha256=sha(out / 'selection.json'),
        created_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs,
        code_sha256={name:sha(ROOT / name) for name in (
            'scripts/history_budget_feasibility_v1.py', 'scripts/audit_cross_domain_transfer_users_v1.py',
            'scripts/prepare_cross_domain_transfer_v1.py', 'personal_rec/cf.py')},
        development_targets_scored=0, confirmation_targets_scored=0))
    print('SELECTION_FROZEN', len(development), len(fresh), flush=True)
    tool = RankingTool.load(backend / 'cf.npz')
    train = read(prepared / 'train_events.json')
    if any(e['timestamp'] >= CUTOFF or e['user_id'] in bank for e in train):
        raise ValueError('Training cutoff or heldout-bank exclusion violated')
    popularity = Counter(e['item_id'] for e in train)
    del train, histories, fresh
    detailed = []
    calibration = {k:{alpha:[] for alpha in ALPHAS} for k in BUDGETS}
    for index, q in enumerate(development):
        for k in BUDGETS:
            ids, a_scores, b_scores, fallback = budget_scores(tool, q, k, catalog, popularity)
            a_order = ordered_indices(ids, a_scores)
            a = native_metric(a_order, ids, q['target_id'])
            a_top = [ids[int(i)] for i in a_order[:RETRIEVAL_K]]
            for alpha, scores in b_scores.items():
                b_order = ordered_indices(ids, scores)
                b = native_metric(b_order, ids, q['target_id'])
                b_top = [ids[int(i)] for i in b_order[:RETRIEVAL_K]]
                union = set(a_top) | set(b_top)
                row = dict(user_id=q['user_id'], request_id=q['request_id'], domain=q['domain'],
                           budget=k, alpha=alpha, a_ndcg=a['ndcg_at_10'], b_ndcg=b['ndcg_at_10'],
                           a_recall=a['recall_at_10'], b_recall=b['recall_at_10'],
                           candidate_covered=int(q['target_id'] in union), candidate_count=len(union),
                           source_event_count=len(q['source_history']), target_event_count=k,
                           target_popularity_fallback=fallback,
                           a_top10=a['top10'], b_top10=b['top10'])
                calibration[k][alpha].append(row)
        if (index + 1) % 50 == 0:
            print('DEVELOPMENT_SCORED', index + 1, '/', len(development), flush=True)
    selected_alpha, curves, per_domain = {}, {}, {}
    for k in BUDGETS:
        if not development:
            raise ValueError('No usable development identities')
        alpha = max(ALPHAS, key=lambda value:(mean(calibration[k][value], 'b_ndcg'), -value))
        selected_alpha[str(k)] = alpha
        rows = calibration[k][alpha]
        detailed.extend(rows)
        curves[str(k)] = dict(
            users=len(rows), a_ndcg=mean(rows,'a_ndcg'), b_ndcg=mean(rows,'b_ndcg'),
            a_recall=mean(rows,'a_recall'), b_recall=mean(rows,'b_recall'),
            candidate_coverage=mean(rows,'candidate_covered'),
            covered_users=sum(r['candidate_covered'] for r in rows),
            average_candidate_count=mean(rows,'candidate_count'), alpha=alpha,
            target_popularity_fallback_users=sum(r['target_popularity_fallback'] for r in rows))
        per_domain[str(k)] = {d:{key:mean([r for r in rows if r['domain']==d],key)
            for key in ('a_ndcg','b_ndcg','a_recall','b_recall','candidate_covered')} for d in DOMAINS}
    reference = 'B' if curves['4']['b_ndcg'] > curves['4']['a_ndcg'] else 'A'
    key = reference.lower() + '_ndcg'
    r1 = np.asarray([r[key] for r in calibration[1][selected_alpha['1']]])
    r4 = np.asarray([r[key] for r in calibration[4][selected_alpha['4']]])
    delta = 0.1 * float(np.mean(r4))
    difference = r4 - r1
    rng = np.random.default_rng(20261111)
    boot = np.asarray([np.mean(difference[rng.integers(0,len(difference),len(difference))])
                       for _ in range(BOOTSTRAPS)])
    lower, upper = [float(v) for v in np.quantile(boot,[0.025,0.975])]
    planning_sd = max(float(np.std(v,ddof=1)) for v in (r1,r4,difference)) if len(r1)>1 else float('inf')
    zsum = NormalDist().inv_cdf(1-0.0125) + NormalDist().inv_cdf(0.8)
    required_n = math.ceil((zsum * planning_sd / delta)**2) if delta > 0 and math.isfinite(planning_sd) else None
    fresh_n = selection['confirmation_candidate_users']
    gates = dict(
        baseline_learning=delta > 0 and lower > delta,
        development_candidate_opportunity=all(curves[str(k)]['covered_users'] >= MIN_DEV_COVERED for k in (1,4)),
        fresh_users_in_both_domains=all(selection['confirmation_by_domain'].get(d,0)>0 for d in DOMAINS),
        planning_precision=required_n is not None and fresh_n >= required_n,
    )
    status = 'FEASIBILITY_PASS_REQUIRES_INFERENCE_PREFLIGHT' if all(gates.values()) else 'STOP_BEFORE_LLM'
    result = dict(schema='history-budget-feasibility-result-v1', status=status,
        development_users=len(development), fresh_confirmation_candidates=fresh_n,
        confirmation_by_domain=selection['confirmation_by_domain'],
        selected_alpha=selected_alpha, development_curves=curves, development_by_domain=per_domain,
        selected_direct_reference=reference, noninferiority_margin_absolute_ndcg=delta,
        baseline_history_gain=dict(mean=float(np.mean(difference)), ci95=[lower,upper]),
        planning=dict(sd_proxy=planning_sd, power=0.8, one_sided_alpha=0.0125,
                      required_users_proxy=required_n, available_users=fresh_n,
                      caveat=protocol['planning_variance_caveat']),
        gates=gates, failed_gates=[k for k,v in gates.items() if not v],
        confirmation_targets_scored=0, llm_calls=0, retraining_runs=0,
        development_metrics_are_exploratory=True,
        old_results_unchanged=True, elapsed_seconds=time.perf_counter()-start,
        finished_utc=datetime.now(timezone.utc).isoformat())
    write_rows(out / 'development_backend_rows.jsonl', detailed)
    write_new(out / 'development_alpha_calibration.json', {
        str(k):{str(alpha):mean(rows,'b_ndcg') for alpha,rows in values.items()}
        for k,values in calibration.items()})
    write_new(out / 'feasibility.json', result)
    write_new(out / 'DONE.json', dict(status=status, llm_calls=0, confirmation_targets_scored=0,
        output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(__import__('json').dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()

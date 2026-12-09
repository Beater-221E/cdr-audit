#!/usr/bin/env python3
"""Fit final SVD32 once, then audit fixed common50 full/masked scores."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
import sklearn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool, fit_cf
from personal_rec.evidence_coverage import (ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE,
    candidate_scores, compare_rankings, rank_items, select_mask_groups,
    state_intervention, within_tolerance)
from prepare_evidence_coverage import CUTOFF, DOMAINS, read, sha, write
from audit_evidence_coverage_state import aggregate


def verify_frozen_directory(directory):
    for name, expected in read(directory / 'DONE.json')['output_sha256'].items():
        assert sha(directory / name) == expected, ('Frozen input changed', name)


def train_or_load(prepared, backend):
    events = read(prepared / 'train_events.json')
    excluded = set(read(prepared / 'heldout_users.json'))
    training_users = {e['user_id'] for e in events}
    assert not training_users & excluded
    assert all(e['timestamp'] < CUTOFF for e in events)
    catalog = read(prepared / 'catalog.json')
    assert catalog == sorted({e['item_id'] for e in events})
    inputs = {str(prepared / n):sha(prepared / n) for n in
        ('train_events.json','catalog.json','heldout_users.json','manifest.json','protocol_snapshot.json')}
    if (backend / 'DONE.json').exists():
        verify_frozen_directory(backend)
        assert read(backend / 'manifest.json')['input_sha256'] == inputs
        tool = RankingTool.load(backend / 'cf.npz')
        print('Reusing final v7 checkpoint after all hash checks.', flush=True)
    else:
        if backend.exists() and any(backend.iterdir()):
            raise FileExistsError('Incomplete nonempty backend; never silently refit.')
        backend.mkdir(parents=True, exist_ok=True)
        protocol = dict(status='frozen_before_training', dimensions=32, seed=2026, n_iter=7,
            implementation='personal_rec.cf.fit_cf', hyperparameter_search=False,
            input_sha256=inputs, code_sha256={str(Path(__file__)):sha(__file__),
                'personal_rec/cf.py':sha('personal_rec/cf.py')},
            environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                sklearn=sklearn.__version__,openblas_num_threads=os.environ['OPENBLAS_NUM_THREADS'],
                omp_num_threads=os.environ['OMP_NUM_THREADS']),device='CPU',
            training_events=len(events),training_users=len(training_users),warm_items=len(catalog))
        write(backend / 'protocol.json', protocol)
        print('Training final SVD32:',len(events),'events,',len(training_users),'users,',len(catalog),'items',flush=True)
        start = time.perf_counter()
        tool = fit_cf(events, dimensions=32, seed=2026)
        assert tool.item_ids == catalog and tool.embeddings.shape[1] == 32
        tool.save(backend / 'cf.npz')
        manifest = dict(protocol,status='fitted_once',training_info=tool.training_info,
            elapsed_fit_seconds=time.perf_counter()-start,checkpoint_sha256=sha(backend/'cf.npz'),
            training_excluded_identity_count=len(excluded),training_excluded_identity_overlap=0)
        write(backend / 'manifest.json',manifest)
        write(backend / 'DONE.json',dict(status='completed_final_svd32_training',
            output_sha256={p.name:sha(p) for p in sorted(backend.iterdir()) if p.is_file() and p.name!='DONE.json'}))
        print('Final checkpoint frozen:',manifest['elapsed_fit_seconds'],'seconds',flush=True)
    return tool, excluded, training_users


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',default='runs/evidence_coverage_v7/prepared')
    p.add_argument('--backend',default='runs/evidence_coverage_v7/backend')
    p.add_argument('--output',default='runs/evidence_coverage_v7/scored')
    a=p.parse_args(); start=time.perf_counter()
    prepared,backend,out=Path(a.prepared),Path(a.backend),Path(a.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Scoring output must be empty; frozen artifacts are immutable.')
    verify_frozen_directory(prepared)
    assert read(prepared/'manifest.json')['version']=='evidence-coverage-v7-final-preparation-1'
    out.mkdir(parents=True,exist_ok=True)
    tool,excluded,training_users=train_or_load(prepared,backend)
    phases={phase:read(prepared/phase/'requests.json') for phase in ('development','confirmation_pool')}
    assert len(phases['development'])==96
    seen_users=set(); first_seen=read(prepared/'catalog_first_seen.json'); items=read(prepared/'items.json')
    raw,checks={},{}
    for phase,requests in phases.items():
        for q in requests:
            assert q['user_id'] not in seen_users
            seen_users.add(q['user_id'])
            assert q['user_id'] not in training_users and q['user_id'] in excluded
            h,candidates=q['history'],q['candidates']
            assert len(candidates)==len(set(candidates))==50 and q['target_id'] in candidates
            assert not set(candidates)&{e['item_id'] for e in h}
            assert all(e['timestamp']<q['target_timestamp'] for e in h+q['source_history'])
            assert all(first_seen[i]<CUTOFF and items[i]['domain']==q['target_domain'] for i in candidates)
            b=select_mask_groups(tool,h,q['user_id'],q['target_domain'])
            assert b==q['b_item_ids']==q['evidence_coverage_b_item_ids']
            assert q['b_history']==[e for e in h if e['item_id'] in b]
            state=state_intervention(tool,h,b); null=state_intervention(tool,h,[])
            assert state['a_event_indices'] and state['b_event_indices']
            assert any(h[i]['item_id'] in tool.index for i in state['a_event_indices'])
            scores={k:candidate_scores(tool,state[k],candidates) for k in ('full','masked','b','restored')}
            scores['null']=candidate_scores(tool,null['masked'],candidates)
            legacy=tool.user_state(h)
            legacy_scores=np.asarray([float(tool.embeddings[tool.index[i]]@legacy) for i in candidates])
            checks[q['id']]=dict(
                original_tool_full_state_within_tolerance=within_tolerance(state['full'],legacy),
                original_tool_full_scores_within_tolerance=within_tolerance(scores['full'],legacy_scores),
                original_tool_full_ranking_exact=rank_items(candidates,scores['full'])==rank_items(candidates,legacy_scores),
                vector_contribution_identity=within_tolerance(state['full']-state['masked'],state['b']),
                score_contribution_identity=within_tolerance(scores['full']-scores['masked'],scores['b']),
                restoration_state=within_tolerance(state['restored'],state['full']),
                restoration_scores=within_tolerance(scores['restored'],scores['full']),
                restoration_ranking_exact=rank_items(candidates,scores['restored'])==rank_items(candidates,scores['full']),
                null_state_exact=bool(np.array_equal(null['masked'],state['full'])),
                null_scores_exact=bool(np.array_equal(scores['null'],scores['full'])),
                null_ranking_exact=rank_items(candidates,scores['null'])==rank_items(candidates,scores['full']))
            raw[q['id']]=dict(state=state,scores=scores)
        print('Computed',phase,len(requests),'states and numerical controls',flush=True)
    finish(prepared,backend,out,phases,raw,checks,start)


def finish(prepared,backend,out,phases,raw,checks,start):
    calibration={}
    for domain in DOMAINS:
        values=np.concatenate([raw[q['id']]['scores']['full'] for q in phases['development'] if q['target_domain']==domain])
        sigma=float(np.std(values))
        calibration[domain]=dict(mu=float(np.mean(values)),sigma=sigma if sigma>=1e-12 else 1.0,
            unmodified_sigma=sigma,near_zero_sigma_replaced=sigma<1e-12,score_count=len(values),
            users=sum(q['target_domain']==domain for q in phases['development']))
    write(out/'score_calibration.json',calibration)
    failed_checks=[]
    for phase,requests in phases.items():
        records,states,rows={},{},[]
        for q in requests:
            rid,candidates=q['id'],q['candidates']; state,scores=raw[rid]['state'],raw[rid]['scores']
            cal=calibration[q['target_domain']]
            display={k:[float('%.6f'%((v-cal['mu'])/cal['sigma'])) for v in scores[k]] for k in ('full','masked','null','restored')}
            checks[rid]['null_display_scores_exact']=display['null']==display['full']
            checks[rid]['restoration_display_scores_exact']=display['restored']==display['full']
            for name,passed in checks[rid].items():
                if not passed: failed_checks.append(dict(request_id=rid,phase=phase,check=name))
            records[rid]=dict(request_id=rid,user_id=q['user_id'],domain=q['target_domain'],candidates=candidates,numerical_checks=checks[rid])
            for condition in ('full','masked','null','restored'):
                records[rid][condition]=dict(raw_scores=dict(zip(candidates,map(float,scores[condition]))),
                    display_scores=dict(zip(candidates,display[condition])),ranking=rank_items(candidates,scores[condition]),
                    display_rounding_tie_count=len(candidates)-len(set(display[condition])))
            states[rid]={k:state[k].tolist() for k in ('full','masked','b','restored')}
            states[rid].update(denominator=state['denominator'],b_item_ids=q['b_item_ids'],
                a_event_indices=state['a_event_indices'],b_event_indices=state['b_event_indices'])
            row=dict(request_id=rid,user_id=q['user_id'],target_domain=q['target_domain'],
                history_length=len(q['history']),warm_unique_history_length=q['warm_unique_history_length'],
                b_item_count=len(q['b_item_ids']),b_event_count=len(q['b_history']),oov_events=state['oov_events'],
                state_l2_change=float(np.linalg.norm(state['full']-state['masked'])),
                state_relative_l2_change=float(np.linalg.norm(state['full']-state['masked'])/max(np.linalg.norm(state['full']),1e-30)),
                restored_all_ranks_equal=checks[rid]['restoration_ranking_exact'],
                restored_display_scores_equal=checks[rid]['restoration_display_scores_exact'])
            row.update(compare_rankings(candidates,scores['full'],scores['masked'],q['target_id']))
            rows.append(row)
        summary=dict(users=len(requests),overall=aggregate(rows),
            by_domain={d:aggregate([r for r in rows if r['target_domain']==d]) for d in DOMAINS},
            stage='direct-tool state diagnostics; no v7 LLM inference or hypothesis result')
        write(out/phase/'scores.json',records)
        write(out/phase/'states.json',states)
        write(out/phase/'per_user.json',rows)
        write(out/phase/'summary.json',summary)
    numerical=dict(status='passed' if not failed_checks else 'failed',users=len(checks),
        tolerance=dict(absolute=ABSOLUTE_TOLERANCE,relative=RELATIVE_TOLERANCE),failed_checks=failed_checks,
        check_counts={k:sum(v[k] for v in checks.values()) for k in next(iter(checks.values()))},
        all_query_users_absent_from_training=True,same_candidates_across_all_states=True,
        actual_reader_payload_byte_checks='pending text preparation; score/ranking inputs are checked here')
    write(out/'numerical_checks.json',numerical)
    manifest=dict(version='evidence-coverage-v7-final-scoring-1',status=numerical['status'],
        protocol_version='evidence-coverage-v7-design-2',checkpoint_sha256=sha(backend/'cf.npz'),
        scoring_arithmetic='float64 weighting, accumulation and dot products; fixed full-history denominator',
        calibration='fixed per-domain affine from development full scores only; six decimal serialization',
        source_history_in_primary_state=False,seen_exclusion='complete target-domain history including B, matching target_only v5/v6',
        users_by_phase={k:len(v) for k,v in phases.items()},
        input_sha256={str(p):sha(p) for p in [prepared/'DONE.json',prepared/'development/requests.json',
            prepared/'confirmation_pool/requests.json',prepared/'items.json',backend/'cf.npz',backend/'manifest.json']},
        code_sha256={str(p):sha(p) for p in [Path(__file__),Path('personal_rec/cf.py'),Path('personal_rec/evidence_coverage.py'),
            Path('scripts/audit_evidence_coverage_state.py')]},new_api_calls=0,elapsed_seconds=time.perf_counter()-start)
    write(out/'manifest.json',manifest)
    assert not failed_checks,('Numerical control failure; inference blocked',failed_checks[:10])
    write(out/'DONE.json',dict(status='completed_final_checkpoint_scoring',
        output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='DONE.json'}))
    print(json.dumps(dict(output=str(out),checkpoint_sha256=manifest['checkpoint_sha256'],
        users_by_phase=manifest['users_by_phase'],numerical_checks=numerical),indent=2),flush=True)


if __name__=='__main__':
    main()

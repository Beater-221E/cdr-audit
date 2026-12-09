#!/usr/bin/env python3
"""Offline-only symmetric fact/state crossover on frozen, disjoint identities.

No API calls, target ranks, relevance metrics, selection by scores, or v7 writes.
Output is committed only after validation; identical reruns verify all hashes.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np
from personal_rec.cf import RankingTool
from personal_rec.evidence_coverage import candidate_scores, state_intervention, within_tolerance
from prepare_evidence_coverage_text import render_facts, item_text, count_tokens

BLOCK_SEED = 'evidence-complement-v8-blocks-20261108'
SCHEMA = 'evidence-complement-v8-offline-preparation-1'
CELL_GRID = [
    {'cell_id': 'TA_none', 'state': 'TA', 'memory': None, 'coverage': 'none'},
    {'cell_id': 'TA_MA', 'state': 'TA', 'memory': 'MA', 'coverage': 'covered'},
    {'cell_id': 'TA_MB', 'state': 'TA', 'memory': 'MB', 'coverage': 'omitted'},
    {'cell_id': 'TB_none', 'state': 'TB', 'memory': None, 'coverage': 'none'},
    {'cell_id': 'TB_MA', 'state': 'TB', 'memory': 'MA', 'coverage': 'omitted'},
    {'cell_id': 'TB_MB', 'state': 'TB', 'memory': 'MB', 'coverage': 'covered'},
]


def read(path):
    return json.loads(Path(path).read_text())


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        handle.write('\n')


def verify_frozen(directory):
    done = read(directory / 'DONE.json')
    for relative, expected in done['output_sha256'].items():
        if sha(directory / relative) != expected:
            raise ValueError(f'Frozen input/output changed: {directory / relative}')


def select_blocks(history, user_id, domain, warm_ids):
    """No target, candidates, metadata or scores can enter this selection API."""
    if any(e['user_id'] != user_id or e['domain'] != domain for e in history):
        raise ValueError('One native identity and target domain required.')
    groups = {e['item_id'] for e in history if e['item_id'] in warm_ids}
    if len(groups) < 2:
        raise ValueError('At least two distinct warm groups required.')
    ordered = sorted(groups, key=lambda item: (
        hashlib.sha256('|'.join((BLOCK_SEED, user_id, domain, item)).encode()).hexdigest(), item))
    k = min(3, len(ordered) // 2)
    return {'A': ordered[:k], 'B': ordered[k:2*k], 'R_warm': ordered[2*k:]}


def fact_memory(q, group, items, tokenizer):
    selected = [e for e in q['history'] if e['item_id'] in set(group)]
    # A whitelist ensures the legacy serializer never receives candidates/target.
    evidence = {'history': q['history'], 'target_timestamp': q['target_timestamp'],
                'b_item_ids': group, 'b_history': selected}
    text, provenance = render_facts(evidence, items, tokenizer, event_budget=96)
    return {'text': text, 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'reference_tokens': count_tokens(tokenizer, text), 'item_ids': group,
            'history_event_indices': [i for i,e in enumerate(q['history']) if e['item_id'] in set(group)],
            'event_provenance': provenance}


def resolve_cell(case, cell):
    """Materialize shared references for audits; never includes held-out labels."""
    return {'candidate_ids': case['candidate_ids'], 'aliases': case['aliases'],
            'candidate_text': case['candidate_text'],
            'display_scores': case['scores'][cell['state']]['display'],
            'memory': '' if cell['memory'] is None else case['memories'][cell['memory']]['text']}


def make_case(q, tool, items, tokenizer, calibration, phase):
    history, candidates = q['history'], q['candidates']
    if len(candidates) != 50 or len(set(candidates)) != 50:
        raise ValueError('Exactly 50 distinct fixed candidates required.')
    if q['target_id'] not in candidates or set(candidates) & {e['item_id'] for e in history}:
        raise ValueError('Target/candidate-history audit failed.')
    if any(e['timestamp'] >= q['target_timestamp'] for e in history + q.get('source_history', [])):
        raise ValueError('Future or equal-time history.')
    if any(e['user_id'] != q['user_id'] for e in q.get('source_history', [])):
        raise ValueError('Source history does not share native identity.')
    if any(item not in tool.index or items[item]['domain'] != q['target_domain'] for item in candidates):
        raise ValueError('Candidates must be warm target-domain items.')
    blocks = select_blocks(history, q['user_id'], q['target_domain'], tool.index)
    a, b = set(blocks['A']), set(blocks['B'])
    intervention_a = state_intervention(tool, history, blocks['B'])
    intervention_b = state_intervention(tool, history, blocks['A'])
    states = {'full': intervention_a['full'], 'TA': intervention_a['masked'],
              'TB': intervention_b['masked'], 'restored_TA': intervention_a['restored'],
              'restored_TB': intervention_b['restored'],
              'contribution_A': intervention_b['b'], 'contribution_B': intervention_a['b']}
    if not np.array_equal(states['full'], intervention_b['full']):
        raise AssertionError('Full state depends on removed block.')
    scores = {}
    cal = calibration[q['target_domain']]
    if not np.isfinite([cal['mu'], cal['sigma']]).all() or cal['sigma'] <= 0:
        raise ValueError('Invalid frozen score calibration.')
    for name, state in states.items():
        raw = candidate_scores(tool, state, candidates)
        scores[name] = {'raw': raw.tolist()}
        if not name.startswith('contribution_'):
            scores[name]['display'] = [float('%.6f' % ((v-cal['mu'])/cal['sigma'])) for v in raw]
    memories = {'MA': fact_memory(q, blocks['A'], items, tokenizer),
                'MB': fact_memory(q, blocks['B'], items, tokenizer)}
    aliases = {item: f'C{i+1:02d}' for i,item in enumerate(candidates)}
    if q.get('candidate_aliases', aliases) != aliases:
        raise ValueError('Inherited aliases changed.')
    natural = []
    for index, event in enumerate(history):
        if event['item_id'] not in tool.index:
            metadata = items.get(event['item_id'], {})
            natural.append({'history_event_index': index, 'item_id': event['item_id'],
                'timestamp': event['timestamp'], 'domain': event['domain'], 'rating': event['rating'],
                'metadata_available': event['item_id'] in items,
                'field_available': {key: bool(metadata.get(key)) for key in ('title','categories','brand')},
                'metadata_sha256': object_hash(metadata)})
    case = {'request_id': q['id'], 'user_id': q['user_id'], 'phase': phase,
        'domain': q['target_domain'], 'request': q['request'], 'query_timestamp': q['target_timestamp'],
        'source_request_sha256': object_hash(q), 'history': history,
        'source_history': q.get('source_history', []),
        'history_sha256': object_hash(history), 'source_history_sha256': object_hash(q.get('source_history', [])),
        'blocks': blocks, 'block_group_count': len(a),
        'R_event_indices': [i for i,e in enumerate(history) if e['item_id'] not in a | b],
        'candidate_ids': candidates, 'candidate_pool_sha256': object_hash(candidates),
        'aliases': aliases, 'candidate_text': {i: item_text(items[i]) for i in candidates},
        'denominator': intervention_a['denominator'], 'states': {k:v.tolist() for k,v in states.items()},
        'scores': scores, 'memories': memories, 'natural_oov_history': natural,
        'natural_oov_eligible': any(e['field_available']['title'] for e in natural)}
    checks = {'equal_nonempty_disjoint_blocks': bool(a) and len(a)==len(b) and not bool(a & b),
        'all_warm_groups_partitioned': a | b | set(blocks['R_warm']) == {e['item_id'] for e in history if e['item_id'] in tool.index},
        'fixed_full_denominator': case['denominator']==intervention_b['denominator']==len(history),
        'restoration_TA_vector': within_tolerance(states['restored_TA'],states['full']),
        'restoration_TB_vector': within_tolerance(states['restored_TB'],states['full']),
        'restoration_TA_scores': within_tolerance(scores['restored_TA']['raw'],scores['full']['raw']),
        'restoration_TB_scores': within_tolerance(scores['restored_TB']['raw'],scores['full']['raw']),
        'restoration_TA_display': scores['restored_TA']['display']==scores['full']['display'],
        'restoration_TB_display': scores['restored_TB']['display']==scores['full']['display'],
        'A_contribution_identity': within_tolerance(states['full']-states['TB'],states['contribution_A']),
        'B_contribution_identity': within_tolerance(states['full']-states['TA'],states['contribution_B']),
        'crossover_same_MA_bytes': resolve_cell(case,CELL_GRID[1])['memory']==resolve_cell(case,CELL_GRID[4])['memory'],
        'crossover_same_MB_bytes': resolve_cell(case,CELL_GRID[2])['memory']==resolve_cell(case,CELL_GRID[5])['memory'],
        'candidate_identity_all_cells': all(resolve_cell(case,cell)['candidate_ids']==candidates and resolve_cell(case,cell)['aliases']==aliases for cell in CELL_GRID),
        'all_selected_repeat_events_retained': all(len(memories[name]['event_provenance'])==sum(e['item_id'] in set(blocks[group]) for e in history) for name,group in (('MA','A'),('MB','B')))}
    if not all(checks.values()):
        raise AssertionError({k:v for k,v in checks.items() if not v})
    case['validation'] = checks
    return case


def aggregate(cases):
    return {'users': len(cases), 'domain_counts': dict(Counter(c['domain'] for c in cases)),
        'block_group_counts': dict(Counter(c['block_group_count'] for c in cases)),
        'natural_oov_users': sum(c['natural_oov_eligible'] for c in cases),
        'natural_oov_events': sum(len(c['natural_oov_history']) for c in cases),
        'source_history_users': sum(bool(c['source_history']) for c in cases),
        'fact_events': {name: sum(len(c['memories'][name]['event_provenance']) for c in cases) for name in ('MA','MB')},
        'fact_reference_tokens': {name: sum(c['memories'][name]['reference_tokens'] for c in cases) for name in ('MA','MB')},
        'metadata_clipped_events': sum(p['metadata_clipped'] for c in cases for m in c['memories'].values() for p in m['event_provenance']),
        'checks_passed': {name: sum(c['validation'][name] for c in cases) for name in cases[0]['validation']},
        'core_cells': len(cases)*len(CELL_GRID), 'new_api_calls': 0, 'quality_metrics_computed': False}


def resume_verified(out, signature):
    if not (out/'DONE.json').exists():
        raise FileExistsError('Nonempty/incomplete output; use a new directory.')
    verify_frozen(out)
    manifest=read(out/'manifest.json')
    if manifest['signature'] != signature:
        raise ValueError('Frozen code/input/protocol/config changed; use a new output directory.')
    return read(out/'validation.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v7-root',default=str(ROOT/'runs/evidence_coverage_v7'))
    parser.add_argument('--output',default=str(ROOT/'runs/evidence_complement_v8/prepared'))
    parser.add_argument('--protocol',default=str(ROOT/'configs/evidence_complement_v8_protocol.json'))
    parser.add_argument('--model-path',default=str(ROOT/'data/models/Qwen2.5-7B-Instruct'))
    args=parser.parse_args()
    base,out,protocol,model=map(lambda p:Path(p).resolve(),(args.v7_root,args.output,args.protocol,args.model_path))
    if not out.is_relative_to(ROOT/'runs/evidence_complement_v8'):
        raise ValueError('Output must be inside runs/evidence_complement_v8.')
    prep,backend,scored=base/'prepared',base/'backend',base/'scored'
    verify_frozen(prep);verify_frozen(backend)
    scored_done=read(scored/'DONE.json')
    for name in ('numerical_checks.json','score_calibration.json','manifest.json'):
        if sha(scored/name)!=scored_done['output_sha256'][name]:
            raise ValueError('Frozen numerical audit/calibration changed: '+name)
    audit=read(scored/'numerical_checks.json');scoring_manifest=read(scored/'manifest.json')
    if audit.get('status')!='passed' or audit.get('failed_checks') or not audit.get('all_query_users_absent_from_training'):
        raise ValueError('Inherited exclusion/numerical audit is not valid.')
    if scoring_manifest['checkpoint_sha256']!=sha(backend/'cf.npz'):
        raise ValueError('Scoring audit checkpoint mismatch.')
    # Audit provenance must bind the complete old development + fresh pool.
    for relative,expected in scoring_manifest['input_sha256'].items():
        path=ROOT/relative
        if sha(path)!=expected:raise ValueError('Inherited audit input changed: '+relative)
    inputs=[prep/'DONE.json',prep/'manifest.json',prep/'development/requests.json',
        prep/'confirmation_pool/requests.json',prep/'confirmation_v3/requests.json',prep/'catalog.json',
        prep/'items.json',prep/'heldout_users.json',prep/'prior_evaluated_users.json',
        backend/'DONE.json',backend/'cf.npz',backend/'manifest.json',
        scored/'DONE.json',scored/'manifest.json',scored/'numerical_checks.json',scored/'score_calibration.json']
    tokenfiles=[p for p in sorted(model.iterdir()) if p.name in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json')]
    inputs+=tokenfiles
    if protocol.exists():inputs.append(protocol)
    codes=[Path(__file__),ROOT/'scripts/test_evidence_complement_v8.py',
        ROOT/'personal_rec/cf.py',ROOT/'personal_rec/evidence_coverage.py',
        ROOT/'scripts/prepare_evidence_coverage_text.py',ROOT/'scripts/run_memory_boundary_api.py']
    signature={'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},
        'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in codes},
        'configuration':{'schema':SCHEMA,'block_seed':BLOCK_SEED,'event_budget':96,
            'protocol_present':protocol.exists(),'model_path':str(model),
            'development':'reuse_existing96','confirmation':'all_fresh2563_minus_selected2000'}}
    if out.exists():
        print(json.dumps({'status':'verified_existing_frozen_output','validation':resume_verified(out,signature)},indent=2));return
    development=read(prep/'development/requests.json');pool=read(prep/'confirmation_pool/requests.json')
    selected=read(prep/'confirmation_v3/requests.json');selected_users={q['user_id'] for q in selected}
    reserve=[q for q in pool if q['user_id'] not in selected_users]
    development_users={q['user_id'] for q in development};reserve_users={q['user_id'] for q in reserve}
    prior=set(read(prep/'prior_evaluated_users.json'));bank=set(read(prep/'heldout_users.json'))
    if len(pool)!=2563 or len(selected)!=2000 or len(selected_users)!=2000:
        raise ValueError('Frozen selection count mismatch.')
    if len(development)!=96 or len(development_users)!=96 or len(reserve)!=563 or len(reserve_users)!=563:
        raise ValueError('Expected unique development96 + reserve563.')
    if reserve_users&(development_users|prior|selected_users) or not (development_users|reserve_users)<=bank:
        raise ValueError('Identity exclusion audit failed.')
    tool=RankingTool.load(backend/'cf.npz')
    if set(tool.item_ids)!=set(read(prep/'catalog.json')):raise ValueError('Catalog/checkpoint mismatch.')
    items=read(prep/'items.json');calibration=read(scored/'score_calibration.json')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    phases={};labels={}
    for phase,qs in (('development',development),('confirmation_reserve',reserve)):
        phases[phase]=[]
        for q in qs:
            phases[phase].append(make_case(q,tool,items,tokenizer,calibration,phase))
            labels[q['id']]={'target_id':q['target_id'],'target_timestamp':q['target_timestamp'],'target_rating':q['target_rating']}
        print('Prepared offline',phase,len(qs),'users; no quality metrics/API',flush=True)
    validation={phase:aggregate(cases) for phase,cases in phases.items()}
    if validation['confirmation_reserve']['natural_oov_users']!=127:raise AssertionError('Expected127 natural OOV users.')
    # Do not publish against inputs/code changed during preparation.
    if protocol.exists()!=signature['configuration']['protocol_present']:
        raise ValueError('Protocol appeared/disappeared during preparation; rerun before publication.')
    for group in ('input_sha256','code_sha256'):
        for relative,expected in signature[group].items():
            if sha(ROOT/relative)!=expected:
                raise ValueError('Input/code changed during preparation: '+relative)
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.prepared-building-',dir=out.parent))
    # Only a complete, validated staging directory is published; failed partials
    # remain separately named and are never mistaken for a frozen preparation.
    for phase,cases in phases.items():write_new(stage/(phase+'.json'),cases)
    write_new(stage/'labels.json',labels)
    write_new(stage/'cell_grid.json',{'schema':SCHEMA,'cells':CELL_GRID,
        'state_definitions':{'TA':'full minus B = R+A','TB':'full minus A = R+B'},
        'baseline_states':['full','restored_TA','restored_TB'],
        'reader_does_not_receive':['coverage label','state label','target_id','block selection seed'],
        'phase_files':{phase:phase+'.json' for phase in phases}})
    write_new(stage/'score_calibration.json',calibration)
    write_new(stage/'validation.json',validation)
    if protocol.exists():write_new(stage/'protocol_snapshot.json',read(protocol))
    manifest={'schema':SCHEMA,'status':'offline_prepared_no_API_no_effect_analysis',
        'created_utc':datetime.now(timezone.utc).isoformat(),'signature':signature,
        'protocol_status':'captured_addendum_protocol' if protocol.exists() else 'protocol_pending',
        'population':{'development':96,'fresh_confirmation_reserve':563,'fresh_split_performed':False},
        'training_exclusion_proof':'All identities in unchanged frozen exclusion bank; complete v7 pool/development absence audit and checkpoint/input hashes verified.',
        'arithmetic':'float64; same full-history denominator; fixed v7 domain affine calibration; six decimals',
        'selection':'hash warm item groups; first k A, next k B, rest R; k=min(3,floor(m/2)); candidate/target blind',
        'facts':'exact shared MA/MB bytes across states; v7 serializer; all repeat events kept; no synthetic facts',
        'natural_OOV':'target-domain strict-prefix items absent from checkpoint, metadata availability recorded; not artificially removed',
        'environment':{'python':platform.python_version(),'numpy':np.__version__},
        'target_labels_separate':True,'new_api_calls':0,'effect_metrics_computed':False,
        'analysis_or_power_finalized':False}
    write_new(stage/'manifest.json',manifest)
    write_new(stage/'DONE.json',{'status':'completed_offline_preparation',
        'output_sha256':{p.name:sha(p) for p in sorted(stage.iterdir()) if p.is_file()}})
    # A second writer cannot replace a complete nonempty output directory.
    if out.exists():raise FileExistsError('Output appeared concurrently; staging preserved.')
    stage.rename(out)
    print(json.dumps({'output':str(out),'validation':validation},indent=2))


if __name__=='__main__':main()

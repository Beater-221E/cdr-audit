#!/usr/bin/env python3
"""V8 development precision freeze and independently validated reserve analysis."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import html
import json
import math
from pathlib import Path
from statistics import NormalDist
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import run_evidence_complement_api as runner
from report_evidence_coverage import bootstrap, holm, contribution

read, write, sha, digest = runner.read, runner.write, runner.sha, runner.digest


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def rng_for(name, seed=2026110808):
    return np.random.default_rng(int(hashlib.sha256(f'{seed}|{name}'.encode()).hexdigest()[:16], 16))


def recompute_metrics(ranking, target):
    return runner.v7.shared.metrics(ranking, target)


def validate_prediction(row, case, call, phase, config_hash, writer=None):
    """Verify physical linkage, parsing, fallback and costs before reading quality."""
    identity = call['identity']
    for key, value in dict(phase=phase, user_id=case['user_id'], request_id=case['request_id'],
                           domain=case['domain'], config_sha256=config_hash, stage='reader').items():
        if identity.get(key) != value:
            raise ValueError('Reader physical identity mismatch: ' + key)
    if row['config_sha256'] != config_hash or row['messages_sha256'] != digest(call['request']['messages']):
        raise ValueError('Logical payload/config mismatch')
    if row['response'] != call['text'] or row['canonical_payload_sha256'] != call['request_sha256']:
        raise ValueError('Logical response differs from adopted physical call')
    if call['response_path'] is not None and (not call['usage_complete'] or call['reasoning_tokens'] != 0):
        raise ValueError('Unverifiable provider usage/reasoning')
    aliases, error, fmt = runner.v7.shared.strict_ranking(call['text'], list(case['aliases'].values()))
    reader_valid = call['status'] == 'ok' and aliases is not None and call['finish_reason'] in ('stop','length')
    valid = reader_valid
    state = row['method'].split('_', 1)[0]
    if row['method'].endswith('_summary'):
        if writer is None or row['writer_call_id'] != writer['call_id']:
            raise ValueError('Missing physical summary writer')
        if writer['identity']['stage'] != 'writer' or writer['identity']['request_id'] != case['request_id']:
            raise ValueError('Writer physical identity mismatch')
        writer_valid = writer['status'] == 'ok' and writer['finish_reason'] in ('stop','length') and bool(writer['text'].strip())
        if row['writer_valid'] != writer_valid:
            raise ValueError('Writer validity mismatch')
        valid = valid and writer_valid
        if not writer_valid and row['fallback_policy'] != 'unavailable_summary_uses_own_state_cached_none':
            raise ValueError('Invalid summary fallback policy')
        for key in ('input_tokens','output_tokens','reasoning_tokens','unknown_cost_attempts'):
            if row['writer_' + key] != writer[key]:
                raise ValueError('Writer token accounting mismatch')
    expected_rank = [dict((a,i) for i,a in case['aliases'].items())[a] for a in aliases] if reader_valid else runner.raw_rank(case,state)[:10]
    if row['ranking'] != expected_rank or row['valid'] != valid or row['fallback_used'] != (not valid):
        raise ValueError('Ranking/validity/fallback mismatch')
    if len(row['ranking']) != 10 or len(set(row['ranking'])) != 10 or not set(row['ranking']) <= set(case['candidate_ids']):
        raise ValueError('Ranking is not 10 distinct allowed candidates')
    for key in ('input_tokens','output_tokens','reasoning_tokens','unknown_cost_attempts','usage_complete'):
        if row[key] != call[key]:
            raise ValueError('Reader token accounting mismatch')


def validated_data(args, phase, require_all=False):
    prepared, api = Path(args.prepared), Path(args.api)
    runner.verify_frozen(prepared)
    cases = read(prepared/('development.json' if phase=='development' else 'confirmation_reserve.json'))
    labels = read(prepared/'labels.json')
    by_id = {case['request_id']: case for case in cases}
    config = read(api/'config.json')
    if sha(prepared/'DONE.json')!=config['prepared_done_sha256'] or sha(prepared/'manifest.json')!=config['prepared_manifest_sha256']:
        raise ValueError('Prepared data/labels differ from frozen inference configuration')
    if config['overlay_sha256'] != sha(args.overlay):
        raise ValueError('Frozen inference overlay changed')
    for relative, expected in config['code_sha256'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError('Frozen scientific code changed: ' + relative)
    for relative,expected in config['reference_tokenizer_sha256'].items():
        if sha(ROOT/relative)!=expected:raise ValueError('Frozen reference tokenizer changed')
    if read(api/'provider_identity.json') != config['provider_identity']:
        raise ValueError('Provider identity differs from frozen verified v7 identity')
    assets, assets_hash = runner.load_assets(args.assets,cases) if args.assets else ({},None)
    if require_all:
        suite_names=['all'] if (api/phase/'run_all_DONE.json').exists() else ['core','competitive','natural']
        for suite in suite_names:
            done=read(api/phase/f'run_{suite}_DONE.json')
            expected_rows=sum(len(runner.methods_for(case,suite)) for case in cases)
            if not done.get('ready') or done.get('config_sha256')!=digest(config) or done.get('logical_rows')!=expected_rows:
                raise ValueError('All scheduled inference suites must pass completion/validity before analysis')
        for suite in ('competitive','natural'):
            manifests=[api/phase/'inputs_all.json', api/phase/f'inputs_{suite}.json']
            matching=[read(path) for path in manifests if path.exists()]
            if not matching or not all(item['assets_sha256']==assets_hash and item['config_sha256']==digest(config) for item in matching):
                raise ValueError('Baseline assets differ from frozen phase input manifest')
    calls = {row['call_id']: row for row in load_jsonl(api/'call_results.jsonl')}
    rows = load_jsonl(api/phase/'predictions.jsonl')
    memory_path=api/phase/'memories.jsonl'
    memories={row['request_id']:row for row in load_jsonl(memory_path)} if memory_path.exists() else {}
    tokenizer=None
    if any(row['method'].endswith('_summary') for row in rows):
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'data/models/Qwen2.5-7B-Instruct'),local_files_only=True)
    index = {}
    for row in rows:
        if row['request_id'] not in by_id:
            raise ValueError('Prediction outside declared cohort')
        key = (row['request_id'], row['method'])
        if key in index:
            raise ValueError('Duplicate logical prediction')
        case = by_id[row['request_id']]
        call = calls[row['call_id']]
        writer=calls.get(row.get('writer_call_id'))
        validate_prediction(row, case, call, phase, digest(config), writer)
        for physical,cap in ((call,256),(writer,128)):
            if physical is None:continue
            if physical['response_path'] is not None and (not physical['usage_complete'] or physical['reasoning_tokens']!=0):
                raise ValueError('Physical reader/writer usage or reasoning is unverifiable')
            expected_payload=dict(model=config['model'],messages=physical['request']['messages'],temperature=0.,
                max_tokens=cap,stream=False,chat_template_kwargs={'enable_thinking':False})
            if physical['request'] != expected_payload:
                raise ValueError('Physical generation settings differ from frozen reader/writer')
            if physical['response_path'] is not None and dict(model=physical['api_model_returned'],system_fingerprint=physical['system_fingerprint']) != config['provider_identity']:
                raise ValueError('Physical response provider identity changed')
        memory=None
        actual_method=row['method']
        if actual_method.endswith('_summary'):
            memory=memories[case['request_id']]
            source=assets[case['request_id']]['memories']['coverage_relevance']
            if writer['request']['messages'] != runner.writer_messages(source['text']):
                raise ValueError('Writer payload differs from frozen same-source facts')
            rebuilt=runner.summary_row(case,source,writer,tokenizer)
            if memory != rebuilt:
                raise ValueError('Saved summary differs from deterministic adopted writer processing')
            if not memory['valid']:
                actual_method='TA_none'
        material=runner.make_case(case,assets,actual_method,memory)
        if call['request']['messages'] != material['messages']:
            raise ValueError('Physical reader payload differs from frozen state/candidates/memory')
        for field in ('memory_sha256','candidate_pool_sha256','candidate_payload_sha256','history_length','tool_state'):
            if row[field] != material[field]:
                raise ValueError('Logical frozen material differs: '+field)
        target = labels[case['request_id']]['target_id']
        if target not in case['candidate_ids']:
            raise ValueError('Held-out target not in candidate pool')
        index[key] = dict(row, **recompute_metrics(row['ranking'], target))
    for case in cases:
        for method in runner.methods_for(case, 'all' if require_all else 'core'):
            if (case['request_id'], method) not in index:
                raise ValueError('Missing scheduled prediction: ' + case['request_id'] + '/' + method)
    if require_all:
        for row in runner.direct_rows(cases, assets):
            case = by_id[row['request_id']]
            index[row['request_id'], row['method']] = dict(row, **recompute_metrics(row['ranking'], labels[case['request_id']]['target_id']))
        for method in ('direct_full','direct_content_full','direct_cf_content_full'):
            if any((case['request_id'],method) not in index for case in cases):
                raise ValueError('Missing required same-information backend comparator: ' + method)
    return cases, index, calls, config


def contrast(cases, index, weights, metric='ndcg_at_10'):
    return np.asarray([sum(weight*index[case['request_id'], method][metric] for method,weight in weights.items()) for case in cases])


def normal_power(n, sigma, effect=.02, alpha=.025):
    if sigma <= 0:
        return None
    normal = NormalDist()
    z = normal.inv_cdf(1-alpha/2)
    shift = effect*math.sqrt(n)/sigma
    return normal.cdf(-z-shift) + 1-normal.cdf(z-shift)


def precision_freeze(args):
    cases, index, calls, config = validated_data(args,'development',True)
    if len(cases) != 96:
        raise ValueError('Expected fixed 96-user development')
    core = [index[case['request_id'], method] for case in cases for method in runner.CORE]
    valid_fraction = sum(row['valid'] for row in core)/len(core)
    if valid_fraction < .95 or not all(row['usage_complete'] for row in core):
        raise ValueError('Development valid response/usage gate failed')
    overlay = read(args.overlay)
    domains = np.asarray([case['domain'] for case in cases])
    reserve = read(Path(args.prepared)/'confirmation_reserve.json')
    counts = Counter(case['domain'] for case in reserve)
    n = len(reserve)
    if n != 563:
        raise ValueError('Expected exactly the untouched 563-user reserve')
    planning = {}
    normal = NormalDist()
    for name, weights in overlay['statistical_families']['core'].items():
        values = contrast(cases,index,weights)
        by_domain = {domain: values[domains==domain] for domain in sorted(set(domains))}
        effective_variance = sum(counts[domain]/n * float(group.var(ddof=1)) for domain,group in by_domain.items())
        rng = rng_for('power-variance-' + name)
        draws = np.zeros(10000)
        for domain, group in by_domain.items():
            bootstrap_values = group[rng.integers(0,len(group),size=(10000,len(group)))]
            draws += counts[domain]/n * bootstrap_values.var(axis=1,ddof=1)
        upper_sd = float(np.sqrt(np.quantile(draws,.95)))
        required_n = math.ceil(((normal.inv_cdf(1-.025/2)+normal.inv_cdf(.8))*upper_sd/.02)**2) if upper_sd else None
        planning[name] = dict(development_variance=float(effective_variance),
            development_domain_variances={domain:float(group.var(ddof=1)) for domain,group in by_domain.items()},
            bootstrap_upper95_sd=upper_sd, planning_effect=.02, conservative_per_test_alpha=.025,
            required_n_for_80pct=required_n, available_n=n, power_at_available_n=normal_power(n,upper_sd),
            planned95_halfwidth=1.96*upper_sd/math.sqrt(n), variance_only_no_effect_mean_or_sign=True)
    value = dict(schema='evidence-complement-v8-reserve-freeze-1', frozen_utc=datetime.now(timezone.utc).isoformat(),
        overlay_sha256=sha(args.overlay), api_config_sha256=digest(config),
        development_predictions_sha256=sha(Path(args.api)/'development/predictions.jsonl'),
        baseline_done_sha256=sha(Path(args.assets).parent/'DONE.json'),
        prepared_reserve_sha256=sha(Path(args.prepared)/'confirmation_reserve.json'),
        request_ids=[case['request_id'] for case in reserve], users=n, domain_counts=dict(counts),
        natural_oov_users=sum(case['natural_oov_eligible'] for case in reserve),
        sample_rule='All available 563 untouched users fixed prospectively; variance only audits attainable precision/power, not selecting by favorable effects.',
        development_valid_fraction=valid_fraction, planning=planning, formal_effects_inspected=False,
        caution='The reserve and natural-OOV subset may be underpowered; no retrospective method/budget selection.')
    path = Path(args.output)
    if path.exists():
        old = read(path)
        old_without_time = {k:v for k,v in old.items() if k!='frozen_utc'}
        new_without_time = {k:v for k,v in value.items() if k!='frozen_utc'}
        if old_without_time != new_without_time:
            raise ValueError('Existing reserve freeze differs')
        print('VERIFIED existing reserve freeze', n, 'users', flush=True)
    else:
        write(path,value)
        print(json.dumps(dict(status='reserve_frozen',users=n,planning=planning)),flush=True)


def costs(rows):
    output = {}
    for field in ('input_tokens','output_tokens','writer_input_tokens','writer_output_tokens'):
        known = [row[field] for row in rows if isinstance(row.get(field),(int,float))]
        unknown_attempt_field='writer_unknown_cost_attempts' if field.startswith('writer_') else 'unknown_cost_attempts'
        unknown_attempt_rows=sum(row.get(unknown_attempt_field,0)>0 for row in rows)
        all_complete=len(known)==len(rows) and unknown_attempt_rows==0
        output['mean_when_known_' + field] = sum(known)/len(known) if known else None
        output['mean_all_if_complete_' + field] = sum(known)/len(rows) if all_complete and rows else None
        output['mean_' + field] = output['mean_all_if_complete_' + field]
        output['unknown_' + field + '_rows'] = len(rows)-len(known)
        output['unknown_attempt_' + field + '_rows'] = unknown_attempt_rows
    output['unknown_attempts'] = sum(row.get('unknown_cost_attempts',0)+row.get('writer_unknown_cost_attempts',0) for row in rows)
    return output


def method_summary(cases,index):
    rows=[]
    methods = sorted({method for rid,method in index})
    for method in methods:
        selected = [index[case['request_id'],method] for case in cases if (case['request_id'],method) in index]
        if not selected:
            continue
        rows.append(dict(method=method, users=len(selected), ndcg_at_10=float(np.mean([row['ndcg_at_10'] for row in selected])),
            recall_at_10=float(np.mean([row['recall_at_10'] for row in selected])),
            valid_fraction=sum(row['valid'] for row in selected)/len(selected),
            empty_memory_users=sum(row.get('empty_memory',False) for row in selected),
            summary_reference_clipped_users=sum(row.get('writer_reference_budget_clipped',False) for row in selected),
            **costs(selected)))
    return rows


def family_results(name, specs, cases, index, stats):
    names=list(specs)
    matrix=np.column_stack([contrast(cases,index,specs[key]) for key in names])
    domains=[case['domain'] for case in cases]
    result=bootstrap(matrix,domains,stats['pvalue_bootstraps'],rng_for(name+'-p'),studentized=True)
    intervals=bootstrap(matrix,domains,stats['confidence_bootstraps'],rng_for(name+'-ci'))
    adjusted=holm(result['p'].tolist())
    rows=[]
    for j,key in enumerate(names):
        weights=specs[key]
        valid=np.asarray([all(index[case['request_id'],method]['valid'] for method in weights) for case in cases])
        x=matrix[:,j]
        common=None
        valid_cases=[case for case,okay in zip(cases,valid) if okay]
        valid_domains=Counter(case['domain'] for case in valid_cases)
        if len(valid_cases)>=2 and min(valid_domains.values(),default=0)>=2:
            common_boot=bootstrap(x[valid],[case['domain'] for case in valid_cases],stats['confidence_bootstraps'],rng_for(name+'-'+key+'-common'))
            common=dict(users=len(valid_cases),mean=float(x[valid].mean()),ci95=common_boot['ci'][0].tolist())
        rdelta=contrast(cases,index,weights,'recall_at_10')
        item=contribution(x,valid)
        item.update(family=name,contrast=key,users=len(cases),weights=weights,metric='ndcg_at_10',
            mean=float(result['mean'][j]),ci95=intervals['ci'][j].tolist(),p=float(result['p'][j]),
            holm_p=float(adjusted[j]),positive_corrected=bool(result['mean'][j]>0 and adjusted[j]<.05),
            recall_delta=float(rdelta.mean()),common_valid_sensitivity=common)
        rows.append(item)
    return rows


def physical_costs(api):
    attempts=load_jsonl(Path(api)/'calls.jsonl')
    terminal=load_jsonl(Path(api)/'call_results.jsonl')
    phases={}
    for phase in ('development','confirmation'):
        selected=[row for row in attempts if row.get('phase')==phase]
        phases[phase]=dict(physical_calls=sum(row.get('phase')==phase for row in terminal),attempts=len(selected),
            known_input_tokens=sum(row['input_tokens'] for row in selected if row.get('input_tokens') is not None),
            known_output_tokens=sum(row['output_tokens'] for row in selected if row.get('output_tokens') is not None),
            unknown_cost_attempts=sum(not row.get('usage_known',False) for row in selected))
    return dict(phases=phases,note='Unique physical attempts, including retries; logical per-method usage is the deployed cost of that method, not additive billing across reused payloads. Embedding compute is reported in baseline manifest.')


def report(args):
    cases,index,calls,config=validated_data(args,'confirmation',True)
    overlay=read(args.overlay)
    frozen=read(args.confirmation_freeze)
    if frozen['request_ids'] != [case['request_id'] for case in cases] or frozen['api_config_sha256'] != digest(config):
        raise ValueError('Confirmation differs from frozen cohort/config')
    if frozen['prepared_reserve_sha256'] != sha(Path(args.prepared)/'confirmation_reserve.json'):
        raise ValueError('Reserve input hash changed')
    attempts=load_jsonl(Path(args.api)/'calls.jsonl')
    terminal_first=min((attempt.get('started_unix',math.inf) for attempt in attempts if attempt.get('phase')=='confirmation'), default=math.inf)
    if not math.isfinite(terminal_first):
        raise ValueError('No confirmation physical attempts')
    if datetime.fromisoformat(frozen['frozen_utc']).timestamp() >= terminal_first:
        raise ValueError('Population/power freeze did not precede confirmation requests')
    summaries=method_summary(cases,index)
    bad=[row for row in summaries if not row['method'].startswith('direct_') and row['valid_fraction']<.95]
    if bad:
        write(Path(args.output)/'INVALID.json',dict(reason='per-method valid response rate below 95%',methods=bad))
        raise ValueError('Formal inference invalid; no confirmatory effect report')
    families=[]
    for name,specs in overlay['statistical_families'].items():
        subset=[case for case in cases if case['natural_oov_eligible']] if name=='natural_oov' else cases
        families.extend(family_results(name,specs,subset,index,overlay['statistics']))
    by_name={row['contrast']:row for row in families}
    gates=dict(core_supported=all(by_name[key]['positive_corrected'] for key in ('C','G')),
        competitive_supported=all(by_name[key]['positive_corrected'] for key in ('coverage_vs_relevance','coverage_vs_mmr','coverage_vs_full_cf','coverage_vs_full_content_fusion','coverage_vs_none')),
        natural_oov_context_supported=all(by_name[key]['positive_corrected'] for key in ('oov_vs_none','oov_vs_warm','oov_vs_relevance')),
        natural_oov_practical_supported=all(by_name[key]['positive_corrected'] for key in ('oov_vs_none','oov_vs_relevance','oov_vs_full_cf','oov_vs_full_content_fusion')))
    gates['natural_oov_supported']=gates['natural_oov_context_supported'] and gates['natural_oov_practical_supported']
    grouped={}
    for domain in sorted({case['domain'] for case in cases}):
        grouped['domain:'+domain]=method_summary([case for case in cases if case['domain']==domain],index)
    for label,condition in [('history<=5',lambda n:n<=5),('history6-10',lambda n:6<=n<=10),('history>10',lambda n:n>10)]:
        grouped[label]=method_summary([case for case in cases if condition(len(case['history']))],index)
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    result=dict(schema='evidence-complement-v8-report-1',status='complete_valid',users=len(cases),
        natural_oov_users=sum(case['natural_oov_eligible'] for case in cases),gates=gates,
        method_summary=summaries,contrasts=families,descriptive_groups=grouped,
        physical_cost=physical_costs(args.api),source_hashes=dict(overlay=sha(args.overlay),config=digest(config),
            confirmation_freeze=sha(args.confirmation_freeze),predictions=sha(Path(args.api)/'confirmation/predictions.jsonl'),assets=sha(args.assets)),
        scope=overlay['scope'],interpretation='Core identifies coverage-dependent behavioral gain only if both tests pass. Method superiority and natural-OOV validity have separate gates. Failed superiority is not equivalence; nonsignificant controls do not establish absence.')
    write(output/'results.json',result)
    with (output/'methods.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    with (output/'contrasts.csv').open('w',newline='') as handle:
        fields=('family','contrast','users','mean','ci95','p','holm_p','positive_corrected','recall_delta','positive_users','negative_users','zero_users')
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(families)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(key)))+'</td>' for key in ('method','users','ndcg_at_10','recall_at_10','mean_input_tokens','mean_output_tokens','mean_writer_input_tokens','mean_writer_output_tokens','valid_fraction'))+'</tr>' for row in summaries)
    ctable=''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(key)))+'</td>' for key in ('family','contrast','mean','ci95','holm_p','positive_users','negative_users','zero_users'))+'</tr>' for row in families)
    page='<!doctype html><meta charset="utf-8"><title>V8 evidence complement results</title><style>body{font:15px system-ui;margin:32px;max-width:1500px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}td{font-variant-numeric:tabular-nums}</style>'
    page+='<h1>V8: same-fact coverage crossover</h1><p>Valid reserve analysis: '+str(len(cases))+' users; natural OOV subset '+str(result['natural_oov_users'])+'.</p><p>'+html.escape(result['scope'])+'</p><p>Predeclared gates: '+html.escape(str(gates))+'</p>'
    page+='<h2>Quality and per-request provider tokens</h2><p>Writer costs are memory construction, separately reported. Same reference cap is not exact equal GLM token consumption.</p><table><tr>'+''.join('<th>'+key+'</th>' for key in ('method','n','NDCG@10','Recall@10','reader in','reader out','writer in','writer out','valid'))+'</tr>'+table+'</table>'
    page+='<h2>Prespecified contrasts</h2><table><tr>'+''.join('<th>'+key+'</th>' for key in ('family','contrast','delta','95% CI','Holm p','improved','harmed','unchanged'))+'</tr>'+ctable+'</table><p>'+html.escape(result['interpretation'])+'</p><p><a href="results.json">Full audit, common-valid sensitivity and descriptive groups</a></p>'
    (output/'index.html').write_text(page)
    write(output/'DONE.json',dict(status='complete_valid',users=len(cases),gates=gates,results_sha256=sha(output/'results.json')))
    print(json.dumps(dict(status='complete_valid',users=len(cases),gates=gates)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze','report'])
    parser.add_argument('--prepared',default=str(ROOT/'runs/evidence_complement_v8/prepared'))
    parser.add_argument('--api',default=str(ROOT/'runs/evidence_complement_v8/api_v1'))
    parser.add_argument('--overlay',default=str(ROOT/'configs/evidence_complement_v8_inference_v1.json'))
    parser.add_argument('--assets')
    parser.add_argument('--confirmation-freeze',default=str(ROOT/'runs/evidence_complement_v8/confirmation_freeze_v1.json'))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='freeze':
        if not args.assets:parser.error('--assets required: all development conditions and baselines must complete before reserve freeze')
        precision_freeze(args)
    else:
        if not args.assets:parser.error('--assets required for baseline verification')
        report(args)


if __name__=='__main__':
    main()

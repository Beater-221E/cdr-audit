#!/usr/bin/env python3
"""Analyze complete paired development reader outputs; never invoke a model."""
from __future__ import annotations
import argparse
import collections
import hashlib
import html
import json
import shlex
import statistics
from pathlib import Path
from reader_memory_statistics import ranking_metrics, summarize_paired_queries
from reader_memory_client_ledger import audit_client_ledger

ARMS=('L0','LF','LS')
ORDERS=('cf','shuffle')
def read(path): return json.loads(path.read_text())
def fail(condition,message):
    if not condition: raise ValueError(message)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def usage(record,where):
    value=record.get('usage')
    fail(isinstance(value,dict),f'Missing usage: {where}')
    for k in ('prompt_tokens','completion_tokens','total_tokens'):
        fail(type(value.get(k)) is int and value[k]>=0,f'Unknown/invalid usage {where}: {k}')
    fail(value['prompt_tokens']+value['completion_tokens']==value['total_tokens'],f'Usage sum mismatch: {where}')
    return value

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--mode',choices=('smoke','full'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cf-audit',type=Path,default=Path('reports/interecagent_reproduction/reader_memory_dev32_cf_audit.json'))
    args=parser.parse_args()
    fail(not args.output.exists(),f'Refusing to overwrite {args.output}')
    html_path=args.output.with_suffix('.html')
    reproduce_path=args.output.with_suffix('.REPRODUCE.txt')
    fail(not html_path.exists() and not reproduce_path.exists(),'Refusing to overwrite report sidecars')
    fixture={r['request_id']:r for r in read(args.fixture/'requests.json')}
    labels=read(args.fixture/'labels.json');states=read(args.fixture/'tool_states.json');selection=read(args.fixture/'selection.json')
    selected=selection['smoke_request_ids'] if args.mode=='smoke' else selection['selected_request_ids']
    fail(len(selected)==(4 if args.mode=='smoke' else 32),'Wrong selected cohort size')
    fail(len(set(selected))==len(selected),'Repeated selected request')
    expected={(rid,order,arm) for rid in selected for order in ORDERS for arm in ARMS}
    rows={};summaries={};call_ids=set();manifests=[];row_files=[];summary_files=[]
    for index in range(3):
        shard=args.run_root/f'shard{index}'
        manifest=read(shard/'manifest.json');cfg=manifest['configuration'];manifests.append(manifest)
        fail(cfg['shard_index']==index and cfg['num_shards']==3,'Shard configuration mismatch')
        fail(tuple(cfg['arms'])==ARMS and tuple(cfg['orders'])==ORDERS,'Arm/order configuration mismatch')
        for name,h in cfg['fixture_inputs'].items():
            fail(digest(args.fixture/name)==h,f'Fixture hash mismatch: {name}')
        for path in sorted((shard/'results').glob('*.json')):
            row=read(path);key=(row['request_id'],row['order'],row['arm'])
            fail(key in expected,f'Unexpected result: {key}')
            fail(key not in rows,f'Duplicate result: {key}')
            fail(row['schema']=='controlled_reader_result_v1',f'Wrong schema: {path}')
            fail(row['client_call_id'] not in call_ids,f'Duplicate reader call id: {key}')
            call_ids.add(row['client_call_id']);usage(row,str(path));rows[key]=row;row_files.append(path)
        for path in sorted((shard/'summaries').glob('*.json')):
            summary=read(path);rid=summary['request_id']
            fail(rid in selected,f'Unexpected summary: {rid}')
            fail(rid not in summaries,f'Duplicate summary construction: {rid}')
            fail(summary['client_call_id'] not in call_ids,f'Duplicate summary call: {rid}')
            call_ids.add(summary['client_call_id']);usage(summary,str(path));summaries[rid]=summary;summary_files.append(path)
    fail(set(rows)==expected,f'Incomplete pairs: missing={sorted(expected-set(rows))}')
    fail(set(summaries)==set(selected),'Missing construction calls; cost cannot be estimated')
    client_ledger=audit_client_ledger([args.run_root/f'shard{i}' for i in range(3)],list(rows.values()),list(summaries.values()))
    fail(client_ledger['complete'],'Client ledger incomplete: '+str(client_ledger['errors']))
    cf_audit=read(args.cf_audit)
    fail(cf_audit['status']=='passed','Independent CF reconstruction failed')
    for name in ('requests','tool_states'):
        fail(cf_audit[name+'_sha256']==digest(args.fixture/(name+'.json')),'CF audit belongs to a different fixture')
    cf_checks={check['request_id']:check for check in cf_audit['checks']}
    fail(set(selected)<=set(cf_checks),'CF audit is missing selected requests')
    for key in ('model','temperature','seed','reader_max_tokens','summary_max_tokens','http_retries','format_retries','source_hashes'):
        fail(all(m['configuration'][key]==manifests[0]['configuration'][key] for m in manifests),f'Cross-shard difference: {key}')
    fail(manifests[0]['configuration']['http_retries']==0,'This analyzer expects no hidden HTTP retries')
    query_sets={'strict':[],'deployed_cf_fallback':[]};flat=[];pair_payloads={};cf_outcomes={}
    for rid in selected:
        request=fixture[rid];aliases=request['candidate_aliases'];legal=set(aliases.values());target=aliases[labels[rid]['target_id']]
        cf=[aliases[item] for item in states[rid]['full']['ranking']]
        cf_outcomes[rid]=ranking_metrics(cf,target)
        fail(cf_checks[rid]['history_n']==len(request['history']),'CF audit history length mismatch')
        fail(len(cf)==50 and len(legal)==50,'Invalid CF/alias coverage')
        summary=summaries[rid]
        fail(summary['history_facts_sha256']==request['history_facts_sha256'],'Summary history mismatch')
        for order in ORDERS:
            outcome_sets={mode:{'C':ranking_metrics(cf,target)} for mode in query_sets}
            for arm in ARMS:
                row=rows[(rid,order,arm)];valid=row['parse']['valid']
                fail(type(valid) is bool,'Unknown validity')
                fail(row['user_id']==request['user_id'] and row['domain']==request['domain'],'Identity mismatch')
                for field in ('history_sha256','history_facts_sha256','candidate_pool_sha256'):
                    fail(row[field]==request[field],f'Paired invariant differs: {field}')
                fail(row['cf_ranking_aliases']==cf,'CF result differs across arms')
                fail(len(row['exposed_candidate_aliases'])==50 and set(row['exposed_candidate_aliases'])==legal,'Candidate exposure differs')
                fail(row['planner_llm_calls']==0 and row['format_retry_count']==0,'Unexpected hidden calls')
                fail(row['history_length']==len(request['history']),'History truncation/inconsistency')
                pair_payloads.setdefault((rid,order),set()).add(row['tool_payload_sha256'])
                strict=row['strict_ranking_aliases'];deployed=row['deployed_ranking_aliases']
                fail((valid and len(strict)==10 and len(set(strict))==10 and set(strict)<=legal) or (not valid and strict==[]),'Invalid strict result contract')
                fail(deployed==(strict if valid else cf[:10]),'Incorrect fallback policy')
                fail((row['fallback_reason'] is None)==valid,'Fallback reason mismatch')
                if arm=='LS':
                    fail(row['summary_call_id']==summary['client_call_id'],'Wrong summary call reference')
                    fail(row['summary_cache_key']==summary['summary_cache_key'],'Wrong summary cache')
                    fail(row['memory_actual_mode']==summary['actual_mode'],'Summary fallback mismatch')
                else:fail(row['summary_call_id'] is None,'Non-summary arm charged summary')
                for mode,ranking in [('strict',strict),('deployed_cf_fallback',deployed)]:
                    outcome_sets[mode][arm]=ranking_metrics(ranking,target,valid=(valid or mode=='deployed_cf_fallback'))
                flat.append({'request_id':rid,'user_id':request['user_id'],'domain':request['domain'],'order':order,'arm':arm,'history_length':len(request['history']),'valid':valid,'fallback':not valid,'summary_fact_fallback':row['memory_actual_mode']=='LS_summary_invalid_fallback_LF','cf_copy_if_valid':valid and strict==cf[:10],'deployed_cf_copy':deployed==cf[:10],'usage':row['usage'],'strict':outcome_sets['strict'][arm],'deployed_cf_fallback':outcome_sets['deployed_cf_fallback'][arm]})
            for mode in query_sets:query_sets[mode].append({'request_id':rid,'user_id':request['user_id'],'order':order,'outcomes':outcome_sets[mode]})
    fail(all(len(values)==1 for values in pair_payloads.values()),'Tool payload changed with memory arm')
    def group_stats(values):
        result={}
        for arm in ARMS:
            x=[v for v in values if v['arm']==arm]
            if not x:continue
            valid=sum(v['valid'] for v in x)
            result[arm]={'queries':len(x),'users':len({v['user_id'] for v in x}),'valid_rate':valid/len(x),'cf_fallback_rate':1-valid/len(x),'cf_copy_rate_among_valid':sum(v['cf_copy_if_valid'] for v in x)/valid if valid else None,'deployed_cf_copy_rate':statistics.mean(v['deployed_cf_copy'] for v in x),'summary_fact_fallback_rate':statistics.mean(v['summary_fact_fallback'] for v in x),'query_mean_input_tokens':statistics.mean(v['usage']['prompt_tokens'] for v in x),'query_mean_output_tokens':statistics.mean(v['usage']['completion_tokens'] for v in x),'query_mean_total_tokens':statistics.mean(v['usage']['total_tokens'] for v in x)}
            for mode in query_sets:result[arm][mode]={metric:statistics.mean(v[mode][metric] for v in x) for metric in ('ndcg_at_10','recall_at_10')}
            result[arm]['invalid_rate']=1-result[arm]['valid_rate']
        pairs={(v['request_id'],v['order']) for v in values}
        if pairs:
            metrics={metric:statistics.mean(cf_outcomes[rid][metric] for rid,order in pairs) for metric in ('ndcg_at_10','recall_at_10')}
            result['C']={'queries':len(pairs),'users':len({v['user_id'] for v in values}),'valid_rate':1.0,'invalid_rate':0.0,'cf_fallback_rate':0.0,'query_mean_input_tokens':0.0,'query_mean_output_tokens':0.0,'query_mean_total_tokens':0.0,'strict':metrics,'deployed_cf_fallback':dict(metrics),'note':'Direct frozen CF; no LLM calls.'}
        return result
    groups={}
    for field in ('domain','order'):
        groups[field]={value:group_stats([v for v in flat if v[field]==value]) for value in sorted({v[field] for v in flat})}
    fail(all(v['history_length']>=2 for v in flat),'History bucket assumptions invalid')
    groups['history_length']={name:group_stats([v for v in flat if lo<=v['history_length']<=hi]) for name,lo,hi in [('2-3',2,3),('4-7',4,7),('8+',8,10**12)]}
    groups['cf_history_oov']={name:group_stats([v for v in flat if bool(cf_checks[v['request_id']]['history_oov_ids'])==has_oov]) for name,has_oov in [('no_oov',False),('at_least_one_oov',True)]}
    build={k:sum(s['usage'][k] for s in summaries.values()) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    build['unique_calls']=len(summaries);build['valid_summary_rate']=statistics.mean(s['parse']['valid'] for s in summaries.values());build['mean_per_history_tokens']=build['total_tokens']/len(summaries)
    build['mean_per_history_input_tokens']=build['prompt_tokens']/len(summaries)
    build['mean_per_history_output_tokens']=build['completion_tokens']/len(summaries)
    arm_stats=group_stats(flat);query_total={k:sum(v['usage'][k] for v in flat) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    amortized={str(q):{arm:arm_stats[arm]['query_mean_total_tokens']+(build['mean_per_history_tokens']/q if arm=='LS' else 0) for arm in ARMS} for q in (1,5,20)}
    report={'schema':'controlled_reader_memory_analysis_v1','mode':args.mode,'scope':'Exploratory old-user development; real positive heldout interactions; target-injected fixed50 conditional reranking; controlled trajectory, not autonomous-agent evaluation','users':len(selected),'reader_rows':len(rows),'independent_unit':'user; average both candidate orders before user bootstrap','models':sorted({m['configuration']['model'] for m in manifests}),'statistics':{mode:summarize_paired_queries(queries) for mode,queries in query_sets.items()},'arm_quality_reliability_costs':arm_stats,'descriptive_subgroups_no_confirmatory_tests':groups,'costs':{'reader_actual_usage':query_total,'summary_construction_unique_usage':build,'physical_total_tokens':query_total['total_tokens']+build['total_tokens'],'memory_update_tokens':None,'memory_update_note':'Not measured: static history snapshots','hypothetical_amortized_query_plus_build_tokens':amortized,'amortization_note':'Q=1/5/20 reuse sensitivity, not observed longitudinal service','tool_result_tokens':'Already included in query prompt usage; never added again'},'per_query_metrics':flat,'input_files':{'fixture_manifest':{'path':str(args.fixture/'manifest.json'),'sha256':digest(args.fixture/'manifest.json')},'reader_results':[{'path':str(p),'sha256':digest(p)} for p in row_files],'summary_results':[{'path':str(p),'sha256':digest(p)} for p in summary_files]},'analysis_script_sha256':digest(Path(__file__))}
    report['costs'].pop('physical_total_tokens')
    report['costs']['client_recorded_total_tokens']=client_ledger['all_successful_usage']['total_tokens']
    report['costs']['client_recorded_total_usage']=client_ledger['all_successful_usage']
    report['costs']['orphan_successful_usage']=client_ledger['orphan_successful_usage']
    report['costs']['server_execution_reconciled']=False
    report['client_ledger_audit']=client_ledger
    report['cf_history_oov_audit']={'source':str(args.cf_audit),'sha256':digest(args.cf_audit),'selected_users_with_oov':sum(bool(cf_checks[rid]['history_oov_ids']) for rid in selected),'selected_oov_history_events':sum(len(cf_checks[rid]['history_oov_ids']) for rid in selected),'selected_history_events':sum(cf_checks[rid]['history_n'] for rid in selected),'per_request':[cf_checks[rid] for rid in selected],'interpretation':'Exploratory coverage subgroup; OOV presence is observational and does not identify a textual-memory mechanism.'}
    report['summary_validity_limit']='Fact-ID and JSON validity do not establish semantic factuality; manual label-blind inspection is separate.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    render_html(report,html_path,args.output.name)
    command='python3 integrations/interecagent/analyze_reader_memory_dev.py --fixture '+shlex.quote(str(args.fixture))+' --run-root '+shlex.quote(str(args.run_root))+' --mode '+args.mode+' --cf-audit '+shlex.quote(str(args.cf_audit))+' --output '+shlex.quote(str(args.output.with_name(args.output.stem+'_rerun.json')))
    with reproduce_path.open('x') as f:f.write('Run from repository root. Analysis only; no model calls. Output must not already exist.\n\n'+command+'\n\nCosts are reconciled against client started/result records. A separate server-ledger audit is required to claim physical execution reconciliation. Two presentation orders are repeated measurements, not two observed production reuses.\n')
    print(json.dumps({'output':str(args.output),'html':str(html_path),'users':len(selected),'reader_rows':len(rows),'summary_calls':len(summaries),'client_recorded_total_tokens':report['costs']['client_recorded_total_tokens']}))

def render_html(report,path,json_name):
    cells=[]
    for arm in ('C','L0','LF','LS'):
        row=report['arm_quality_reliability_costs'][arm]
        strict=row['strict'];deployed=row['deployed_cf_fallback']
        values=[arm,f"{strict['ndcg_at_10']:.4f}",f"{strict['recall_at_10']:.4f}",f"{deployed['ndcg_at_10']:.4f}",f"{deployed['recall_at_10']:.4f}",f"{row['invalid_rate']:.1%}",f"{row['query_mean_input_tokens']:.1f}",f"{row['query_mean_output_tokens']:.1f}"]
        cells.append('<tr>'+''.join('<td>'+html.escape(value)+'</td>' for value in values)+'</tr>')
    headings=['Arm','Strict NDCG@10','Strict Recall@10','CF-fallback NDCG@10','CF-fallback Recall@10','Invalid','Query input tokens','Query output tokens']
    details={key:report[key] for key in ('statistics','costs','descriptive_subgroups_no_confirmatory_tests','cf_history_oov_audit')}
    body='<!doctype html><html lang="en"><meta charset="utf-8"><title>Controlled reader memory experiment</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;line-height:1.5}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}pre{white-space:pre-wrap;font-size:12px}</style><h1>Controlled reader memory: '+html.escape(report['mode'])+'</h1><p>'+html.escape(report['scope'])+'</p><p>'+str(report['users'])+' users; '+str(report['reader_rows'])+' reader calls. C: direct CF; L0: reader without personal text; LF: full factual history; LS: generated summary. All readers see the same 50 candidates and CF scores.</p><table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headings)+'</tr></thead><tbody>'+''.join(cells)+'</tbody></table><p>Summary construction is reported separately. Strict scores assign invalid rankings zero; deployed scores use the predeclared CF fallback. Both candidate orders are averaged within user before bootstrap. Client accounting is not a server execution audit.</p><p>'+html.escape(report['summary_validity_limit'])+'</p><p><a href="'+html.escape(json_name,quote=True)+'">Complete JSON evidence</a></p><details><summary>Paired estimates, attribution, costs and exploratory subgroups</summary><pre>'+html.escape(json.dumps(details,ensure_ascii=False,indent=2))+'</pre></details></html>'
    with path.open('x') as f:f.write(body+'\n')
if __name__=='__main__':main()

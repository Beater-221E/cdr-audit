#!/usr/bin/env python3
"""Independent point-estimate and fallback audit; no inference or API calls."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

CORE=('cf_none','cf_recent128','cf_summary128','cf_retrieved128','cf_compressed128')
METRICS=('ndcg_at_10','recall_at_10')
COSTS=('input_tokens','output_tokens','total_tokens','memory_build_input_tokens','memory_build_output_tokens','memory_update_input_tokens','memory_update_output_tokens')


def metric(ranking,target):
    position=ranking.index(target)+1 if target in ranking else None
    return dict(ndcg_at_10=1/math.log2(position+1) if position is not None and position<=10 else 0.,recall_at_10=float(position is not None and position<=10))


def parse(text,allowed):
    try:
        aliases=json.loads(text.strip());fmt='json'
    except (ValueError,TypeError,AttributeError):
        if not isinstance(text,str) or not re.fullmatch(r'\[\s*C[0-9]+(?:\s*,\s*C[0-9]+){9}\s*\]',text.strip()):return None,None
        aliases=[part.strip() for part in text.strip()[1:-1].split(',')];fmt='bare_alias_array'
    if not isinstance(aliases,list) or len(aliases)!=10 or not all(isinstance(x,str) for x in aliases) or len(set(aliases))!=10 or not set(aliases)<=set(allowed):return None,None
    return aliases,fmt


def summary(group):
    return dict(users=len(group),**{k:mean(r[k] for r in group) for k in METRICS+COSTS},
                first_use_tokens=mean(r['total_tokens']+sum(r[k] for k in COSTS[3:]) for r in group),
                valid_users=sum(r['valid_output'] for r in group),fallback_users=sum(r['fallback_used'] for r in group),
                target_visible_users=sum(r['target_visible'] for r in group))


def point_checks(rows):
    index={(r['request_id'],r['method']):r for r in rows}
    assert len(index)==len(rows)
    core=[r for r in rows if r['method'] in CORE]
    ids=sorted({r['request_id'] for r in core})
    assert len({index[rid,'cf_none']['user_id'] for rid in ids})==len(ids)
    primary=[];valid=[];cells=[]
    for key in METRICS:
        for only_valid in (False,True):
            h1ids=[rid for rid in ids if not only_valid or (index[rid,'cf_retrieved128']['valid_output'] and index[rid,'cf_compressed128']['valid_output'])]
            h1=[index[rid,'cf_retrieved128'][key]-index[rid,'cf_compressed128'][key] for rid in h1ids]
            h2ids=[rid for rid in ids if not only_valid or (index[rid,'cf_summary128']['valid_output'] and index[rid,'cf_none']['valid_output'])]
            h2=defaultdict(list)
            for rid in h2ids:
                base=index[rid,'cf_none'];h2['1-4' if base['target_history_length']<=4 else '5+'].append(index[rid,'cf_summary128'][key]-base[key])
            target=valid if only_valid else primary
            target.extend([dict(contrast='H1_facts_minus_compressed',metric=key,users=len(h1),mean=mean(h1)),
                           dict(contrast='H2_summary_benefit_short_minus_long',metric=key,users=len(h2ids),short_users=len(h2['1-4']),long_users=len(h2['5+']),short_mean=mean(h2['1-4']),long_mean=mean(h2['5+']),mean=mean(h2['1-4'])-mean(h2['5+']))])
        for domain in sorted({r['target_domain'] for r in core}):
            for history in ('1-4','5+'):
                selected=[rid for rid in ids if index[rid,'cf_none']['target_domain']==domain and ('1-4' if index[rid,'cf_none']['target_history_length']<=4 else '5+')==history]
                cells.append(dict(domain=domain,history_group=history,metric=key,users=len(selected),mean=mean(index[rid,'cf_summary128'][key]-index[rid,'cf_none'][key] for rid in selected)))
    summaries=[]
    for method in CORE:
        selected=[r for r in core if r['method']==method]
        for group in ('all','1-4','5+'):
            items=selected if group=='all' else [r for r in selected if ('1-4' if r['target_history_length']<=4 else '5+')==group]
            summaries.append(dict(method=method,cohort='all' if group=='all' else 'history:'+group,**summary(items)))
    tool_comparisons=[]
    for method in CORE:
        selected=[r for r in core if r['method']==method]
        for key in METRICS:
            tool_comparisons.append(dict(method=method,metric=key,users=len(selected),agent_mean=mean(r[key] for r in selected),tool_mean=mean(r['direct_'+key] for r in selected),increment=mean(r[key]-r['direct_'+key] for r in selected)))
    return dict(primary_point_estimates=primary,valid_paired_point_estimates=valid,core_summary=summaries,domain_history_summary_increment=cells,core_increment_over_direct_cf=tool_comparisons)


def compare_report(audit,root):
    checks=[];errors=[]
    if not all((root/name).exists() for name in ('primary.json','valid_paired.json','summary.json','secondary.json')):
        return dict(status='pending',report_path=str(root),checks=checks,errors=errors)
    def check(a,b,label):
        if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12):errors.append(dict(check=label,independent=a,report=b))
        checks.append(label)
    for source,file in [('primary_point_estimates','primary.json'),('valid_paired_point_estimates','valid_paired.json')]:
        report=json.loads((root/file).read_text())
        if file=='primary.json':report+=json.loads((root/'secondary.json').read_text())
        for row in audit[source]:
            matches=[r for r in report if r['reader']==audit['reader'] and r['contrast']==row['contrast'] and r['metric']==row['metric']]
            assert len(matches)==1,(source,row['contrast'],row['metric'])
            for field in ('users','mean','short_users','long_users','short_mean','long_mean'):
                if field in row:check(row[field],matches[0][field],source+'/'+row['contrast']+'/'+row['metric']+'/'+field)
    report=json.loads((root/'summary.json').read_text())
    for row in audit['core_summary']:
        matches=[r for r in report if r['reader']==audit['reader'] and r['method']==row['method'] and r['cohort']==row['cohort']]
        assert len(matches)==1
        for field in ('users',*METRICS,*COSTS,'first_use_tokens'):
            check(row[field],matches[0][field],'summary/'+row['method']+'/'+row['cohort']+'/'+field)
        check(row['fallback_users']/row['users'],matches[0]['fallback_rate'],'fallback/'+row['method']+'/'+row['cohort'])
    report=json.loads((root/'secondary.json').read_text())
    for row in audit['domain_history_summary_increment']:
        matches=[r for r in report if r['reader']==audit['reader'] and r['contrast']=='summary_increment_domain_history' and r['metric']==row['metric'] and r['domain']==row['domain'] and r['history_group']==row['history_group']]
        assert len(matches)==1
        for field in ('users','mean'):check(row[field],matches[0][field],'domain_history/'+row['domain']+'/'+row['history_group']+'/'+row['metric']+'/'+field)
    return dict(status='passed' if not errors else 'failed',report_path=str(root),compared_values=len(checks),errors=errors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reader',default='glm53')
    p.add_argument('--results',type=Path,default=Path('runs/memory_boundary_v6/llm/glm53/shard_0/results.jsonl'))
    p.add_argument('--report',type=Path,default=Path('reports/memory_boundary_v6/primary_results'))
    p.add_argument('--output',type=Path,default=Path('reports/memory_boundary_v6/independent_primary_audit.json'))
    p.add_argument('--compare-only',action='store_true')
    a=p.parse_args()
    if a.compare_only:
        audit=json.loads(a.output.read_text())
    else:
        rows=[];errors=[];failed=[];formats=Counter()
        raw=a.results.read_bytes();assert raw.endswith(b'\n')
        for line in raw.splitlines():
            r=json.loads(line);assert r['reader']==a.reader
            aliases,fmt=parse(r['response'],r['allowed_aliases'])
            valid=r['api_status']=='ok' and aliases is not None
            expected=[r['alias_to_item'][alias] for alias in aliases] if valid else r['visible_ids'][:10]
            assert r['ranking']==expected and len(set(expected))==10
            assert r['valid_output']==valid and r['fallback_used']==(not valid)
            assert r['ranking_format']==(fmt if valid else None)
            recomputed=metric(expected,r['target_id']);direct=metric(r['visible_ids'][:10],r['target_id'])
            for name,value in recomputed.items():
                assert abs(value-r[name])<1e-12
                if not r['target_visible']:assert value==0
            assert r['target_visible']==(r['target_id'] in r['visible_ids'])
            formats[fmt if valid else 'invalid']+=1
            selected={k:r[k] for k in ('request_id','user_id','method','target_domain','target_history_length','source_history_length','valid_output','fallback_used','target_visible',*METRICS,*COSTS)}
            selected.update({'direct_'+k:v for k,v in direct.items()})
            rows.append(selected)
            if not valid:failed.append(dict(method=r['method'],domain=r['target_domain'],history_group='1-4' if r['target_history_length']<=4 else '5+',parse_error=r['parse_error'],**recomputed))
        audit=dict(status='passed',reader=a.reader,reviewed_utc=datetime.now(timezone.utc).isoformat(),results_path=str(a.results),results_sha256=hashlib.sha256(raw).hexdigest(),
                   rows=len(rows),methods=dict(Counter(r['method'] for r in rows)),format_counts=dict(formats),failed_rows=failed,
                   every_ranking_and_metric_recomputed=True,fallback_rule_verified=True,invisible_targets_retained_at_zero=True,
                   provider_api_calls=0,model_inference_calls=0,**point_checks(rows))
    audit['report_comparison']=compare_report(audit,a.report)
    if audit['report_comparison']['status']=='failed':audit['status']='failed'
    a.output.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

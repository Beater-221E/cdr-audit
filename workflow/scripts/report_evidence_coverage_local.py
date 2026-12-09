#!/usr/bin/env python3
"""Apply frozen v7 inference tests to an independent fixed-N local replication."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import report_evidence_coverage as r
import run_evidence_coverage_local as local

def main():
    local.verify()
    for command in ('confirmation','auxiliary'):local.validate(local.OUTPUT,command,'confirmation')
    args=argparse.Namespace(requests=local.BASE/'prepared/confirmation_v3/requests.json',
        predictions=local.OUTPUT/'confirmation/predictions.jsonl',scores=local.BASE/'scored/confirmation_pool/scores.json',
        checkpoint=local.BASE/'backend/cf.npz',protocol=local.PROTOCOL,plan=local.RUN/'local_freeze.json',
        calls=local.OUTPUT/'calls.jsonl',call_results=local.OUTPUT/'call_results.jsonl',
        auxiliary_provenance=local.BASE/'auxiliary_v3/provenance.json',
        output=local.ROOT/'reports/evidence_coverage_v7/local_qwen7b_v1')
    manifest=local.read(args.plan);checkpoint_hash=local.sha(args.checkpoint)
    r.ensure(local.sha(args.requests)==manifest['confirmation_requests_sha256'],'Frozen local cohort changed')
    requests=r.load_rows(args.requests);r.validate_requests(requests)
    r.ensure(len(requests)==2000,'Local fixed N must be 2000')
    r.ensure(all(q.get('phase')=='confirmation' and q.get('cohort_split')=='v7_confirmation' for q in requests),'Cohort contamination')
    rows=r.load_rows(args.predictions);terminals=r.load_terminal_ledger(args.call_results)
    index,_=r.validate_predictions(requests,rows,'confirmation',checkpoint_hash,terminals,local.sha(args.protocol))
    scores=local.read(args.scores);r.add_direct(requests,index,scores)
    primary=[r.analyze_contrast(name,co,requests,index,primary=True) for name,co in r.PRIMARY.items()]
    for row,adjusted in zip(primary,r.holm([v['p_two_sided'] for v in primary])):
        row['p_holm']=adjusted;row['positive_and_holm_significant']=row['estimate']>0 and adjusted<.05
    pairs=[('full_facts','full_none'),('masked_facts','masked_none'),('full_facts','full_summary'),('masked_facts','masked_summary'),
        *((m,'direct_'+m.split('_')[0]) for m in r.METHODS),('masked_facts','direct_full')]
    secondary={t+'_minus_'+b:{t:1,b:-1} for t,b in pairs}
    secondary['facts_minus_summary_interaction']={'masked_facts':1,'masked_summary':-1,'full_facts':-1,'full_summary':1}
    exploratory=[r.analyze_contrast(name,co,requests,index) for name,co in secondary.items()]
    exploratory.extend(r.analyze_contrast(name+'_Recall',co,requests,index,'recall_at_10') for name,co in r.PRIMARY.items())
    result=dict(status='complete_independent_local_fixed_n_confirmation_analysis',
        created_utc=datetime.now(timezone.utc).isoformat(),model=local.MODEL,
        provider_identity=local.read(local.OUTPUT/'provider_identity.json'),users=len(requests),
        checkpoint_sha256=checkpoint_hash,domain_counts=dict(Counter(r.domain(q) for q in requests)),
        precision_limited_plan=None,power_established_for_local_model=False,fixed_confirmation_n=2000,
        sample_size_note='Fixed pre-existing 2000-user cohort. GLM pilot power does not establish Qwen power; no local outcome-based sample-size adjustment.',
        prior_hosted_generations_used=0,primary_tests=primary,exploratory_contrasts=exploratory,
        method_summary=[r.method_summary(requests,index,m) for m in r.ALL_METHODS],
        transitions=[r.transition(t+'_minus_'+b,t,b,requests,index) for t,b in pairs],
        auxiliary=r.auxiliary_report(args.auxiliary_provenance,rows,requests,index,checkpoint_hash,terminals),
        physical_confirmation_cost=r.physical_cost(args.calls,terminals),
        bootstrap=dict(p_replicates=r.P_REPLICATES,ci_replicates=r.CI_REPLICATES,seed=r.ANALYSIS_SEED,
            unit='native user',strata='target domain',ci='marginal percentile, not simultaneous',
            p='two-sided centered studentized paired bootstrap; plus-one correction; zero-SE p=1',primary_family='P1 and P2 Holm'),
        claim_gates=r.claim_gates(primary),
        scope='Independent local Qwen replication; conditional ranking of one observed positive in target-injected sampled50.',
        cost_note='Exact native-tokenizer prompt/generated tokens include template and tool context; backend GPU compute is not zero cost. No longitudinal update experiment.',
        sources={name:r.file_record(getattr(args,name)) for name in ('requests','predictions','scores','plan','checkpoint','protocol','calls','call_results')},
        slices=r.slice_report(requests,index))
    result['alias_format_diagnostics']={}
    for method in sorted({row['method'] for row in rows}):
        group=[row for row in rows if row['method']==method and row.get('reader_call_executed') is True]
        result['alias_format_diagnostics'][method]=dict(reader_rows=len(group),
            raw_strict_valid=sum(row.get('raw_strict_valid') is True for row in group),
            alias_normalized=sum(row.get('alias_normalized') is True for row in group),
            canonical_valid=sum(row.get('canonical_valid') is True for row in group))
    # Add the disclosure before save_report hashes the rendered HTML.
    original_html=r.html_report
    def local_html(value):
        notice='<p><strong>Independent local Qwen2.5-7B-Instruct replication.</strong> All hosted generations are excluded. The fixed 2,000-user cohort is retained; original GLM power estimates do not apply. GPU compute is not free.</p>'
        return original_html(value).replace('</h1>','</h1>'+notice,1)
    r.html_report=local_html
    try:r.save_report(args,result,requests,index)
    finally:r.html_report=original_html
    local.verify();print(json.dumps(dict(status='complete_local_report',users=len(requests),output=str(args.output))))

if __name__=='__main__':main()

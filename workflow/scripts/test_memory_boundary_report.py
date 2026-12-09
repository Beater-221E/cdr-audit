#!/usr/bin/env python3
"""CPU-only checks of statistics, API audit, fallbacks, and paired subsets."""
import json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report_memory_boundary as report
import run_memory_boundary_api as api
def main():
    zero=report.interaction(np.zeros(5),np.zeros(7),'zero',1000,1000)
    assert zero['mean']==zero['ci_low']==zero['ci_high']==0 and zero['p_two_sided']==1,zero
    known=report.interaction([.1,.2,.3,.4],[-.1,-.2,-.3,-.4],'positive',1000,1000)
    assert abs(known['mean']-.5)<1e-12 and known['ci_low']>0,known
    ps=[{'p_two_sided':.04},{'p_two_sided':.03}];report.holm(ps);assert all(abs(p['p_holm']-.06)<1e-12 for p in ps)
    aliases=[f'C{i:02d}' for i in range(1,21)]
    rows=[]
    for i in range(8):
        for method in ('cf_none','cf_summary128'):
            if method=='cf_summary128' and i>=4:continue
            rows.append(dict(reader='glm53',method=method,request_id=str(i),user_id=str(i),target_id='I03',target_history_length=2 if i<2 else 9,ndcg_at_10=float(i),valid_output=not (method=='cf_summary128' and i==1)))
    values,strata=report.vectors(rows,'glm53','cf_summary128','cf_none','ndcg_at_10')
    assert len(values)==4 and np.all(values==0),values
    values,strata=report.vectors(rows,'glm53','cf_summary128','cf_none','ndcg_at_10',valid_only=True)
    assert len(values)==3 and np.all(values==0),values
    summaries=report.summarize([dict(reader='glm53',method='cf_updated128',request_id='0',user_id='0',target_history_length=2,target_domain='test',ndcg_at_10=1.,recall_at_10=1.,input_tokens=100,output_tokens=20,total_tokens=120,valid_output=True,reasoning_tokens=0,cached_input_tokens=None,target_visible=True,memory_reuse='persistent',memory_build_input_tokens=30,memory_build_output_tokens=10,memory_update_input_tokens=40,memory_update_output_tokens=5)])
    total=next(r for r in summaries if r['cohort']=='all')
    assert total['first_use_tokens']==205 and total['query_plus_memory_over_5_queries_no_further_updates']==137,total
    complete=[]
    for i in range(8):
        for method in ('cf_none','cf_recent128','cf_summary128','cf_retrieved128','cf_compressed128'):
            quality={'cf_none':.1,'cf_recent128':.15,'cf_summary128':.2 if i<4 else .05,'cf_retrieved128':.25,'cf_compressed128':.2}[method]
            complete.append(dict(reader='glm53',method=method,request_id=str(i),user_id=str(i),target_id='I03',target_history_length=2 if i<4 else 9,target_domain='A' if i%2 else 'B',ndcg_at_10=quality,recall_at_10=float(quality>.1),input_tokens=100,output_tokens=20,total_tokens=120,valid_output=True))
    parameters=SimpleNamespace(primary_reader='glm53',facts_method='cf_retrieved128',compressed_method='cf_compressed128',summary_method='cf_summary128',none_method='cf_none',bootstrap=1000,randomizations=1000,comparisons=None)
    primary,secondary,sensitivity=report.comparisons(complete,parameters)
    assert len(primary)==2 and abs(primary[0]['mean']-.05)<1e-12 and abs(primary[1]['mean']-.15)<1e-12
    assert all('p_holm' in r for r in primary) and sensitivity and secondary
    cells=[r for r in secondary if r['contrast']=='summary_increment_domain_history' and r['metric']=='ndcg_at_10'];assert len(cells)==4 and all(r['users']==2 for r in cells),cells
    selection_cases=[dict(request_index=i,request_id=str(i),method=m,auxiliary_cohort=True) for i in range(2) for m in ('a','b','c')]
    filter_config=dict(schema=api.SCHEMA,shards=1,shard=0,auxiliary_only=True,max_requests=None)
    comma=report.selected(selection_cases,dict(filter_config,methods='a,b'))
    space=report.selected(selection_cases,dict(filter_config,methods=['a','b']))
    mixed=report.selected(selection_cases,dict(filter_config,methods=['a,b']))
    assert comma==space==mixed and len(comma)==4
    lifecycle=[]
    for i in range(2):
        base=dict(reader='glm53',request_id=str(i),user_id=str(i),target_id='x',target_history_length=2 if i==0 else 6,valid_output=True,memory_reuse='persistent',memory_build_input_tokens=150,memory_build_output_tokens=50,memory_update_input_tokens=0,memory_update_output_tokens=0)
        lifecycle.append(dict(base,method='text50_summary128',memory_kind='summary128',input_tokens=80,output_tokens=20,total_tokens=100))
        lifecycle.append(dict(base,method='text50_raw',memory_kind='raw',memory_build_input_tokens=0,memory_build_output_tokens=0,input_tokens=180,output_tokens=20,total_tokens=200))
    cost,breaks=report.lifecycle_analysis(lifecycle,SimpleNamespace(primary_reader='glm53',bootstrap=1000))
    assert breaks[0]['queries_to_break_even']==2 and breaks[0]['paired_users']==2,breaks
    class FakeHTTP:
        status=200
        def __init__(self,response):self.body=json.dumps(response).encode()
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def read(self):return self.body
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);shard=root/'glm53/shard_0';shard.mkdir(parents=True)
        cases=[]
        for i in range(4):
            cases.append(dict(request_index=i,request_id=str(i),method='cf_none',user_id=str(i),target_id='I03',target_domain='test',target_history_length=2,auxiliary_cohort=True,messages=[dict(role='user',content='Rank test '+str(i))],visible_ids=[f'I{j:02d}' for j in range(1,21)],allowed_aliases=aliases,alias_to_item={a:f'I{j:02d}' for j,a in enumerate(aliases,1)},target_visible=True,memory_reuse='none',**{k:0 for k in report.MCOST}))
        args=SimpleNamespace(base_url='https://mock.invalid/v1',model='api-glm-5.3',timeout=1.,http_retries=0,concurrency=1,reader_max_tokens=256,reader='glm53',requests_per_minute=900000.,retry_transport_failures=False)
        config=dict(schema=api.SCHEMA,stage='reader',reader='glm53',model=args.model,shards=1,shard=0,methods=None,auxiliary_only=False,max_requests=None,reader_max_tokens=256,selected_jobs_sha256=api.digest(cases),selected_jobs=len(cases),code_sha256='mock-test')
        api.write(shard/'config.json',config)
        client=api.APIClient(args,shard,'TEST_SECRET_NEVER_LOG')
        def fake(request,**kwargs):
            payload=json.loads(request.data);last=payload['messages'][-1]['content']
            response=dict(model='mock-glm',choices=[dict(message={'content':'invalid' if last.endswith('1') else '['+', '.join(aliases[:10])+']' if last.endswith('2') else json.dumps(aliases[:10])},finish_reason='stop')],usage=dict(prompt_tokens=100,completion_tokens=30,total_tokens=130,completion_tokens_details={'reasoning_tokens':0}))
            return FakeHTTP(response)
        with patch('urllib.request.urlopen',fake):api.run_reader(args,client,cases,shard)
        for hidden in ('api_initial_attempt/glm53/shard_0','smoke/llm/glm53/shard_0'):
            excluded=root/hidden;excluded.mkdir(parents=True);api.write(excluded/'config.json',config)
        groups=report.preflight(root,cases,['glm53']);audited,audits,costs=report.load_api_complete(cases,groups)
        assert len(audited)==4 and sum(r['fallback_used'] for r in audited)==1 and costs[0]['input_tokens']==400 and sum(r['ranking_format']=='bare_alias_array' for r in audited)==1
        callpath=next((shard/'call_cache').glob('*/response.json'));raw=api.read(callpath);raw['usage']['prompt_tokens']=101;api.write(callpath,raw)
        try:report.load_api_complete(cases,groups)
        except AssertionError:pass
        else:raise AssertionError('Tampered raw provider usage was not detected')
    print('PASS: zero/known interaction; Holm; 800/256-style intersection; both-valid pairing; full update cost; API usage/fallback audit; raw-response tampering detection. All HTTP mocked.')
if __name__=='__main__':main()


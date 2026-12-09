"""Record the assistant's full-cohort factual review; no labels or LLM calls."""
import json
import hashlib
from collections import Counter
from pathlib import Path
from reader_memory_core import canonical, strict_ranking, strict_summary

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_v2'
FIXTURE = ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture/requests.json'
OUT = ROOT / 'reports/interecagent_reproduction/reader_memory_dev32_v2_reliability_audit.json'
MAJOR = {
 'v7-26f8e6cce758c08be67c': ('incorrect_calendar_dates', 'Claims HP ink 23/08/2019 and calculator 14/02/2020; facts F12877b14ec32 and F63ec978e377d are 2019-08-27 and 2020-02-12 UTC.'),
 'v7-5c95af4180975c477eaf': ('incorrect_calendar_dates', 'Claims both interactions January 23, 2017; facts F327e5956b6e7 and Fe4b8cb586f4b both occurred 2017-01-08 UTC.'),
 'v7-7ea14fb9d8ad06d516fb': ('incorrect_item_rating_association', 'Listed products including glass beakers are called all rated 5.0, followed by unbound 4.0 exception; Corning beaker fact Fc492ad6c6e42 actually has 4.0.'),
 'v7-d6f2737a8b2d1ac77860': ('incorrect_rating_count', 'Claims one rating at 4.0; HP 952XL Black F79cb47403a15 and Cyan Fd223063c3fee both have 4.0; actual histogram 4.0:2,5.0:3.'),
}
MINOR = {
 'v7-8ab8ca2ec644309e14ff': 'Plural users for one user.',
 'v7-6b3531cb156cb6f7b95b': 'Plural users for one user.',
 'v7-e3ba5e4127929350b8c0': 'Plural users for one user.',
 'v7-febefcbb466d68814dbf': 'Plural satisfied customers for one user; numeric ratings do not establish aspect-specific satisfaction.',
 'v7-39c82baf7ae826ef15e0': 'Plural users for one user. Says three products but cites four; omits duct tape. Could describe subset, so not counted as definite numeric contradiction.',
 'v7-ecb20a24507ed1c24396': 'Lead holders abbreviates graphite leads for lead holders; accessory distinction lost.',
 'v7-2f5ec9eccb1b942d0e7b': 'Label makers groups one label maker with applicator and labels; category precision lost.',
 'v7-700c1f28c3429f93dde8': 'Well-reviewed for respective uses adds aspect-specific interpretation absent from numeric ratings.',
 'v7-fcaa19dbb0ea6ab0b5a2': 'Products generally well-received can imply consensus beyond this user.',
}

def load(p):
 return json.loads(p.read_text())

def main():
 facts={r['request_id']:r for r in load(FIXTURE)}
 summaries=[(p,load(p)) for p in sorted(RUN.glob('shard?/summaries/*.json'))]
 readers=[(p,load(p)) for p in sorted(RUN.glob('shard?/results/*.json'))]
 assert len(facts)==len(summaries)==32 and len(readers)==192
 assert len({s['request_id'] for _,s in summaries})==32
 assert len({(s['request_id'],s['arm'],s['order']) for _,s in readers})==192
 reviewed=[]; failures=[]
 for p,s in summaries:
  rid=s['request_id']; row=facts[rid]
  parsed=strict_summary(s['raw_response'],row['history_facts'],s['finish_reason'])
  assert parsed==s['parse'],(rid,'summary parser disagreement')
  if not parsed['valid']:
   assert s['actual_mode']=='LS_summary_invalid_fallback_LF'
   assert s['memory_text']==canonical(row['history_facts'])
  u=s['usage']; assert u['total_tokens']==u['prompt_tokens']+u['completion_tokens']
  reviewed.append(dict(request_id=rid,path=str(p.relative_to(ROOT)),history_n=len(row['history_facts']),parse_valid=parsed['valid'],finish_reason=s['finish_reason'],usage=u,major_factual_error=MAJOR.get(rid),minor_issue=MINOR.get(rid),reviewed_all_supplied_facts=True,reviewer='Codex assistant, not independent human annotation',status='major_error_found' if rid in MAJOR else ('truncated_not_deployed' if not parsed['valid'] else 'no_major_error_found_not_a_fidelity_guarantee')))
 for p,s in readers:
  row=facts[s['request_id']]; parsed=strict_ranking(s['raw_response'],set(row['candidate_aliases'].values()))
  if s['finish_reason']=='length':
   parsed['errors'].append('truncated_reader_output'); parsed['valid']=False
  assert parsed==s['parse']
  assert s['strict_ranking_aliases']==(parsed['ranking'] if parsed['valid'] else [])
  assert s['deployed_ranking_aliases']==(parsed['ranking'] if parsed['valid'] else s['cf_ranking_aliases'][:10])
  assert len(s['exposed_candidate_aliases'])==len(set(s['exposed_candidate_aliases']))==50
  u=s['usage']; assert u['total_tokens']==u['prompt_tokens']+u['completion_tokens']
  if not parsed['valid']:
   history_ids={f['item_id'] for f in row['history_facts']}
   failures.append(dict(request_id=s['request_id'],arm=s['arm'],order=s['order'],errors=parsed['errors'],raw_response=s['raw_response'],predicted_ids_in_history_count=sum(x in history_ids for x in parsed['ranking']),strict_empty_and_cf_fallback_verified=True))
 counts=dict(summaries=32,summary_parse_valid=sum(s['parse']['valid'] for _,s in summaries),summary_length_failures=sum(s['finish_reason']=='length' for _,s in summaries),major_factual_error_summaries=len(MAJOR),major_error_kind_counts=dict(Counter(v[0] for v in MAJOR.values())),summaries_with_minor_findings=len(MINOR),readers=192,reader_invalid=len(failures),reader_invalid_by_arm=dict(Counter(f['arm'] for f in failures)))
 result=dict(status='audit_complete_with_model_failures',counts=counts,summary_reviews=sorted(reviewed,key=lambda x:x['request_id']),reader_failures=failures,guards='All original parsers recomputed; strict-empty and CF-fallback rankings, summary LF fallback, 50-item exposure and usage arithmetic matched. No result changed or dropped.',truncation='36-fact summary input4095 output512 reaches cap after 28 complete source IDs and partial 29th, although summary prose is complete.',labels_read=False,llm_calls=0,review_limitations='Assistant factual review, not independent human labels. Valid fact IDs do not establish semantic support. All32 histories/summaries reviewed, no selection by recommendation outcomes. An unsolicited collaborator aggregate-quality message arrived after initial errors; no per-user labels or quality were read or used for annotations. Minor categories are qualitative, uncalibrated.',fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
 with OUT.open('x') as f: json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
 with OUT.with_suffix('.txt').open('x') as f: f.write('V2 full-cohort assistant reliability audit\n'+json.dumps(counts,indent=2)+'\n'+result['guards']+'\n'+result['review_limitations']+'\n')
 print(json.dumps(counts))

if __name__=='__main__': main()

"""Label-free factual review of the nine-user writer reliability regression."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import reader_memory_v3 as v3

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_v3'
OUT = ROOT / 'reports/interecagent_reproduction/reader_memory_dev32_v3_gate_factual_audit.json'
REVIEW = {
 'v7-26f8e6cce758c08be67c': ('no_major_error_found', 'Both dates now match facts: 2019-08-27 and 2020-02-12; both ratings5.'),
 'v7-2c60d108bbfc391d0bf9': ('no_major_error_found', '36-event histogram24x5+12x4 and 2015-2020 range correct; source-ID list complete at558 output tokens, stop.'),
 'v7-5aa7953911f1e02b8524': ('minor_wording', 'Four distinct products all5; 2017 and2019 correct, but since2017 and2019 is awkward temporal wording.'),
 'v7-5c95af4180975c477eaf': ('factually_correct_format_guard_rejection', 'January8,2017 is correct for both source events; rejected only because named-month date violates ISO-only output rule, not because date is false.'),
 'v7-6b3531cb156cb6f7b95b': ('no_major_error_found', '7of9 ratings5; latest date2021-02-04 correct.'),
 'v7-7ea14fb9d8ad06d516fb': ('major_factual_error', 'Purchasing and purchased are unsupported: source records only ratings. Later is ambiguous, not classified as definite chronology error: the4-rated beaker is2016-05-12, after most2014 ratings but before5-rated valve2016-08-22.'),
 'v7-a921ca087c5e99ca9f0b': ('factually_correct_format_guard_rejection', 'July2017 toJuly2019 correctly bounds events; rejected for non-ISO formatting only. Product enumeration redundantly mentions heat-shrink kits and omits concrete cleaner; no new preference evidence.'),
 'v7-d6f2737a8b2d1ac77860': ('major_factual_error', 'Claims three different ink cartridges plus one printer received5, but only three5-rated events exist: two cartridges and one printer. Two4-rated ink cartridges are correct. The third-party replacement is also generalized as HP.'),
 'v7-e3ba5e4127929350b8c0': ('minor_wording', '22x5+6x4 and since2010 correct. Says28 products but history has28 interactions and repeated item IDs; distinct-product interpretation is unsupported.'),
}

def main():
 rows=json.loads((ROOT/'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture/requests.json').read_text())
 facts={x['request_id']:x['history_facts'] for x in rows}
 summaries=[json.loads(p.read_text()) for p in RUN.glob('shard?/summaries/*.json')]
 assert len(summaries)==9 and {s['request_id'] for s in summaries}==set(REVIEW)
 reviews=[]
 for s in sorted(summaries,key=lambda x:x['request_id']):
  rid=s['request_id']; fs=facts[rid]
  assert v3.strict_summary(s['raw_response'],fs,s['finish_reason'])==s['parse']
  histogram=dict(Counter(str(float(f['rating'])) for f in fs))
  dates=[datetime.fromtimestamp(f['timestamp'],timezone.utc).date().isoformat() for f in fs]
  reviews.append(dict(request_id=rid,status=REVIEW[rid][0],finding=REVIEW[rid][1],summary_text=s['parse']['value']['summary_text'],parse_valid=s['parse']['valid'],parse_errors=s['parse']['errors'],finish_reason=s['finish_reason'],usage=s['usage'],actual_mode=s['actual_mode'],history_interactions=len(fs),distinct_item_ids=len({f['item_id'] for f in fs}),rating_histogram=histogram,first_date=min(dates),last_date=max(dates)))
 by_id={x['request_id']:x for x in reviews}
 assert by_id['v7-2c60d108bbfc391d0bf9']['rating_histogram']=={'5.0':24,'4.0':12}
 assert by_id['v7-e3ba5e4127929350b8c0']['rating_histogram']=={'5.0':22,'4.0':6}
 assert by_id['v7-6b3531cb156cb6f7b95b']['rating_histogram']=={'5.0':7,'4.0':2}
 result=dict(status='gate_failed_no_full_expansion',users=9,all_finish_stop=all(s['finish_reason']=='stop' for s in summaries),parse_valid=sum(s['parse']['valid'] for s in summaries),major_factual_errors=2,factually_correct_noniso_format_rejections=2,reviewer='Codex assistant; no labels opened; not independent human annotation',interpretation='Date rendering and larger cap fix the observed exact-day and truncation errors, but writer faithfulness remains inadequate on two known cases. Stop generative-summary expansion; preserve every original result. Correct facts can also be rejected by an over-conservative format rule. Do not tune further to recommendation outcomes.',unchanged='Original reader, tools and fixture preserved; separate regression report validates L0/LF identity.',reviews=reviews)
 with OUT.open('x') as f: json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
 print(json.dumps({k:v for k,v in result.items() if k!='reviews'}))

if __name__=='__main__': main()

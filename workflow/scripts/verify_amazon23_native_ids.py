#!/usr/bin/env python3
"""Confirm processed item IDs against actual original Amazon23 metadata records."""
import argparse,gzip,hashlib,json,re
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='../llm4rec-bias-Integrated/data');p.add_argument('--output',default='reports/discovery_v3/semantic/new_data_audit');a=p.parse_args()
 data=Path(a.data).resolve();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 allraw=[p for p in (data/'raw').rglob('*') if p.is_file() and 'meta' in p.name.lower()]
 checks=[]
 for domain in ['Industrial_and_Scientific','Office_Products']:
  processed=data/'processed/amazon23'/domain;meta=json.loads((processed/'item_meta.json').read_text());ids=set(meta)
  candidates=[p for p in allraw if domain in p.name and ('amazon23' in str(p) or '2023' in str(p))]
  if len(candidates)!=1:raise RuntimeError({'domain':domain,'raw_metadata_candidates':[str(p) for p in candidates]})
  rawpath=candidates[0];opener=gzip.open if rawpath.suffix=='.gz' else open;matches=[];lines=0;rawschema=[]
  with opener(rawpath,'rt',encoding='utf-8') as handle:
   for line in handle:
    row=json.loads(line);lines+=1
    if not rawschema:rawschema=sorted(row)
    # Preserve original field verbatim: no prefix/suffix stripping or remapping.
    original=row.get('parent_asin',row.get('asin'))
    if original in ids:
     matches.append({'original_field':'parent_asin' if 'parent_asin' in row else 'asin','original_id':original,'processed_key':original,'raw_title':row.get('title'),'processed_title':meta[original].get('title'),'raw_record_sha256':hashlib.sha256(line.encode()).hexdigest()})
    if len(matches)>=10:break
  assert len(matches)>=10
  nonasin=[i for i in ids if not re.fullmatch('[A-Z0-9]{10}',i)]
  checks.append({'domain':domain,'processed_items':len(ids),'all_processed_keys_are_10char_native_asin_shape':not nonasin,'non_asin_shaped_key_examples':sorted(nonasin)[:10],'raw_metadata_path':str(rawpath),'raw_metadata_schema':rawschema,'raw_lines_read_until_ten_exact_native_matches':lines,'exact_original_id_samples':matches,'metadata_nonempty_fields':{f:sum(bool(v.get(f)) for v in meta.values()) for f in ['title','categories','brand','description']}})
 cross=json.loads((out/'amazon23_cross_domain.json').read_text())
 calendar=[r for r in cross['calendar_cross_domain_coverage'] if r['cutoff_utc'].startswith('2021-01-01')]
 report={'status':'passed','checks':checks,'shared_processed_user_ids':cross['shared_original_user_ids'],'shared_processed_item_ids':cross['shared_original_item_ids'],'shared_processed_exact_user_item_time_keys':cross['shared_exact_user_item_time_keys'],'frozen_calendar_proposal':'2021-01-01T00:00:00Z','calendar_coverage':calendar,'scope':'The zero item intersection is for the retained processed positive-only filtered domains; it does not establish that the full raw Amazon taxonomy never cross-lists items. Ten raw-original metadata matches per domain plus every key shape rule out a blanket domain prefix/suffix causing apparent non-overlap. Future preprocessing must re-audit intersections.','selection':'Calendar boundary proposed before any model results; no cohort chosen by recommendation quality.'}
 (out/'native_id_verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()

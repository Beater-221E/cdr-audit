#!/usr/bin/env python3
"""Small independent recomputation of actual ndcg_at_10 / recall_at_10 fields."""
import hashlib,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text())

def main():
 prepared=ROOT/'runs/discovery_v3/llm/prepared';requests={q['id']:q for q in read(prepared/'requests.json')}
 cases={(c['request_id'],c['method']):c for c in read(prepared/'cases.json')}
 files=sorted((ROOT/'runs/discovery_v3/llm').glob('**/results.json'))
 counts=[];checks=0;seen=[]
 for path in files+[prepared/'direct_results.json']:
  rows=read(path);assert isinstance(rows,list)
  is_direct=path.name=='direct_results.json';n=0
  for r in rows:
   q=requests[r['request_id']];ranking=r['ranking'];target=q['target_id']
   if not is_direct:
    c=cases[r['request_id'],r['method']]
    assert len(ranking)==len(set(ranking)) and set(ranking)<=set(c['visible_ids'])
   expected_recall=float(target in ranking[:10])
   expected_ndcg=1/math.log2(ranking.index(target)+2) if expected_recall else 0.
   assert 'ndcg_at_10' in r and 'recall_at_10' in r,sorted(r)
   assert abs(r['ndcg_at_10']-expected_ndcg)<1e-12,(path,r['request_id'],r['method'],'ndcg')
   assert abs(r['recall_at_10']-expected_recall)<1e-12,(path,r['request_id'],r['method'],'recall')
   checks+=2;n+=1
  counts.append({'path':str(path.relative_to(ROOT)),'rows':n,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 assert sum(c['rows'] for c in counts[:-1])==1920
 assert counts[-1]['rows']==576
 report={'status':'passed','new_reader_rows':1920,'direct_rows':576,'exact_metric_assertions':checks,'metric_fields_recomputed':['ndcg_at_10','recall_at_10'],'files':counts,'note':'This supplements the frozen prompt/state/token audit. Metrics are recomputed directly from emitted item rankings and unchanged heldout targets; no experiment result is changed.'}
 out=ROOT/'reports/discovery_v3/semantic/frozen_llm_metrics_audit.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()

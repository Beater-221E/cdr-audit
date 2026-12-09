#!/usr/bin/env python3
"""Replay saved outputs with format-only normalization; no model calls/rank filling."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.metrics import parse_ranking,ranking_metrics,aggregate_results,write_results_csv
from personal_rec.cf import RankingTool


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prepared',default='runs/prepared');a=p.parse_args()
    run=Path(a.run);prep=Path(a.prepared)
    rows=json.loads((run/'results.json').read_text());requests={q['id']:q for q in json.loads((prep/'requests.json').read_text())}
    cf=RankingTool.load(prep/'cf.npz');content=RankingTool.load(prep/'content.npz')
    if not (run/'results_strict.json').exists():(run/'results_strict.json').write_text(json.dumps(rows,indent=2))
    top_n=json.loads((run/'config.json').read_text())['tool_top_n'];changed=0
    for row in rows:
        if not row['query_calls'] or row['status'].startswith('budget_infeasible') or row['status']=='invalid_tool_call':continue
        q=requests[row['request_id']];aliases={item:f'C{i+1:02d}' for i,item in enumerate(q['candidates'])};inverse={v:k for k,v in aliases.items()}
        valid=list(aliases.values())
        if row['method'].startswith('agent_'):
            tool=content if row['method'].endswith('content') else cf
            valid=[aliases[r['item_id']] for r in tool.rank_candidates(q['history'],q['candidates'],top_n)]
        saved=json.loads((run/'call_cache'/f"{row['query_calls'][-1]}.json").read_text())
        ranking=[inverse[x] for x in parse_ranking(saved['text'],valid,10)]
        status='ok' if len(ranking)==10 else 'invalid_ranking'
        changed+=int(ranking!=row['ranking'] or status!=row['status'])
        row['ranking']=ranking;row['status']=status;row['valid_ranking']=int(status=='ok');row.update(ranking_metrics(ranking,q['target_id']))
    (run/'results.json').write_text(json.dumps(rows,indent=2));write_results_csv(run/'results.csv',rows)
    fields=('ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_query_tokens','build_input_tokens','build_output_tokens','update_input_tokens','update_output_tokens','valid_ranking','tool_return_payload_tokens','tool_recall_ceiling')
    for name,groups in [('summary',('method','setting','budget')),('by_domain',('target_domain','method','setting','budget')),('by_history',('method','setting','budget','history_bin'))]:
        values=aggregate_results(rows,groups,fields);write_results_csv(run/f'{name}.csv',values);(run/f'{name}.json').write_text(json.dumps(values,indent=2))
    provenance={'rule':'accept complete [C01, C02, ...] alias lists with omitted quotes; no changes to ranks or model calls','changed_rows':changed,'parser_sha256':hashlib.sha256(Path('personal_rec/metrics.py').read_bytes()).hexdigest(),'original_results':'results_strict.json'}
    (run/'parsing_provenance.json').write_text(json.dumps(provenance,indent=2));print(json.dumps(provenance,indent=2))

if __name__=='__main__':main()

"""Strict ranking metrics; no hidden ranking fallback."""
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def parse_ranking(response, candidate_ids, limit=10):
    text=response.strip()
    if text.startswith('```'):
        text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    try: values=json.loads(text)
    except (ValueError,TypeError):
        # Accept only an unambiguous complete bracketed alias list; no prose,
        # truncated generations, inferred ranks, or missing candidates are filled.
        if re.fullmatch(r'\[\s*C\d+(?:\s*,\s*C\d+)*\s*\]',text):
            values=[part.strip() for part in text[1:-1].split(',')]
        else:
            return []
    if isinstance(values,dict): values=values.get('ranking',values.get('ids',[]))
    if not isinstance(values,list): return []
    allowed,result=set(candidate_ids),[]
    for value in values:
        if isinstance(value,str) and value in allowed and value not in result: result.append(value)
    return result[:limit]


def ranking_metrics(ranking,target_id,k=10):
    ranking=list(dict.fromkeys(ranking))
    rank=ranking.index(target_id)+1 if target_id in ranking else None
    hit=rank is not None and rank<=k
    return {f'ndcg_at_{k}':1/math.log2(rank+1) if hit else 0.,f'recall_at_{k}':float(hit)}


def history_bin(length):
    return '0-4' if length<5 else '5-19' if length<20 else '20-49' if length<50 else '50+'


def aggregate_results(rows,group_by=('method','setting','budget','history_bin'),value_fields=('ndcg_at_10','recall_at_10','input_tokens','output_tokens')):
    groups=defaultdict(list)
    for row in rows: groups[tuple(row.get(k) for k in group_by)].append(row)
    output=[]
    for key,values in sorted(groups.items(),key=lambda x:str(x[0])):
        result=dict(zip(group_by,key)); result['n']=len(values)
        for field in value_fields:
            data=[v[field] for v in values if v.get(field) is not None]
            result[field]=sum(data)/len(data) if data else None
            result[field+'_n']=len(data)
        output.append(result)
    return output


def write_results_csv(path,rows):
    path=Path(path); fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return path


class TokenLedger:
    def __init__(self): self.records=[]
    def add(self,stage,input_tokens,output_tokens,source='provider'):
        if stage not in ('build','update','query'): raise ValueError(stage)
        for value in (input_tokens,output_tokens):
            if value is not None and (not isinstance(value,int) or value<0): raise ValueError('Invalid usage')
        self.records.append(dict(stage=stage,input_tokens=input_tokens,output_tokens=output_tokens,source=source))
    def totals(self,stage=None,source=None):
        records=[r for r in self.records if (stage is None or r['stage']==stage) and (source is None or r['source']==source)]
        return {k:sum(r[k] for r in records) if all(r[k] is not None for r in records) else None for k in ('input_tokens','output_tokens')}

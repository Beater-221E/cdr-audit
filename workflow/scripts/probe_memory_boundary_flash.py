#!/usr/bin/env python3
"""User-authorized TritonAI format/usage probe; no relevance metrics."""
import argparse, json, os, sys, urllib.request, urllib.error
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_memory_boundary_api import usage_fields
root = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--control', choices=['effort_none','native_disabled'], default='effort_none')
args=parser.parse_args()
cases = json.loads((root/'runs/memory_boundary_v6/llm/prepared/cases.json').read_text())
qid = next(c['request_id'] for c in cases if c['auxiliary_cohort'])
chosen = [c for c in cases if c['request_id']==qid and c['method'] in ('cf_none','cf_summary128')]
secret = os.environ.get('TRITONAI_API_KEY') or Path('/tmp/agent4rec_triton_api_key').read_text().strip()
rows = []
for c in chosen:
    payload = dict(model='api-glm-5.3-flash', messages=c['messages'], temperature=0., max_tokens=256,
                   stream=False, chat_template_kwargs={'enable_thinking':False})
    if args.control=='effort_none': payload['reasoning_effort']='none'
    else: payload['thinking']={'type':'disabled'}
    req = urllib.request.Request('$LLM_ENDPOINT/chat/completions',
        data=json.dumps(payload).encode(), headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json'}, method='POST')
    row = dict(method=c['method'], payload=payload)
    try:
        with urllib.request.urlopen(req, timeout=120) as response: data=json.load(response)
        text=data['choices'][0]['message'].get('content') or ''
        try: aliases=json.loads(text)
        except ValueError: aliases=[]
        valid=isinstance(aliases,list) and len(aliases)==10 and all(isinstance(x,str) for x in aliases)
        valid=valid and len(set(aliases))==10 and set(aliases)<=set(c['allowed_aliases'])
        row.update(http_status=200,response=data,usage=usage_fields(data),valid_json_format=valid)
    except urllib.error.HTTPError as error: row.update(http_status=error.code)
    rows.append(row)
    output='flash_control_probe.json' if args.control=='effort_none' else 'flash_native_control_probe.json'
    (root/'reports/memory_boundary_v6'/output).write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k not in ('payload','response')},indent=2),flush=True)

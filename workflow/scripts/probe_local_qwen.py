"""Synthetic private-server check; not recommendation evidence."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
import time
import urllib.request
from transformers import AutoTokenizer
from serve_local_qwen_v4 import MODEL, chat_token_ids, digest, write

tok = AutoTokenizer.from_pretrained('data/models/Qwen2.5-7B-Instruct', local_files_only=True)
messages = [{'role':'user','content':'Return exactly this JSON array and nothing else: ["C01","C02","C03","C04","C05","C06","C07","C08","C09","C10"]'}]
ids = chat_token_ids(tok, messages)
payload = dict(model=MODEL, messages=messages, temperature=0., max_tokens=256, stream=False,
               chat_template_kwargs={'enable_thinking':False})

def call(job):
    url, index = job
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    request = urllib.request.Request(url + '/chat/completions', data=json.dumps(payload).encode(),
                                    headers={'Content-Type':'application/json'})
    try:
        response = json.loads(opener.open(request, timeout=300).read())
    except Exception as error:
        return dict(url=url, replicate=index, latency_seconds=time.monotonic()-start,
                    error=type(error).__name__ + ': ' + str(error))
    latency = time.monotonic() - start
    actual = response['local_runtime']['output_token_ids']
    assert response['usage']['prompt_tokens'] == len(ids)
    assert response['local_runtime']['input_ids_sha256'] == digest(ids)
    assert response['usage']['completion_tokens'] == len(actual)
    assert response['usage']['total_tokens'] == len(ids) + len(actual)
    assert response['choices'][0]['message']['content'] == tok.decode(actual, skip_special_tokens=True)
    return dict(url=url, replicate=index, latency_seconds=latency, response=response)

urls = sys.argv[1:] or ['http://127.0.0.1:18080/v1','http://127.0.0.1:18081/v1']
with ThreadPoolExecutor(max_workers=8) as pool:
    rows = list(pool.map(call, [(url,index) for url in urls for index in range(4)]))
passed = all('response' in row for row in rows)
report = dict(scope='synthetic transport/token accounting only', request=payload,
              exact_token_counts_passed=passed, rows=rows)
write('runs/local_qwen25_7b_v1/backend_probe_' + str(time.time_ns()) + '.json', report)
if passed:
    write('runs/local_qwen25_7b_v1/backend_probe_v4.json', report)
print(json.dumps({'passed':passed,'n':len(rows),'latency_seconds':[r['latency_seconds'] for r in rows]}))

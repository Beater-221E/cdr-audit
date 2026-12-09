"""Synthetic long-context capacity request, separate from recommendation runs."""
import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--max-output', type=int, default=512)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[2]
    tokenizer = AutoTokenizer.from_pretrained(str(root/'data/models/Qwen2.5-7B-Instruct'), local_files_only=True)
    repeats = args.tokens
    for _ in range(5):
        messages = [{'role': 'user', 'content': 'Context for a capacity test:' + ' item' * repeats + '\nNow output the word item separated by spaces repeatedly, until your response limit. Do not summarize, explain, or stop early.'}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if len(ids) == args.tokens:
            break
        repeats += args.tokens-len(ids)
    assert len(ids) == args.tokens and repeats > 0
    assert len(ids)+args.max_output <= 32768
    payload = {'model': 'Qwen2.5-7B-Instruct', 'messages': messages, 'temperature': 0, 'seed': 0, 'stop': [], 'max_tokens': args.max_output}
    run_id = 'pool-capacity-v2-' + args.base_url.split(':')[-1].replace('/v1', '')
    request = urllib.request.Request(args.base_url.rstrip('/')+'/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json', 'X-Experiment-Run': run_id, 'X-Experiment-Client-Call': run_id+'-1'})
    report = {'synthetic_capacity_probe': True, 'recommendation_quality_result': False, 'base_url': args.base_url, 'client_run_id': run_id, 'expected_prompt_tokens': len(ids), 'requested_max_output_tokens': args.max_output, 'started_unix': time.time()}
    try:
        result = json.load(urllib.request.urlopen(request, timeout=240))
        report.update(status='passed', usage=result['usage'], finish_reason=result['choices'][0]['finish_reason'])
        assert result['usage']['prompt_tokens'] == len(ids)
        assert result['usage']['completion_tokens'] == args.max_output, 'Probe stopped before requested output capacity'
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
        if isinstance(exc, urllib.error.HTTPError):
            report['response_error'] = exc.read().decode()[:4000]
    report['elapsed_seconds'] = time.time()-report['started_unix']
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
    raise SystemExit(0 if report['status']=='passed' else 1)

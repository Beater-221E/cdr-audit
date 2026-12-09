"""Tokenize frozen reader preflight payloads without issuing model calls."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--verified-prompt-limit', type=int, default=16384)
    parser.add_argument('--verified-output-limit', type=int, default=512)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[2]
    tokenizer = AutoTokenizer.from_pretrained(
        str(root / 'data/models/Qwen2.5-7B-Instruct'), local_files_only=True)
    files = sorted(Path(args.run_dir).glob('shard*/preflight_prompts/**/*.json'))
    assert len(files) == 160, ('Expected all 32 frozen users x 5 payloads', len(files))
    rows = []
    for path in files:
        raw = path.read_bytes()
        payload = json.loads(raw)
        assert payload['model'] == 'Qwen2.5-7B-Instruct', path
        assert payload['temperature'] == 0 and payload['seed'] == 0, path
        assert payload['stop'] == [], path
        count = len(tokenizer.apply_chat_template(
            payload['messages'], tokenize=True, add_generation_prompt=True,
            return_dict=False))
        output_limit = payload['max_tokens']
        rows.append({'path': str(path), 'payload_sha256': hashlib.sha256(raw).hexdigest(),
                     'prompt_tokens': count, 'max_output_tokens': output_limit,
                     'passes_verified_capacity': count <= args.verified_prompt_limit
                     and output_limit <= args.verified_output_limit})
    passed = all(row['passes_verified_capacity'] for row in rows)
    report = {
        'status': 'passed' if passed else 'failed',
        'llm_calls': 0, 'payload_count': len(rows),
        'model': 'Qwen2.5-7B-Instruct',
        'maximum_actual_prompt_tokens': max(row['prompt_tokens'] for row in rows),
        'maximum_requested_output_tokens': max(row['max_output_tokens'] for row in rows),
        'verified_prompt_limit': args.verified_prompt_limit,
        'verified_output_limit': args.verified_output_limit,
        'summary_reader_status': 'Not generated yet. Exact LS prompts must be counted after summary generation; existing LF payloads cover invalid-summary fallback.',
        'planning_prompt_maximum_with_1024_token_reserve': max(row['prompt_tokens'] for row in rows) + 1024,
        'reserve_is_not_a_verified_LS_prompt_count': True,
        'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        'payloads': rows,
    }
    output = Path(args.output)
    with output.open('x') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'payloads'}))
    raise SystemExit(0 if passed else 2)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Read-only analysis of the two completed native workflow controls; no models."""
import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def epoch(value):
    return datetime.fromisoformat(value).timestamp()


def inspect_run(name):
    path = ROOT / 'runs/interecagent_reproduction' / name
    manifest = read(path / 'manifest.json')
    result = read(path / 'result.json')
    events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
    ready = next(e for e in events if e['event'] == 'native_tools_ready')
    requests = {q['request_id']: q for q in manifest['requests']}
    rows = []
    llm_wall = 0.0
    for record in result['requests']:
        rid = record['request_id']
        ev = [e for e in events if e.get('request_id') == rid]
        starts = {e['client_call_id']: e for e in ev if e['event'] == 'llm_client_start'}
        ends = [e for e in ev if e['event'] == 'llm_client_end']
        for end in ends:
            start = starts[end['client_call_id']]
            llm_wall += epoch(end['timestamp_utc']) - epoch(start['timestamp_utc'])
        plans = [e['response']['choices'][0]['message']['content'] for e in ends
                 if e['stage'] == 'planning_and_execution']
        parse_diagnostics = []
        for content in plans:
            match = re.search(r'Action Input:\s*(.*)', content, re.S)
            payload = match.group(1).strip() if match else ''
            diagnostics = {}
            for parser, fn in [('json_loads', json.loads), ('literal_eval', ast.literal_eval)]:
                try:
                    value = fn(payload)
                    diagnostics[parser] = {'type': type(value).__name__,
                                           'is_list_of_tool_dicts': isinstance(value, list) and all(isinstance(t, dict) and 'tool_name' in t and 'input' in t for t in value)}
                except Exception as exc:
                    diagnostics[parser] = {'error': type(exc).__name__}
            parse_diagnostics.append(diagnostics)
        tool_events = [e for e in ev if e['event'] == 'tool_start']
        generic_retry = record['response'].strip() == 'Something went wrong, please retry.'
        # This audit is intentionally scoped to the two observed all-failure runs.
        # A future nontrivial response requires catalog/constraint checks, not auto-pass.
        assert generic_retry and not tool_events, 'New nontrivial output requires semantic audit'
        rows.append({
            'request_id': rid, 'query': requests[rid]['query'],
            'status': record['status'], 'task_fulfilled': False,
            'valid_recommendation_count': 0, 'final_response': record['response'],
            'actual_tool_calls': len(tool_events),
            'actual_tools': [e.get('tool') for e in tool_events],
            'actual_llm_calls': record['client_api_invocations'],
            'api_errors': record['client_api_errors'],
            'usage': record['usage'], 'elapsed_seconds': record['elapsed_seconds'],
            'failure_stage': 'plan parsing before any tool execution',
            'planner_outputs': plans, 'direct_parse_diagnostics': parse_diagnostics,
            'placeholder_in_generated_plan': any(re.search(r'BEAUTY_PRODUCT\d+', p) for p in plans),
            'action_input_has_outer_double_quotes': all(re.search(r'Action Input:\s*"', p) for p in plans),
        })
    counts = Counter(e.get('tool') for e in events if e['event'] == 'tool_start')
    return {
        'name': name, 'run_id': manifest['run_id'], 'demo_mode': manifest['arguments']['demo_mode'],
        'status': result['status'], 'cases': rows, 'request_count': len(rows),
        'fulfilled_cases': 0, 'valid_recommendations': 0,
        'actual_tool_calls': sum(counts.values()),
        'tool_calls_by_name': {tool: counts[tool] for tool in ready['tools']},
        'llm_calls': result['client_api_invocations'], 'api_errors': result['client_api_errors'],
        'usage': result['usage'],
        'timing': {
            'manifest_mtime_to_tools_ready_seconds': epoch(ready['timestamp_utc']) - (path / 'manifest.json').stat().st_mtime,
            'sum_client_llm_wall_seconds': llm_wall,
            'sum_request_elapsed_seconds': sum(row['elapsed_seconds'] for row in rows),
            'manifest_mtime_to_result_mtime_seconds': (path / 'result.json').stat().st_mtime - (path / 'manifest.json').stat().st_mtime,
            'initialization_scope': 'File timestamp proxy includes imports, gallery embeddings and tool setup; encoder time was not separately instrumented.',
            'approval_seconds': None,
            'approval_scope': 'Not instrumented in experiment artifacts; tool approval timeouts are not model runtime.',
        },
        'artifacts': {file: {'path': str((path / file).relative_to(ROOT)), 'sha256': hashlib.sha256((path / file).read_bytes()).hexdigest()}
                      for file in ['manifest.json', 'result.json', 'events.jsonl']},
        'quality_metrics': None,
    }, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/interecagent_reproduction/native_controls_audit.json')
    args = parser.parse_args()
    baseline, a = inspect_run('native_smoke_v3')
    control, b = inspect_run('native_smoke_v4_zero_demo')
    diff = {key: [a['arguments'].get(key), b['arguments'].get(key)]
            for key in set(a['arguments']) | set(b['arguments'])
            if a['arguments'].get(key) != b['arguments'].get(key)}
    assert set(diff) == {'demo_mode', 'output_dir'}, diff
    matches = {key: a[key] == b[key] for key in ['vendor_commit', 'requests', 'resource_hashes', 'settings_sha256', 'source_hashes', 'fixed_settings']}
    assert all(matches.values()), matches
    report = {
        'status': 'completed_failure_audit',
        'scope': 'Six synthetic requests over the real Beauty catalog. Workflow compatibility only; no held-out recommendation labels or quality metrics.',
        'runs': [baseline, control], 'argument_differences': diff,
        'controlled_inputs_equal': matches,
        'name_correction': 'Mapping Tool is the valid official native MapTool name; it is not a name error.',
        'finding': 'Both fixed-three and zero-demo settings fail 6/6 before tool execution. Removing demonstrations alone does not resolve local Qwen output/parser incompatibility.',
        'evidence_boundary': 'This tests this local 7B model with these unmodified prompts and parser. It neither falsifies the published GPT-4 results nor proves that a larger model is required.',
        'placeholder_origin': 'The upstream BufferStore tool description itself includes BEAUTY_PRODUCT1/2/3 placeholders. They remain in zero-demo prompts.',
        'format_contract_evidence': 'Upstream prompt/tool.py:116 asks for a List of Dict, while line 117 illustrates a quoted and escaped JSON string. Agent ToolBox lines 75-80 decode only once and expect a list. Both observed runs emitted outer-quoted Action Input. This supports an interface/prompt compatibility diagnosis, not an isolated model-size conclusion.',
        'no_postprocessing': 'Generated plans and final outputs were not repaired, rerun or completed by a ranker.',
        'cost_authority': 'Reported successful-response token usage is actual client usage. Physical server ledger must be reconciled separately for hidden retries or lost responses.',
        'next_round_acceleration': {
            'proposal_only_not_executed': True,
            'design': 'Cache each upstream SentBERTEngine corpus embedding once using the existing CUDA-capable environment; load the same ordered float32 vectors in the CPU reproduction adapter. Cache keys include exact ordered text, catalog/column hashes, GTE revision, tokenizer/pooling/truncation/normalization settings and software versions. Query encoding can remain one short CPU call.',
            'validation': 'Before reuse, compare deterministic representative CPU and GPU float32 embeddings and cosine scores, log maximum absolute/relative errors and top-k disagreements. Preserve original row order and tie handling; validate near-ties separately. Agree a numerical tolerance before measurement; do not assert bitwise equivalence.',
            'boundary': 'No vendor change or new encoding/model run was made by this audit. The already cached local GTE weights avoid download work.',
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    lines = [report['scope'], '', 'Run | fulfilled | tool calls | LLM calls | input tokens | output tokens | valid recommendations']
    for run in report['runs']:
        usage = run['usage']['successful_response_usage_sum']
        lines.append(f"{run['name']} | 0/6 | {run['actual_tool_calls']} | {run['llm_calls']} | {usage['prompt_tokens']} | {usage['completion_tokens']} | 0")
        timing = run['timing']
        lines.append(f"Initialization proxy: {timing['manifest_mtime_to_tools_ready_seconds']:.2f}s; client LLM wall: {timing['sum_client_llm_wall_seconds']:.2f}s; request execution: {timing['sum_request_elapsed_seconds']:.2f}s.")
        for row in run['cases']:
            lines.append(f"  {row['request_id']}: failed before tools; 0 valid recommendations; {row['actual_llm_calls']} planner call.")
    lines += ['', report['finding'], report['name_correction'], report['placeholder_origin'], report['evidence_boundary'], report['cost_authority'],
              'Initialization proxy includes imports/gallery/tool construction. Approval delay and isolated encoder time were not instrumented.',
              'No further prompt search or CPU gallery reinitialization is performed this round.',
              'Next-round proposal: compute exact ordered GTE corpus vectors once on the available GPU, cache with full provenance, then validate CPU/GPU numerical and retrieval agreement before reuse.']
    args.output.with_suffix('.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'status': report['status'], 'output': str(args.output), 'runs': [{k: r[k] for k in ['name', 'fulfilled_cases', 'actual_tool_calls', 'llm_calls', 'timing']} for r in report['runs']]}, indent=2))


if __name__ == '__main__':
    main()

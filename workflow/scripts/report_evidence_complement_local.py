#!/usr/bin/env python3
"""Unchanged v8 statistics, with explicit local-token and compute provenance."""
from __future__ import annotations
import argparse
import html
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_evidence_complement as original
from run_evidence_complement_local import LOCAL_ROOT
read, write, sha, ROOT = original.read, original.write, original.sha, original.ROOT


def local_report(args):
    from local_alias_normalization import diagnostics
    rows = original.load_jsonl(Path(args.api) / 'confirmation/predictions.jsonl')
    prepared = original.read(Path(args.prepared) / 'confirmation_reserve.json')
    allowed = {case['request_id']:list(case['aliases'].values()) for case in prepared}
    for row in rows:
        expected = diagnostics(row['response'], allowed[row['request_id']])
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError('Local raw/canonical parser diagnostic mismatch')
    original.report(args)
    output = Path(args.output)
    result = read(output / 'results.json')
    config = read(Path(args.api) / 'config.json')
    attempts = original.load_jsonl(Path(args.api) / 'calls.jsonl')
    latencies = [row['elapsed_seconds'] for row in attempts
                 if isinstance(row.get('elapsed_seconds'), (int, float))]
    provenance = dict(model=config['model'], provider_identity=config['provider_identity'],
        model_manifest_sha256=config['model_manifest_sha256'],
        token_accounting=config['token_accounting'], budget_scope=config['budget_scope'],
        imported_hosted_generations=0, inference_service='existing allocated local GPU pod',
        local_http_attempts=len(attempts), recorded_latency_attempts=len(latencies),
        sum_recorded_request_latency_seconds=sum(latencies) if latencies else None,
        compute_note='Local inference consumes GPU compute. Request latency sums include queueing and are not additive GPU-hours; retained server ledger supplies batching and timing. No API token price is assumed.')
    provenance['alias_format_diagnostics'] = dict(reader_rows=len(rows), raw_strict_valid=sum(row['raw_strict_valid'] for row in rows), alias_normalized=sum(row['alias_normalized'] for row in rows), canonical_valid=sum(row['canonical_valid'] for row in rows), policy='Post-preflight lexical alias correction only; raw response and rank order preserved; no generated answer repeated.')
    lineage_path = Path(args.api).parent / 'imported_call_provenance.json'
    if lineage_path.exists():
        lineage = read(lineage_path)
        imported_attempts = sum(sum(name.startswith('attempt_') for name in call['source_files_sha256']) for call in lineage['calls'])
        imported_responses = sum(sum(name.startswith('response_') for name in call['source_files_sha256']) for call in lineage['calls'])
        provenance['physical_reuse'] = dict(imported_calls=lineage['physical_calls'], imported_attempts=imported_attempts, active_attempts=len(attempts), new_inference_attempts=len(attempts)-imported_attempts, new_successful_response_attempts=sum(row.get('status')=='response_saved' for row in attempts)-imported_responses, provenance_sha256=sha(lineage_path), cost_rule='Imported physical attempts are already counted once in the active ledger. Do not add the archived raw-format namespace again.')
    result['local_execution'] = provenance
    write(output / 'results.json', result)
    page = (output / 'index.html').read_text()
    page = page.replace('Same reference cap is not exact equal GLM token consumption.',
        'Memory budgets use the exact frozen Qwen tokenizer. Whole prompts and output lengths still differ; all actual tokens are reported.')
    addition = '<h2>Local model and compute provenance</h2><pre>' + html.escape(str(provenance)) + '</pre>'
    page = page.replace('</body>', addition + '</body>') if '</body>' in page else (page.replace('</html>', addition + '</html>') if '</html>' in page else page + addition)
    (output / 'index.html').write_text(page)
    done = read(output / 'DONE.json')
    done['results_sha256'] = sha(output / 'results.json')
    done['backend'] = 'local_qwen25_7b'
    write(output / 'DONE.json', done)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['freeze', 'report'])
    p.add_argument('--prepared', default=str(ROOT / 'runs/evidence_complement_v8/prepared'))
    p.add_argument('--api', default=str(LOCAL_ROOT / 'api'))
    p.add_argument('--overlay', default=str(LOCAL_ROOT / 'inference_overlay.json'))
    p.add_argument('--assets', required=True)
    p.add_argument('--confirmation-freeze', default=str(LOCAL_ROOT / 'confirmation_freeze.json'))
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if args.command == 'freeze':
        original.precision_freeze(args)
    else:
        local_report(args)


if __name__ == '__main__':
    main()

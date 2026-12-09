#!/usr/bin/env python3
"""Snapshot operational state without inspecting held-out recommendation metrics."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import html
import json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    backend = ROOT / 'runs/local_qwen25_7b_v1'
    manifest = read(backend / 'model_manifest_v4.json')
    snapshot = dict(
        updated_utc=datetime.now(timezone.utc).isoformat(),
        model=manifest['model'], fingerprint=manifest['system_fingerprint'],
        backend_validation=read(backend / 'backend_validation_v4.json'),
        notes=[
            'Fresh local Qwen summaries and rankings; hosted-model outputs are not pooled.',
            'The original histories, candidate pools, CF state and scientific contrasts are retained.',
            'C1..C9 may be padded to C01..C09 only when uniquely allowed; order and raw responses are preserved.',
            'Original strict validity and canonical validity are distinct; prior failures remain archived.',
            'Token usage is actual chat-template input and generated output including EOS, excluding padding.',
            'GPU inference has a compute cost. Synthetic backend probes are not recommendation results.',
            'A separately frozen operational amendment uses a 200-response window at 95%; per-method completion gates and original failures are retained.',
        ], experiments={})
    for version, directory, cohort, pod in (
        ('v7', 'evidence_coverage_v7', '96 development; 2000 confirmation; repeats and auxiliary controls', 'user-1929223'),
        ('v8', 'evidence_complement_v8', '96 development; 563 confirmation', 'user-1928703'),
    ):
        run = ROOT / 'runs' / directory / 'local_qwen7b_v1'
        epoch2 = run.with_name('local_qwen7b_v1_epoch2')
        if version == 'v7' and (epoch2 / 'technical_overlay.json').exists():
            run = epoch2
        row = dict(run_directory=str(run), gpu_pod=pod, gpus=4 if version == 'v7' else 2,
                   cohort=cohort, execution=read(run / 'execution_status.json'),
                   launcher=read(run / 'launcher.json'),
                   health=read(run / 'api/health.json'),
                   halt=read(run / 'api/HALTED.json'),
                   scientific_done=bool((run / 'SCIENTIFIC_DONE.json').exists()))
        freeze = run / ('local_freeze.json' if version == 'v7' else 'execution_gate.json')
        if version == 'v8' and (run / 'execution_gate_epoch2.json').exists():
            freeze = run / 'execution_gate_epoch2.json'
        overlay = run / ('technical_overlay.json' if version == 'v7' else 'technical_overlay_epoch2.json')
        if version == 'v8' and (run / 'execution_gate_epoch2b.json').exists():
            freeze = run / 'execution_gate_epoch2b.json'
            overlay = run / 'technical_overlay_epoch2b.json'
        row['technical_overlay_path'] = str(overlay)
        row['technical_overlay_sha256'] = hashlib.sha256(overlay.read_bytes()).hexdigest() if overlay.exists() else None
        row['freeze_path'] = str(freeze)
        row['freeze_sha256'] = hashlib.sha256(freeze.read_bytes()).hexdigest() if freeze.exists() else None
        if version == 'v7' and row['freeze_sha256']:
            row['execution_location'] = 'inside existing GPU pod; direct localhost inference'
            if row['technical_overlay_sha256']:
                row['resume_command'] = (
                    "kubectl exec user-1929223 -- bash -c 'cd /home/user/agent4rec && exec "
                    '/home/user/.conda/envs/bias/bin/python -B scripts/run_evidence_coverage_local_epoch2.py launch '
                    '--approved-overlay-sha256 ' + row['technical_overlay_sha256'] + "'")
        elif version == 'v8':
            row['execution_location'] = 'headnode driver with supervised localhost forwarding'
            row['resume_command'] = (
                'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 '
                '$PROJECT_HOME/.conda/envs/bias/bin/python -B '
                'scripts/run_evidence_complement_local_epoch2.py driver --technical-overlay '
                + str(overlay.relative_to(ROOT)) + ' --gate ' + str(freeze.relative_to(ROOT)))
        row['resume_note'] = 'Use the preserved freeze and caches; do not start a second driver while one is alive.'
        snapshot['experiments'][version] = row
    target = ROOT / 'reports/local_model_restart_2026_11_08'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.with_suffix('.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
    rendered = '<!doctype html><meta charset="utf-8"><title>Local v7/v8 restart</title>'
    rendered += '<style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
    rendered += '<h1>Local v7/v8 restart — operational snapshot</h1>'
    rendered += '<p>This records execution health, not recommendation-quality conclusions. It is a timestamped snapshot; run the command below to refresh it.</p>'
    rendered += '<pre>python -B scripts/report_local_restart.py</pre>'
    rendered += '<pre>' + html.escape(json.dumps(snapshot, ensure_ascii=False, indent=2)) + '</pre>'
    target.with_suffix('.html').write_text(rendered)
    print(target.with_suffix('.html'))


if __name__ == '__main__':
    main()

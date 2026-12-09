#!/usr/bin/env python3
"""Disclosed monitoring amendment; frozen v8 science and cache identities stay fixed."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_overlay(path):
    overlay = read(path)
    if overlay.get('schema') != 'v8-local-monitoring-epoch2' or overlay.get('approved') is not True:
        raise ValueError('Reviewed technical monitoring overlay required')
    if overlay.get('rolling_window') != 200 or overlay.get('minimum_valid_in_window') != 190:
        raise ValueError('Frozen monitoring rule changed')
    if overlay.get('minimum_completed_method_fraction') != .95:
        raise ValueError('Completed-method validity rule changed')
    for name, expected in overlay['expected_sha256'].items():
        if sha(name) != expected:
            raise ValueError('Technical overlay dependency changed: ' + name)
    from run_evidence_complement_local import digest
    if digest(read(overlay['api_config'])) != overlay['api_config_digest']:
        raise ValueError('Frozen scientific request identity changed')
    return overlay

def install_monitor(path):
    overlay = verify_overlay(path)
    import evidence_coverage_recovery_runtime as runtime
    from local_epoch_health import EpochHealth
    runtime.RecoveryHealth = EpochHealth
    return overlay

def annotate_report(args, path):
    from run_evidence_complement_local import write
    overlay = verify_overlay(path)
    out = Path(args.output)
    result = read(out / 'results.json')
    provenance = dict(technical_overlay=str(Path(path).resolve()), technical_overlay_sha256=sha(path),
        prior_window=20, rolling_window=200, minimum_valid_in_window=190,
        minimum_completed_method_fraction=.95, all_failed_rows_retained=True,
        scientific_config_unchanged=True, generated_responses_resampled=False,
        disclosure=overlay['disclosure'])
    result.setdefault('local_execution', {})['monitoring_amendment'] = provenance
    write(out / 'results.json', result)
    page = (out / 'index.html').read_text()
    addition = '<h2>Disclosed runtime monitoring amendment</h2><pre>' + html.escape(str(provenance)) + '</pre>'
    page = page.replace('</body>', addition + '</body>') if '</body>' in page else (page.replace('</html>', addition + '</html>') if '</html>' in page else page + addition)
    (out / 'index.html').write_text(page)
    done = read(out / 'DONE.json')
    done['results_sha256'] = sha(out / 'results.json')
    done['technical_overlay_sha256'] = sha(path)
    write(out / 'DONE.json', done)

def dispatch(action, technical_overlay, arguments):
    verify_overlay(technical_overlay)
    if action == 'inference':
        install_monitor(technical_overlay)
        import run_evidence_complement_local as original
    elif action == 'report':
        import report_evidence_complement_local as original
        saved_report = original.local_report
        def amended_report(args):
            saved_report(args)
            annotate_report(args, technical_overlay)
        original.local_report = amended_report
    elif action == 'driver':
        import run_evidence_complement_local_formal as original
        class TechnicalDriver(original.Driver):
            def command(self, stage, command):
                verify_overlay(technical_overlay)
                command = list(command)
                mapping = {'scripts/run_evidence_complement_local.py': 'inference',
                           'scripts/report_evidence_complement_local.py': 'report'}
                if command[0] not in mapping:
                    raise ValueError('Unexpected scientific subprocess')
                forwarded = ['scripts/run_evidence_complement_local_epoch2.py', mapping[command[0]],
                             '--technical-overlay', str(technical_overlay), *command[1:]]
                return super().command(stage, forwarded)
        original.Driver = TechnicalDriver
    else:
        raise ValueError('Unknown dispatch action')
    sys.argv = [str(Path(original.__file__)), *arguments]
    original.main()

def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('action', choices=['driver', 'inference', 'report'])
    parser.add_argument('--technical-overlay', required=True)
    args, remaining = parser.parse_known_args()
    dispatch(args.action, Path(args.technical_overlay).resolve(), remaining)

if __name__ == '__main__': main()

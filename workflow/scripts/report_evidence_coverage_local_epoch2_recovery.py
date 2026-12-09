#!/usr/bin/env python3
"""Report-only Path adapter; frozen science and all inference remain untouched."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import report_evidence_coverage_local_epoch2 as frozen

epoch = frozen.epoch
RECOVERY = epoch.EPOCH / 'report_recovery_v1'
original_save = frozen.original_save


def path_adapter(args, result, requests, index):
    args.output = Path(args.output)
    return original_save(args, result, requests, index)


def self_test():
    args = SimpleNamespace(output='/tmp/report-adapter-test')
    result = {'unchanged': object()}
    requests, index = [object()], {1: object()}
    def fake(a, r, q, i):
        assert isinstance(a.output, Path)
        assert r is result and q is requests and i is index
        return 'passed'
    with patch(__name__ + '.original_save', fake):
        assert path_adapter(args, result, requests, index) == 'passed'
    print('REPORT PATH ADAPTER TEST PASSED', flush=True)


def main():
    self_test()
    epoch.guard(formal=True)
    for command in ('confirmation', 'auxiliary'):
        epoch.local.validate(epoch.local.OUTPUT, command, 'confirmation')
    log = epoch.EPOCH / 'logs/report.log'
    if "AttributeError: 'str' object has no attribute 'mkdir'" not in log.read_text():
        raise ValueError('Unexpected original report failure')
    files = [Path(__file__), log, epoch.EPOCH / 'execution_status.json',
             epoch.EPOCH / 'local_freeze.json', epoch.EPOCH / 'technical_overlay.json',
             epoch.local.OUTPUT / 'confirmation/predictions.jsonl',
             epoch.local.OUTPUT / 'calls.jsonl', epoch.local.OUTPUT / 'call_results.jsonl']
    receipt = dict(schema='v7-report-only-path-adapter-v1',
        approved_by='root_explicit_report_only_recovery',
        change='Convert output str back to pathlib.Path immediately before original save_report.',
        statistical_functions_unchanged=True, inference_calls=0,
        original_halt_and_frozen_sources_preserved=True,
        source_sha256={str(p): epoch.local.sha(p) for p in files})
    epoch.local.freeze(RECOVERY / 'provenance.json', receipt)
    frozen.original_save = path_adapter
    frozen.report.r.save_report = frozen.save
    def no_network(*args, **kwargs):
        raise AssertionError('Report recovery forbids HTTP/inference calls')
    with patch('urllib.request.urlopen', no_network):
        frozen.report.main()
    for name, expected in receipt['source_sha256'].items():
        if epoch.local.sha(name) != expected:
            raise ValueError('Source changed during report recovery: ' + name)
    epoch.verify()
    audit = epoch.costs()
    manifest = epoch.local.read(epoch.REPORT / 'manifest.json')
    for name, record in manifest['outputs'].items():
        if epoch.local.sha(epoch.REPORT / name) != record['sha256']:
            raise ValueError('Report output hash mismatch: ' + name)
    done = dict(status='valid_completed_independent_local_replication',
        selected_users=2000, finished_utc=datetime.now(timezone.utc).isoformat(),
        scientific_freeze_sha256=epoch.local.sha(epoch.EPOCH / 'local_freeze.json'),
        technical_overlay_sha256=epoch.local.sha(epoch.EPOCH / 'technical_overlay.json'),
        report_recovery_provenance_sha256=epoch.local.sha(RECOVERY / 'provenance.json'),
        report_sha256=epoch.local.sha(epoch.REPORT / 'results.json'),
        report=str(epoch.REPORT / 'index.html'), cost_audit=audit,
        original_execution_status_preserved='halted at report; report-only Path adapter completed')
    epoch.local.freeze(RECOVERY / 'DONE.json', done)
    epoch.local.freeze(epoch.EPOCH / 'SCIENTIFIC_DONE.json', done)
    print('V7 FINAL REPORT RECOVERY COMPLETED', done['report_sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['self-test', 'run'])
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
    else:
        main()

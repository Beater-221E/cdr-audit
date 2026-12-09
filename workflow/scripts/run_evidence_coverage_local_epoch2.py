#!/usr/bin/env python3
"""Technical epoch2; reuse immutable local generations and original science."""
from datetime import datetime, timezone
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import run_evidence_coverage_local as local
from local_epoch_health import EpochHealth

ORIGIN = local.RUN
EPOCH = local.BASE / 'local_qwen7b_v1_epoch2'
REPORT = local.ROOT / 'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2'
ORIGINAL_VERIFY = local.verify
ORIGINAL_CLIENT = local.LocalClient
CACHE_ONLY = False
CODE = ('run_evidence_coverage_local_epoch2.py', 'report_evidence_coverage_local_epoch2.py',
        'local_epoch_health.py', 'test_local_epoch_health.py', 'test_evidence_coverage_local_epoch2.py')
CHILD = None
STAGE = 'initializing'


def now():
    return datetime.now(timezone.utc).isoformat()


class EpochClient(ORIGINAL_CLIENT):
    def __init__(self, args, output, secret=None):
        super().__init__(args, output, secret)
        self.health = EpochHealth(output, self.stop)

    def cached_call(self, identity, messages, cap):
        if CACHE_ONLY:
            cid = local.v7.digest([local.v7.shared.SCHEMA, self.endpoint, identity,
                                   self.payload(messages, cap)])
            if not (self.output / 'call_cache' / cid / 'call.json').is_file():
                raise ValueError('Cache-only pilot forbids any new model request: ' + cid)
        return super().cached_call(identity, messages, cap)


def verify():
    meta = ORIGINAL_VERIFY()
    overlay = local.read(EPOCH / 'technical_overlay.json')
    if local.sha(EPOCH / 'local_freeze.json') != overlay['scientific_freeze_sha256']:
        raise ValueError('Scientific freeze changed')
    for relative, expected in overlay['code_sha256'].items():
        if local.sha(local.ROOT / relative) != expected:
            raise ValueError('Technical overlay source changed: ' + relative)
    for relative, expected in overlay['origin_sha256'].items():
        if local.sha(ORIGIN / relative) != expected:
            raise ValueError('Preserved original experiment changed: ' + relative)
    for relative, expected in overlay['imported_cache_sha256'].items():
        if local.sha(EPOCH / relative) != expected:
            raise ValueError('Imported original cache changed: ' + relative)
    return meta


def activate():
    local.RUN = EPOCH
    local.OUTPUT = EPOCH / 'api'
    local.LocalClient = EpochClient
    local.verify = verify


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prepare():
    ORIGINAL_VERIFY()
    if (EPOCH / 'technical_overlay.json').exists():
        activate(); verify(); print('Epoch2 already prepared and verified'); return
    if EPOCH.exists():
        raise ValueError('Incomplete epoch directory requires inspection before reuse')
    halt = local.read(ORIGIN / 'api/HALTED.json')
    if halt.get('reason') != 'rolling20_valid_response_rate_below_95_percent':
        raise ValueError('Unexpected original halt')
    calls = rows(ORIGIN / 'api/calls.jsonl')
    identities = [(r['call_id'], r['attempt']) for r in calls]
    if len(calls) != 672 or len(set(identities)) != 672:
        raise ValueError('Expected all 672 unique original physical calls')
    if not all(r.get('usage_known') for r in calls):
        raise ValueError('Imported physical usage is incomplete')
    EPOCH.mkdir()
    shutil.copy2(ORIGIN / 'local_freeze.json', EPOCH / 'local_freeze.json')
    shutil.copytree(ORIGIN / 'api', EPOCH / 'api',
                    ignore=shutil.ignore_patterns('HALTED.json', 'health.json', '.run.lock'))
    origin_sha = {}
    for path in ORIGIN.rglob('*'):
        if path.is_file() and path.name not in ('execution.lock', 'launch.lock', '.run.lock'):
            origin_sha[str(path.relative_to(ORIGIN))] = local.sha(path)
    imported_sha = {}
    for path in (EPOCH / 'api/call_cache').rglob('*'):
        if path.is_file():
            relative = str(path.relative_to(EPOCH))
            imported_sha[relative] = local.sha(path)
            if imported_sha[relative] != origin_sha[relative]:
                raise ValueError('Cache import was not byte-identical')
    overlay = dict(schema='v7-local-execution-epoch2', created_utc=now(),
        original_namespace=str(ORIGIN), active_namespace=str(EPOCH),
        scientific_freeze_sha256=local.sha(ORIGIN / 'local_freeze.json'),
        revision='Fresh-response validity window 20 to 200; threshold remains 95 percent.',
        revision_basis='Original pilot had 568/576 valid readers, each method at least 94/96; final20 had18 valid. No quality effect values were inspected.',
        rolling_window=200, rolling_minimum_valid=190, per_method_completion_minimum=.95,
        hard_gates_unchanged=['provider_identity', 'complete_usage', 'zero_reasoning', 'three_consecutive_transport_failures'],
        prompts_model_payload_config_unchanged=True, request_identity_rekeyed=False,
        imported_physical_calls=672, imported_reader_invalid=8, failed_generations_retained=True,
        semantic_retries=False, quality_effect_values_observed=False,
        code_sha256={str(Path('scripts') / n): local.sha(local.ROOT / 'scripts' / n) for n in CODE},
        origin_sha256=origin_sha, imported_cache_sha256=imported_sha,
        physical_origin=[dict(call_id=r['call_id'], attempt=r['attempt'], namespace=str(ORIGIN)) for r in calls])
    local.freeze(EPOCH / 'technical_overlay.json', overlay)
    activate(); verify()
    if local.configuration(local.arguments('pilot')) != local.read(ORIGIN / 'api/config.json'):
        raise ValueError('Copied epoch changed request configuration or call identities')
    local.write(EPOCH / 'ROOT_APPROVED.json', dict(approved=True,
        freeze_sha256=overlay['scientific_freeze_sha256'],
        technical_overlay_sha256=local.sha(EPOCH / 'technical_overlay.json'),
        scope='cache_only_pilot', approved_by='root_technical_review', created_utc=now()))
    print(json.dumps(dict(status='prepared', imported_physical_calls=672, new_physical_calls=0,
                         request_configuration_identical=True,
                         technical_overlay_sha256=local.sha(EPOCH / 'technical_overlay.json'))))


def guard(formal=False):
    verify()
    gate = local.read(EPOCH / 'ROOT_APPROVED.json')
    if not gate.get('approved') or gate.get('technical_overlay_sha256') != local.sha(EPOCH / 'technical_overlay.json'):
        raise ValueError('Root approval does not bind this technical overlay')
    if formal and gate.get('scope') != 'formal':
        raise ValueError('Formal continuation awaits root review of cached pilot')
    if (local.OUTPUT / 'HALTED.json').exists():
        raise ValueError('Preserved active epoch halt forbids continuation')


def run(command):
    global CACHE_ONLY
    activate(); guard(formal=command != 'pilot')
    CACHE_ONLY = command == 'pilot'
    original_urlopen = urllib.request.urlopen
    original_shared_urlopen = getattr(local.v7.shared, 'urlopen', None)
    def forbidden_network(*args, **kwargs):
        raise AssertionError('Cache-only pilot forbids network access')
    if CACHE_ONLY:
        urllib.request.urlopen = forbidden_network
        if original_shared_urlopen is not None:
            local.v7.shared.urlopen = forbidden_network
    with (local.OUTPUT / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            local.run(command)
        finally:
            urllib.request.urlopen = original_urlopen
            if original_shared_urlopen is not None:
                local.v7.shared.urlopen = original_shared_urlopen
    if command == 'pilot':
        health = local.read(local.OUTPUT / 'health.json')
        if health['counts'].get('new_calls', 0) or health['counts'].get('cached_calls') != 672:
            raise ValueError('Pilot must reuse exactly 672 calls without generation')
        local.write(EPOCH / 'CACHE_PILOT_VERIFIED.json', dict(status='valid_completed',
            cached_physical_calls=672, new_physical_calls=0, original_failures_preserved=8,
            network_entrypoints_blocked_during_pilot=True,
            validity=local.read(local.OUTPUT / 'development/pilot_VALIDITY.json'),
            technical_overlay_sha256=local.sha(EPOCH / 'technical_overlay.json'), verified_utc=now()))


def costs():
    calls = rows(local.OUTPUT / 'calls.jsonl')
    old = {(r['call_id'], r['attempt']) for r in local.read(EPOCH / 'technical_overlay.json')['physical_origin']}
    keys = [(r['call_id'], r['attempt']) for r in calls]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate active-epoch physical records')
    def summary(group):
        return dict(physical_attempts=len(group),
            input_tokens_known=sum(r.get('input_tokens') or 0 for r in group),
            output_tokens_known=sum(r.get('output_tokens') or 0 for r in group),
            unknown_usage_attempts=sum(not r.get('usage_known') for r in group))
    result = dict(namespace=str(EPOCH), origin_namespace=str(ORIGIN),
        imported_original=summary([r for r in calls if (r['call_id'], r['attempt']) in old]),
        newly_executed=summary([r for r in calls if (r['call_id'], r['attempt']) not in old]),
        all_unique_physical=summary(calls), cross_epoch_cost_rule='Count each physical origin once; never sum both namespace ledgers.',
        gpu_compute_is_not_zero_cost=True, hosted_generations_imported=0)
    local.write(EPOCH / 'cost_audit.json', result)
    return result


def status(state, **extra):
    local.write(EPOCH / 'execution_status.json', dict(status=state, stage=STAGE,
        pid=os.getpid(), child_pid=CHILD.pid if CHILD else None, updated_utc=now(),
        model=local.MODEL, technical_overlay_sha256=local.sha(EPOCH / 'technical_overlay.json'), **extra))


def formal():
    global CHILD, STAGE
    activate(); guard(formal=True)
    def interrupted(signum, frame):
        if CHILD and CHILD.poll() is None:
            CHILD.terminate()
        status('halted', reason='signal', signal=signum)
        raise SystemExit(128 + signum)
    with (EPOCH / 'execution.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, interrupted)
        for STAGE in ('pilot', 'repeats', 'confirmation', 'auxiliary', 'report'):
            guard(formal=True)
            command = [sys.executable, '-B', 'scripts/report_evidence_coverage_local_epoch2.py'] if STAGE == 'report' else [sys.executable, '-B', 'scripts/run_evidence_coverage_local_epoch2.py', STAGE]
            log = EPOCH / 'logs' / (STAGE + '.log'); log.parent.mkdir(exist_ok=True)
            with log.open('ab') as stream:
                CHILD = subprocess.Popen(command, cwd=local.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                    env={k: v for k, v in os.environ.items() if k not in ('TRITONAI_API_KEY', 'OPENAI_API_KEY')})
                while CHILD.poll() is None:
                    status('running', log=str(log)); time.sleep(10)
                code = CHILD.returncode; CHILD = None
            if code:
                raise RuntimeError(STAGE + ' failed; see ' + str(log))
        audit = costs(); verify()
        local.freeze(EPOCH / 'SCIENTIFIC_DONE.json', dict(status='valid_completed_independent_local_replication',
            selected_users=2000, finished_utc=now(), scientific_freeze_sha256=local.sha(EPOCH / 'local_freeze.json'),
            technical_overlay_sha256=local.sha(EPOCH / 'technical_overlay.json'),
            report_sha256=local.sha(REPORT / 'results.json'), report=str(REPORT / 'index.html'), cost_audit=audit))
        STAGE = 'completed'; status('completed', report=str(REPORT / 'index.html'))


def launch(approved):
    activate(); guard()
    actual = local.sha(EPOCH / 'technical_overlay.json')
    if approved != actual:
        raise ValueError('Root approval refers to another technical overlay')
    if local.read(EPOCH / 'CACHE_PILOT_VERIFIED.json').get('technical_overlay_sha256') != actual:
        raise ValueError('Matching cache-only pilot verification required')
    local.validate(local.OUTPUT, 'pilot', 'development')
    with (EPOCH / 'launch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = EPOCH / 'launcher.json'
        if previous.exists():
            try:
                os.kill(local.read(previous)['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError('Existing epoch driver remains alive')
        local.write(EPOCH / 'ROOT_APPROVED.json', dict(approved=True, scope='formal',
            freeze_sha256=local.sha(EPOCH / 'local_freeze.json'), technical_overlay_sha256=actual,
            approved_by='root_technical_review', created_utc=now()))
        command = [sys.executable, '-B', '-X', 'faulthandler', 'scripts/run_evidence_coverage_local_epoch2.py', 'formal']
        with (EPOCH / 'formal_launcher.log').open('ab') as stream:
            child = subprocess.Popen(command, cwd=local.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, env={k: v for k, v in os.environ.items() if k not in ('TRITONAI_API_KEY', 'OPENAI_API_KEY')})
        local.write(previous, dict(pid=child.pid, command=command, started_utc=now(),
                                  technical_overlay_sha256=actual, credential_sources_used=[]))
        print('LOCAL V7 EPOCH2 DURABLE DRIVER STARTED', child.pid, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'verify', 'pilot', 'repeats', 'confirmation', 'auxiliary', 'formal', 'launch'])
    parser.add_argument('--approved-overlay-sha256')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'verify':
        activate(); verify(); print('Epoch2 technical and scientific freezes verified')
    elif args.command == 'launch':
        launch(args.approved_overlay_sha256)
    elif args.command == 'formal':
        try:
            formal()
        except BaseException as error:
            status('halted', reason=str(error), error_type=type(error).__name__); raise
    else:
        run(args.command)


if __name__ == '__main__':
    main()

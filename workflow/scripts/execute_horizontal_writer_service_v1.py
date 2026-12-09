#!/usr/bin/env python3
"""One-shot Mistral writer service; terminate only the child created here."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import AuditedClient
from run_memory_horizontal_v1 import ROOT, RUN, MISTRAL, read, verify, sha


def main():
    protocol = verify()
    output = RUN / 'alt_writer'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / 'SERVICE_STARTED.json').exists():
            raise RuntimeError('One-shot service already launched; reconciliation is required')
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', 18120)) == 0:
                raise RuntimeError('Port 18120 occupied; existing process is not stopped')
        base.frozen_json(output / 'SERVICE_STARTED.json', {'pid': os.getpid(), 'started_utc': base.now(),
                         'source_sha256': sha(Path(__file__)), 'one_shot': True})
        server = None
        receipt = {'passed': False}
        log = (output / 'server_stdout.log').open('a')
        try:
            server = subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts/serve_horizontal_mistral_writer_v1.py')],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            base.frozen_json(output / 'SERVER_PROCESS.json', {
                'pid': server.pid, 'parent_pid': os.getpid(), 'created_utc': base.now(),
                'ownership': 'Direct subprocess child of this supervisor; only this Popen object can be terminated.'})
            base.MODEL = MISTRAL
            client = base.LocalClient(protocol['mistral_writer']['base_url'], 900)
            deadline = time.monotonic() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError('New writer server exited before readiness')
                try:
                    health, identity = client.health()
                except Exception:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Writer server did not become ready')
                    time.sleep(5)
                    continue
                if identity != protocol['mistral_writer']['expected_server_identity']:
                    raise RuntimeError('Writer identity mismatch')
                break
            payload = {k: v for k, v in protocol['canary'].items() if k != 'acceptance'}
            call_id = base.digest({'kind': 'horizontal-writer-canary', 'payload': payload})
            run_id = 'memory_horizontal_v1/alt_writer/technical_canary'
            base.frozen_json(output / 'CANARY_REQUEST.json', {
                'call_id': call_id, 'run_id': run_id, 'request_payload': payload,
                'excluded_from_recommendation_metrics': True})
            response = AuditedClient(client.base_url, 900).complete_with_id(payload, call_id, run_id)
            errors = base.completion_errors(response)
            passed = not errors and response['raw_output'].strip() == 'OK'
            base.frozen_json(output / 'CANARY_RESULT.json', {
                'passed': passed, 'call_id': call_id, 'run_id': run_id, **response})
            if not passed:
                raise RuntimeError('Frozen technical canary failed; no production calls started')
            physical = []
            import json
            with (ROOT / protocol['mistral_writer']['server_log']).open() as stream:
                for line in stream:
                    entry = json.loads(line)
                    if entry.get('record_type') == 'physical_completion' and entry.get('client_run_id') == run_id:
                        physical.append(entry)
            if len(physical) != 1 or physical[0].get('client_call_id') != call_id:
                raise RuntimeError('Canary physical completion count/identity mismatch')
            if (physical[0]['requested'] != payload or physical[0]['usage'] != response['usage']
                    or physical[0]['request_id'] != response['response_id']):
                raise RuntimeError('Canary physical completion payload/usage mismatch')
            base.frozen_json(output / 'CANARY_RECONCILIATION.json', {
                'passed': True, 'physical_completions': 1, 'call_id': call_id,
                'response_id': response['response_id'], 'excluded_from_recommendation_metrics': True})
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_memory_horizontal_v1.py'),
                            '--experiment', 'alt_writer', '--stage', 'writer'], cwd=ROOT, check=True)
            receipt.update(passed=True, writer_receipt=read(output / 'writer/FINISHED.json'))
        except Exception as exc:
            receipt['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    # This is our direct, verified child only; preserve state
                    # and do not kill an ambiguous process or resident service.
                    receipt['owned_server_still_exiting'] = True
            if server is not None:
                receipt['owned_server_exit_code'] = server.poll()
            log.close()
            receipt['finished_utc'] = base.now()
            base.frozen_json(output / 'SERVICE_FINISHED.json', receipt)


if __name__ == '__main__':
    main()

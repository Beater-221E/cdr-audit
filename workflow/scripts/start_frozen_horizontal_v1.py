#!/usr/bin/env python3
"""One-shot background launch of the already frozen, user-authorized study."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import run_cross_domain_memory_use as base

root = Path(__file__).resolve().parents[1]
run = root / 'runs/memory_horizontal_v1'
with (run / 'launch_gate.lock').open('a') as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any((run / name).exists() for name in ('LAUNCH.json', 'STARTED.json', 'background.log')):
        raise RuntimeError('Refusing duplicate launch')
    freeze = json.loads((run / 'FREEZE.json').read_text())
    script = root / 'scripts/launch_memory_horizontal_v1.py'
    assert hashlib.sha256(script.read_bytes()).hexdigest() == freeze['files'][str(script.relative_to(root))]
    audit = json.loads((run / 'alt_writer/writer/TOKEN_AUDIT.json').read_text())
    assert audit['requests'] == 840 and audit['truncated_tokens'] == 0
    command = [sys.executable, '-u', '-B', str(script)]
    with (run / 'background.log').open('x') as log:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    receipt = {'pid': process.pid, 'started_utc': base.now(), 'command': command,
        'log': str(run / 'background.log'), 'automatic_retries': 0}
    base.frozen_json(run / 'LAUNCH.json', receipt)
    print(json.dumps(receipt), flush=True)

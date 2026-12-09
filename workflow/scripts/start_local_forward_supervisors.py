"""One-time audited replacement of this task's two known tunnel processes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

specifications = [
    ('v7', 'user-1929223', 18080, 1849987, 'supervise_local_forward.py'),
    ('v8', 'user-1928703', 18081, 1818644, 'kubectl'),
]
result = []
for label, pod, port, old_pid, marker in specifications:
    proc = Path('/proc') / str(old_pid) / 'cmdline'
    if proc.exists():
        args = proc.read_bytes().decode().replace('\x00', ' ')
        if args.strip():
            assert marker in args and pod in args and str(port) in args, 'Unexpected PID owner'
            assert os.getpgid(old_pid) == old_pid, 'Expected this task new-session process'
            os.killpg(old_pid, signal.SIGTERM)
    time.sleep(1)
    output = Path('runs/local_qwen25_7b_v1') / ('server_' + label + '_v4') / 'forward_supervisor'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'bounded_launcher.json').exists():
        raise RuntimeError('This replacement was already executed; inspect existing process')
    with (output / 'supervisor.log').open('ab') as log:
        process = subprocess.Popen([sys.executable, '-B', 'scripts/supervise_local_forward.py',
            '--pod', pod, '--port', str(port), '--output', str(output), '--max-starts', '20'],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(pid=process.pid, pod=pod, port=port, previous_pid=old_pid, max_tunnel_starts=20,
                  keepalive_seconds=15, started_unix=time.time())
    (output / 'bounded_launcher.json').write_text(json.dumps(record, indent=2) + '\n')
    (output / 'pid').write_text(str(process.pid) + '\n')
    result.append(record)
print(json.dumps(result, indent=2))

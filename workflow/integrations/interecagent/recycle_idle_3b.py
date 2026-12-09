"""Stop only a verified idle task-owned 3B replica; retain all old artifacts."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--service-dir', required=True)
    parser.add_argument('--pod', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    folder = root / args.service_dir
    launch = json.loads((folder / 'launch.json').read_text())
    pid, gpu, port = launch['pid'], launch['gpu'], launch['port']
    assert launch['model'] == 'Qwen2.5-3B-Instruct' and launch['pod'] == args.pod
    assert int((folder / 'pid').read_text()) == pid
    command = Path('/proc/%d/cmdline' % pid).read_bytes().decode().strip('\0').split('\0')
    assert 'serve' in command and any(x.endswith('/launch_pool.py') for x in command)
    for key, value in [('--model', 'Qwen2.5-3B-Instruct'), ('--gpu', str(gpu)), ('--port', str(port)), ('--output', args.service_dir)]:
        assert command[command.index(key) + 1] == value, (key, command)
    connections = []
    for path in ['/proc/net/tcp', '/proc/net/tcp6']:
        for line in Path(path).read_text().splitlines()[1:]:
            row = line.split()
            if int(row[1].rsplit(':', 1)[1], 16) == port and row[3] not in ('0A', '06'):
                connections.append({'local': row[1], 'state': row[3]})
    assert not connections, 'Replica has active TCP connections'
    ledger = folder / 'requests.jsonl'
    with ledger.open('rb') as stream:
        stream.seek(max(0, ledger.stat().st_size - 1024 * 1024))
        last = json.loads(stream.read().splitlines()[-1])
    last_end = last['started_unix'] + last['elapsed_seconds']
    assert time.time() - last_end > 60, 'Replica used within the last minute'
    gpu_line = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()
    uuid = gpu_line.split(',')[0].strip()
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True).splitlines()
    assert any(row.split(',')[0].strip() == uuid and int(row.split(',')[1]) == pid for row in processes)
    report = {'pod': args.pod, 'gpu': gpu, 'gpu_uuid': uuid, 'pid': pid, 'port': port,
              'verified_command': command, 'active_tcp_connections': connections,
              'last_completed_request_unix': last_end, 'seconds_since_last_request': time.time()-last_end,
              'gpu_before': gpu_line, 'signal': 'SIGTERM', 'reason': 'Reuse this task-owned idle 3B allocation for the authorized homogeneous 7B experiment',
              'old_service_artifacts_retained': str(folder), 'original_launch_command': launch['command'],
              'recovery_note': 'After releasing replacement 7B memory, use launch_pool.py launch with this model/gpu/port and a new output/report path; original output is deliberately never overwritten.'}
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status_path = Path('/proc/%d/status' % pid)
        if not status_path.exists() or '\nState:\tZ' in status_path.read_text():
            break
        time.sleep(.2)
    else:
        raise RuntimeError('SIGTERM did not finish; no SIGKILL attempted')
    report['status'] = 'verified_idle_3b_stopped'
    report['completed_unix'] = time.time()
    report['gpu_after'] = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip()
    dest = root / args.output
    with dest.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({'status': report['status'], 'pod': args.pod, 'pid': pid, 'gpu_after': report['gpu_after'], 'output': str(dest)}))


if __name__ == '__main__':
    main()

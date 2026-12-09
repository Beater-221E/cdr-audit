#!/usr/bin/env python3
"""Three existing 3B replicas, three independent seed blocks; stdlib only."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
POD_ROOT = Path('/home/user/agent4rec')
SCRIPT = Path('integrations/interecagent/launch_fixed_candidate_sweep.py')
POD_PYTHON = POD_ROOT / '.cache/interecagent-python/cpython-3.9.25-linux-x86_64-gnu/bin/python3.9'
REPLICAS = [(0, 'user-1928703', 0, 18091), (1, 'user-1929223', 0, 18091), (2, 'user-1929223', 3, 18092)]

def now():
    return datetime.now(timezone.utc).isoformat()

def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)

def worker(args):
    status_path = args.output_dir / ('seed%d_status.json' % args.seed)
    if status_path.exists():
        raise FileExistsError('Refusing duplicate worker status: ' + str(status_path))
    output = ROOT / 'runs/interecagent_reproduction' / ('fixed_candidate_3b_seed%d' % args.seed)
    if output.exists():
        raise FileExistsError('Refusing to reuse experiment output: ' + str(output))
    state = {'phase': 'waiting_for_replica', 'seed': args.seed, 'gpu': args.gpu, 'port': args.port,
             'pid': os.getpid(), 'started_utc': now(), 'output_dir': str(output)}
    write(status_path, state)
    with (args.output_dir / ('seed%d_gpu.csv' % args.seed)).open('w') as gpu_log:
        collector = subprocess.Popen(['nvidia-smi', '--id=%d' % args.gpu,
            '--query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total',
            '--format=csv,noheader,nounits', '-l', '5'], stdout=gpu_log, stderr=subprocess.STDOUT)
        try:
            url = 'http://127.0.0.1:%d/v1' % args.port
            wait_start = time.monotonic()
            while True:
                try:
                    with urllib.request.urlopen(url + '/models', timeout=3) as response:
                        models = json.load(response)
                    assert any(m.get('id') == 'Qwen2.5-3B-Instruct' for m in models.get('data', []))
                    state['replica_models'] = models
                    break
                except Exception as exc:
                    if time.monotonic() - wait_start > 600:
                        raise TimeoutError('Replica not ready') from exc
                    time.sleep(3)
            command = [sys.executable, str(ROOT / 'integrations/interecagent/run_fixed_candidate_pilot.py'),
                '--engine', 'Qwen2.5-3B-Instruct', '--base-url', url, '--seed', str(args.seed),
                '--limit', '16', '--output-dir', str(output)]
            state.update(phase='running', generation_start_utc=now(),
                         readiness_wait_seconds=time.monotonic()-wait_start, command=command)
            write(status_path, state)
            started = time.monotonic()
            with (args.output_dir / ('seed%d_runner.log' % args.seed)).open('w') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                state['runner_pid'] = process.pid
                write(status_path, state)
                code = process.wait()
            duration = time.monotonic()-started
            state.update(phase='completed' if code == 0 else 'failed', returncode=code,
                         ended_utc=now(), generation_wall_seconds=duration)
            if (output / 'result.json').exists():
                result = json.loads((output / 'result.json').read_text())
                usage = result.get('usage', {}).get('successful_response_usage_sum', {})
                state.update(result_status=result.get('status'), case_count=result.get('case_count'),
                             actual_successful_response_usage=usage,
                             output_tokens_per_wall_second=usage.get('completion_tokens', 0)/duration,
                             cases_per_wall_second=(result.get('case_count') or 0)/duration)
            write(status_path, state)
            return code
        except Exception as exc:
            state.update(phase='failed', ended_utc=now(), error=type(exc).__name__ + ': ' + str(exc))
            write(status_path, state)
            raise
        finally:
            # Stop only this worker's nvidia-smi child; model servers are untouched.
            collector.terminate()
            try:
                collector.wait(timeout=5)
            except subprocess.TimeoutExpired:
                collector.kill()
                collector.wait()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'runs/interecagent_reproduction/fixed_candidate_3b_sweep_v1')
    p.add_argument('--worker', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--gpu', type=int)
    p.add_argument('--port', type=int)
    args = p.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.worker:
        return worker(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state = {'status': 'started', 'started_utc': now(), 'workers': [],
             'scope': 'Same 16 users and two arms, one seed per existing 3B replica; per-worker status files are authoritative.'}
    for seed, pod, gpu, port in REPLICAS:
        command = ['kubectl', 'exec', pod, '--', 'env',
            'PYTHONPATH=' + str(POD_ROOT / '.venvs/interecagent/lib/python3.9/site-packages'),
            'OMP_NUM_THREADS=4', 'OPENBLAS_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
            'PYTHONDONTWRITEBYTECODE=1', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1',
            str(POD_PYTHON), str(POD_ROOT / SCRIPT), '--worker', '--output-dir', str(POD_ROOT / args.output_dir.relative_to(ROOT)),
            '--seed', str(seed), '--gpu', str(gpu), '--port', str(port)]
        with (args.output_dir / ('seed%d_transport.log' % seed)).open('w') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        state['workers'].append({'seed': seed, 'pod': pod, 'gpu': gpu, 'port': port, 'transport_pid': process.pid, 'command': command})
    write(args.output_dir / 'job.json', state)
    print(json.dumps(state))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

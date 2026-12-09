"""Whole-GPU resource samples; no model requests. Stop via output/STOP."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

PODS = ['user-1928703', 'user-1929223']


def sample(pod):
    row = {'pod': pod, 'started_unix': time.time()}
    try:
        text = subprocess.check_output(['kubectl', 'exec', pod, '--', 'nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True, stderr=subprocess.STDOUT, timeout=15)
        row['gpus'] = []
        for line in text.splitlines():
            gpu, uuid, used, free, util = [x.strip() for x in line.split(',')]
            row['gpus'].append({'gpu': int(gpu), 'uuid': uuid, 'memory_used_mib': int(used), 'memory_free_mib': int(free), 'utilization_percent': int(util)})
    except Exception as exc:
        row['error'] = str(exc)
    row['completed_unix'] = time.time()
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'manifest.json').write_text(json.dumps({'started_unix': time.time(), 'requested_interval_seconds': 2, 'pods': PODS, 'measurement': 'Whole-GPU utilization, not per-process utilization', 'new_model_calls': 0}, indent=2))
    with ThreadPoolExecutor(max_workers=2) as pool, (folder/'samples.jsonl').open('x') as stream:
        while not (folder/'STOP').exists():
            tick = time.monotonic()
            for row in pool.map(sample, PODS):
                stream.write(json.dumps(row)+'\n')
            stream.flush()
            time.sleep(max(0, 2-(time.monotonic()-tick)))
    (folder/'completion.json').write_text(json.dumps({'completed_unix': time.time()}))

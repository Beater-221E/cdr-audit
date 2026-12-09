#!/usr/bin/env python3
"""Read-only progress monitor; no credentials, API calls, or quality metrics."""
import argparse
import json
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run', default='runs/memory_boundary_v6/llm')
p.add_argument('--interval', type=float, default=45.)
p.add_argument('--once', action='store_true')
a = p.parse_args()
root = Path(a.run)
while True:
    entries = []
    for name in ('writer', 'glm53', 'glm53flash'):
        folder = root / name / 'shard_0'
        done, progress = folder / 'DONE.json', folder / 'progress.json'
        if done.exists():
            entries.append(name + ': completed')
        elif progress.exists():
            value = json.loads(progress.read_text())
            age = max(0, time.time() - value['updated_unix'])
            entries.append(f"{name}: {value['complete']}/{value['phase_tasks']} (updated {age:.0f}s ago)")
    print(time.strftime('%H:%M:%S UTC', time.gmtime()) + ' | ' + '; '.join(entries), flush=True)
    status = root / 'pipeline_exit_status'
    if status.exists():
        print('Pipeline exit status: ' + status.read_text().strip(), flush=True)
        break
    if a.once:
        break
    time.sleep(max(1., a.interval))

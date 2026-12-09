#!/usr/bin/env python3
"""Keep a localhost-only kubectl tunnel available; never retries model requests."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


parser = argparse.ArgumentParser()
parser.add_argument('--pod', choices=['user-1929223', 'user-1928703'], required=True)
parser.add_argument('--port', type=int, choices=[18080, 18081], required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--max-starts', type=int, default=20)
args = parser.parse_args()
root = Path(args.output)
root.mkdir(parents=True, exist_ok=True)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
process, restarts = None, 0
with (root / 'tunnel.log').open('a', buffering=1) as log:
    while True:
        if process is None or process.poll() is not None:
            if process is not None:
                log.write(json.dumps({'event':'tunnel_exit','pid':process.pid,'returncode':process.returncode,
                                      'time_unix':time.time()}) + '\n')
                time.sleep(2)
            if restarts >= args.max_starts:
                (root / 'status.json').write_text(json.dumps(dict(supervisor_pid=os.getpid(),
                    status='halted_max_tunnel_starts', tunnel_starts=restarts,
                    updated_unix=time.time()), indent=2) + '\n')
                raise SystemExit('Maximum tunnel starts reached; inspect connection logs')
            process = subprocess.Popen(['kubectl','port-forward','--address','127.0.0.1',
                'pod/' + args.pod, str(args.port) + ':' + str(args.port)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            restarts += 1
            log.write(json.dumps({'event':'tunnel_start','pid':process.pid,'time_unix':time.time()}) + '\n')
            time.sleep(2)
        try:
            with opener.open('http://127.0.0.1:' + str(args.port) + '/v1/health', timeout=5) as response:
                health = json.loads(response.read())
                status = health['status']
        except Exception as error:
            status = type(error).__name__ + ': ' + str(error)
        state = dict(supervisor_pid=os.getpid(), tunnel_pid=process.pid, pod=args.pod,
                     port=args.port, tunnel_starts=restarts, status=status, updated_unix=time.time())
        temporary = root / 'status.json.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(root / 'status.json')
        time.sleep(15)

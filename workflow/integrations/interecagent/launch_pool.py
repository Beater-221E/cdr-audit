#!/usr/bin/env python3
"""Launch audited local-model replicas on existing pods; never stop old services.

No dependency installation, pod creation, or model inference requests. A fresh
reference hashes shared model files once on the head. Each replica reuses the
unchanged service module with an explicit model identity in its own process.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def relative_path(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise argparse.ArgumentTypeError('Use a workspace-relative path without ..')
    return path


def parse_replica(value):
    try:
        pod, gpu, port, output = value.split(':', 3)
        gpu, port = int(gpu), int(port)
        if not pod or gpu < 0 or not 1024 <= port <= 65535:
            raise ValueError()
        return {'pod': pod, 'gpu': gpu, 'port': port,
                'output': str(relative_path(output))}
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected pod:gpu:port:relative_output') from exc


def model_files(model_path):
    model_path = Path(model_path)
    required = ['config.json', 'tokenizer_config.json', 'tokenizer.json']
    for name in required:
        if not (model_path / name).is_file():
            raise ValueError('Missing model asset: ' + name)
    weights = sorted(model_path.glob('*.safetensors'))
    if not weights:
        raise ValueError('No safetensors model weights found')
    paths = weights + list(model_path.glob('*.json')) + list(model_path.glob('*.txt'))
    # Project download provenance is not a model/tokenizer asset. Excluding it
    # keeps the frozen model reference stable when a download receipt is added.
    return sorted(set(p for p in paths if p.is_file() and p.name != 'personal_rec_download.json'), key=lambda p: p.name)


def reference_for(args):
    model_path = ROOT / args.model_path
    reference = ROOT / args.reference_manifest
    files = model_files(model_path)
    if reference.exists():
        data = json.loads(reference.read_text())
        if data.get('model') != args.model:
            raise ValueError('Reference model identity differs')
        if set(data['files']) != {p.name for p in files}:
            raise ValueError('Reference file set differs')
        for path in files:
            meta = data['files'][path.name]
            if path.stat().st_size != meta['bytes'] or len(meta.get('sha256', '')) != 64:
                raise ValueError('Reference size/hash metadata invalid: ' + path.name)
        return {'reference_policy': 'existing_hashed_reference_sizes_rechecked',
                'sha256': sha256(reference)}
    if not args.create_reference:
        raise ValueError('Reference missing; pass --create-reference for one fresh hash pass')
    reference.parent.mkdir(parents=True, exist_ok=True)
    data = {'schema': 'interecagent-model-reference-v1', 'model': args.model,
            'model_path': str(args.model_path), 'created_unix': time.time(),
            'verification': 'Fresh SHA256 over every selected local weight/tokenizer/config file',
            'files': {}}
    for path in files:
        data['files'][path.name] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
        print(json.dumps({'event': 'hashed', 'file': path.name}), flush=True)
    with reference.open('x') as stream:
        stream.write(json.dumps(data, indent=2) + '\n')
    return {'reference_policy': 'fresh_hash_once_shared_by_all_replicas',
            'sha256': sha256(reference)}


def serve(args):
    """Change process-local identity only; original service file stays untouched."""
    module_path = ROOT / 'integrations/interecagent/serve_local.py'
    spec = importlib.util.spec_from_file_location('interecagent_pool_base', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MODEL = args.model
    out = ROOT / args.output
    write_json(out / 'adapter_manifest.json', {
        'model': args.model, 'wrapper_sha256': sha256(__file__),
        'base_service_sha256': sha256(module_path),
        'change': 'Explicit process-local MODEL identity; generation, locking, stop and accounting use unchanged base implementation',
        'reference_manifest_sha256': sha256(ROOT / args.reference_manifest),
    })
    sys.argv = [str(module_path), '--model-path', str(ROOT / args.model_path),
                '--reference-manifest', str(ROOT / args.reference_manifest),
                '--output', str(out), '--gpu', str(args.gpu),
                '--host', '0.0.0.0', '--port', str(args.port)]
    module.main()


def inside(args):
    os.chdir(ROOT)
    out = ROOT / args.output
    if out.exists():
        raise ValueError('Refusing existing output directory: ' + str(out))
    with socket.socket() as sock:
        sock.bind(('0.0.0.0', args.port))
    free = int(subprocess.check_output([
        'nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.free',
        '--format=csv,noheader,nounits'], text=True).strip())
    if free < args.min_free_mib:
        raise ValueError('Insufficient free GPU memory: ' + str(free))
    ref = json.loads((ROOT / args.reference_manifest).read_text())
    if ref.get('model') != args.model:
        raise ValueError('Reference model identity differs')
    for name, meta in ref['files'].items():
        if (ROOT / args.model_path / name).stat().st_size != meta['bytes']:
            raise ValueError('Model size differs: ' + name)
    out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), 'serve',
               '--model', args.model, '--model-path', str(args.model_path),
               '--reference-manifest', str(args.reference_manifest),
               '--output', str(args.output), '--gpu', str(args.gpu), '--port', str(args.port)]
    with (out / 'server.log').open('x') as log:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (out / 'pid').write_text(str(proc.pid) + '\n')
    status = {'status': 'launched_waiting_ready', 'pid': proc.pid,
              'pod': args.pod, 'gpu': args.gpu, 'port': args.port,
              'model': args.model, 'gpu_free_mib_before_launch': free,
              'command': command, 'created_unix': time.time(),
              'pod_local_base_url': 'http://127.0.0.1:%d/v1' % args.port}
    write_json(out / 'launch.json', status)
    deadline = time.monotonic() + args.wait_seconds
    last_error = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            status.update(status='process_exited_before_ready', exit_code=proc.returncode)
            break
        try:
            with urlopen('http://127.0.0.1:%d/health' % args.port, timeout=3) as response:
                health = json.load(response)
            if health.get('status') != 'ready' or health.get('model') != args.model:
                raise ValueError('Unexpected health identity')
            if health['manifest'].get('reference_manifest_sha256') != sha256(ROOT / args.reference_manifest):
                raise ValueError('Health reference fingerprint differs')
            status.update(status='ready', health=health, ready_unix=time.time())
            break
        except Exception as exc:
            last_error = str(exc)
            time.sleep(2)
    else:
        status.update(status='readiness_timeout_process_retained', last_error=last_error)
    write_json(out / 'launch.json', status)
    print(json.dumps(status), flush=True)
    return 0 if status['status'] == 'ready' else 1


def launch(args):
    replicas = args.replica
    if len({(x['pod'], x['port']) for x in replicas}) != len(replicas):
        raise ValueError('Duplicate pod/port')
    if len({x['output'] for x in replicas}) != len(replicas):
        raise ValueError('Duplicate output directory')
    reference = reference_for(args)
    def one(replica):
        command = ['kubectl', 'exec', replica['pod'], '--', args.python, '-B', '-u',
                   args.pod_root + '/integrations/interecagent/launch_pool.py', 'inside',
                   '--pod', replica['pod'], '--model', args.model,
                   '--model-path', str(args.model_path), '--reference-manifest', str(args.reference_manifest),
                   '--output', replica['output'], '--gpu', str(replica['gpu']),
                   '--port', str(replica['port']), '--min-free-mib', str(args.min_free_mib),
                   '--wait-seconds', str(args.wait_seconds)]
        result = subprocess.run(command, text=True, capture_output=True)
        row = {**replica, 'returncode': result.returncode, 'stdout': result.stdout,
               'stderr': result.stderr, 'command': command}
        print(json.dumps({'event': 'replica_finished', **row}), flush=True)
        return row
    with ThreadPoolExecutor(max_workers=len(replicas)) as pool:
        rows = [f.result() for f in as_completed([pool.submit(one, r) for r in replicas])]
    report = {'model': args.model, 'reference': reference,
              'replicas': sorted(rows, key=lambda x: (x['pod'], x['gpu'])),
              'all_ready': all(x['returncode'] == 0 for x in rows)}
    report_path = ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    return 0 if report['all_ready'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ['launch', 'inside', 'serve']:
        p = sub.add_parser(action)
        p.add_argument('--model', required=True)
        p.add_argument('--model-path', required=True, type=relative_path)
        p.add_argument('--reference-manifest', required=True, type=relative_path)
        if action == 'launch':
            p.add_argument('--replica', action='append', type=parse_replica, required=True)
            p.add_argument('--pod-root', default='/home/user/agent4rec')
            p.add_argument('--python', default='/home/user/.conda/envs/bias/bin/python')
            p.add_argument('--create-reference', action='store_true')
            p.add_argument('--report', required=True, type=relative_path)
        else:
            p.add_argument('--output', required=True, type=relative_path)
            p.add_argument('--gpu', required=True, type=int)
            p.add_argument('--port', required=True, type=int)
        if action != 'serve':
            p.add_argument('--min-free-mib', type=int, default=10000)
            p.add_argument('--wait-seconds', type=int, default=240)
        if action == 'inside':
            p.add_argument('--pod', required=True)
    args = parser.parse_args()
    return {'launch': launch, 'inside': inside, 'serve': serve}[args.action](args)


if __name__ == '__main__':
    sys.exit(main())

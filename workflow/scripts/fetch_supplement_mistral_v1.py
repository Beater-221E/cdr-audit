#!/usr/bin/env python3
"""Download the prospectively chosen public snapshot; no inference."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_boundary_supplement_v1'
DEST = ROOT / 'data/models/Mistral-7B-Instruct-v0.3-pinned'


def main():
    from huggingface_hub import hf_hub_download
    source = json.loads((RUN / 'MODEL_SOURCE.json').read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    files = [f for f in source['siblings'] if f['rfilename'].endswith('.json') or f['rfilename'] in ('README.md', 'tokenizer.model') or f['rfilename'].startswith('model-')]
    files.sort(key=lambda f: f['size'])
    manifest = {'model_id': 'mistralai/Mistral-7B-Instruct-v0.3', 'revision': source['sha'], 'files': {}}
    for f in files:
        name = f['rfilename']
        print(json.dumps({'event': 'download', 'file': name, 'bytes': f['size']}), flush=True)
        path = Path(hf_hub_download(repo_id=manifest['model_id'], revision=source['sha'], filename=name, local_dir=DEST, token=False))
        h = hashlib.sha256()
        git = hashlib.sha1(('blob ' + str(f['size']) + '\0').encode())
        with path.open('rb') as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                h.update(chunk)
                git.update(chunk)
        if path.stat().st_size != f['size']:
            raise ValueError('Downloaded size differs: ' + name)
        if 'lfs' in f:
            if h.hexdigest() != f['lfs']['sha256']:
                raise ValueError('Downloaded LFS SHA256 differs: ' + name)
        elif git.hexdigest() != f['blobId']:
            raise ValueError('Downloaded Git blob hash differs: ' + name)
        manifest['files'][name] = {'bytes': f['size'], 'sha256': h.hexdigest()}
    with (RUN / 'MODEL_DOWNLOAD.json').open('x') as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps({'event': 'download_complete', 'files': len(files)}), flush=True)


if __name__ == '__main__':
    main()

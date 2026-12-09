#!/usr/bin/env python3
"""No-model correctness checks for original and CPU-mediated CUDA transfers."""
import json
from pathlib import Path
import time
import torch
from cuda_host_bridge_v1 import install

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2'


def check(mode):
    records = []
    for dtype in (torch.bfloat16, torch.float32, torch.int64):
        for n in (4096, 524288, 16777216):
            reference = (torch.arange(n, dtype=torch.int64) % 127).to(dtype)
            for src, dst in ((1, 2), (2, 1)):
                a = reference.to(torch.device('cuda', src))
                if not torch.equal(a.cpu(), reference):
                    raise RuntimeError('CPU-to-device reference transfer failed')
                start = time.monotonic()
                b = a.to(torch.device('cuda', dst))
                torch.cuda.synchronize(dst)
                got = b.cpu()
                mismatch = int(torch.count_nonzero(got != reference))
                records.append({'mode': mode, 'dtype': str(dtype), 'elements': n,
                                'src': src, 'dst': dst, 'mismatches': mismatch,
                                'seconds': time.monotonic() - start})
                del a, b, got
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'COPY_VALIDATION.json'
    if path.exists():
        raise RuntimeError('Copy validation already exists; inspect rather than overwrite')
    direct = check('direct')
    bridge = install(torch)
    mediated = check('host_bridge')
    # Exercise common overloads used by dispatch/generation, plus a no-op.
    x = torch.arange(1024, dtype=torch.int64).to('cuda:1')
    prototype = torch.empty((), dtype=torch.int64, device='cuda:2')
    variants = [x.to(device='cuda:2', non_blocking=True), x.to(prototype),
                x.to(2), x.to('cuda:2', dtype=torch.float32), x.to(dtype=torch.float32), x.to(x)]
    overloads_pass = all(torch.equal(v.cpu().to(torch.int64), x.cpu()) for v in variants)
    result = {'no_model_inference': True, 'torch': torch.__version__,
              'direct': direct, 'host_bridge': mediated, 'overloads_passed': overloads_pass,
              'bridge_counts': dict(bridge['counts']),
              'passed': overloads_pass and all(r['mismatches'] == 0 for r in mediated)}
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    if not result['passed']:
        raise SystemExit('Host bridge validation failed; do not start a model')


if __name__ == '__main__':
    main()

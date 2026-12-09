#!/usr/bin/env python3
"""Final transport-only validation: signed data, strides, overloads, and bits."""
import hashlib
import json
from pathlib import Path
import torch
from cuda_host_bridge_v1 import install

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/EXTENDED_COPY_VALIDATION.json'


def same_bits(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and
            torch.equal(a.cpu().contiguous().view(torch.uint8), b.cpu().contiguous().view(torch.uint8)))


def main():
    if OUTPUT.exists():
        raise RuntimeError('Final validation already exists; do not overwrite')
    bridge = install(torch)
    generator = torch.Generator().manual_seed(73917)
    checks = []
    for dtype in (torch.bfloat16, torch.float32):
        for side in (64, 512, 4096):
            ref = torch.randn((side, side), generator=generator).to(dtype)
            ref[0, 0] = -0.0
            for src, dst in ((1, 2), (2, 1)):
                for transposed in (False, True):
                    x = ref.to(torch.device('cuda', src))
                    if transposed:
                        x = x.T
                    expected = ref.T if transposed else ref
                    y = x.to(device=torch.device('cuda', dst), non_blocking=True, copy=True)
                    checks.append({'dtype': str(dtype), 'shape': list(x.shape), 'src': src, 'dst': dst,
                                   'transposed': transposed, 'bits_equal': same_bits(y, expected)})
                    del x, y
    x = torch.randn((31, 37), generator=generator).to('cuda:1')
    torch.cuda.set_device(2)
    prototype = torch.empty((), dtype=torch.bfloat16, device='cuda:2')
    variants = {
        'positional_device_dtype': (x.to('cuda:2', torch.bfloat16), x.cpu().to(torch.bfloat16)),
        'other_tensor_dtype': (x.to(prototype), x.cpu().to(torch.bfloat16)),
        'keyword_device_dtype': (x.to(device='cuda:2', dtype=torch.bfloat16), x.cpu().to(torch.bfloat16)),
        'integer_device': (x.to(2), x.cpu()),
        'implicit_current_cuda': (x.to('cuda'), x.cpu()),
        'cuda_method': (x.cuda(2, non_blocking=True), x.cpu()),
        'cuda_method_implicit': (x.cuda(), x.cpu()),
        'same_device': (x.to('cuda:1'), x.cpu()),
        'dtype_only': (x.to(torch.bfloat16), x.cpu().to(torch.bfloat16)),
        'cpu_to_cuda': (x.cpu().to('cuda:2'), x.cpu()),
        'cuda_to_cpu': (x.to('cpu'), x.cpu()),
    }
    overloads = {k: same_bits(a, b) for k, (a, b) in variants.items()}
    guard_passed = False
    try:
        torch.empty_like(x, device='cuda:2').copy_(x)
    except RuntimeError as exc:
        guard_passed = 'Unvalidated cross-CUDA copy_' in str(exc)
    result = {'no_model_inference': True, 'torch': torch.__version__,
              'bridge_sha256': hashlib.sha256((ROOT / 'scripts/cuda_host_bridge_v1.py').read_bytes()).hexdigest(),
              'checks': checks, 'overloads': overloads, 'copy_guard_passed': guard_passed,
              'counts': dict(bridge['counts']),
              'passed': all(v['bits_equal'] for v in checks) and all(overloads.values()) and guard_passed}
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    if not result['passed']:
        raise SystemExit('Transport validation failed')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Freeze a local-only v8 overlay; produce a pending root execution gate."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_evidence_complement_local as local
base, ROOT, LOCAL_ROOT = local.base, local.ROOT, local.LOCAL_ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['overlay', 'gate'])
    p.add_argument('--endpoint', default='http://127.0.0.1:18081/v1')
    p.add_argument('--model-manifest', required=True)
    p.add_argument('--provider-reference', required=True)
    p.add_argument('--backend-code', action='append', default=[])
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--server-ready', default=str(ROOT / 'runs/local_qwen25_7b_v1/server_v8/ready.json'))
    args = p.parse_args()
    output = LOCAL_ROOT
    output.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.model_manifest).resolve()
    identity = base.read(args.provider_reference)
    if identity.get('model') != local.LOCAL_MODEL or not identity.get('system_fingerprint'):
        raise ValueError('Verified local provider identity required')
    local.verify_backend(base.read(manifest), identity, base.read(args.server_ready), base.sha(manifest))
    overlay_path, identity_path = output / 'inference_overlay.json', output / 'provider_identity.json'
    if args.command == 'overlay':
        if not args.backend_code:
            raise ValueError('Final local backend source hashes required')
        parent = ROOT / 'configs/evidence_complement_v8_inference_v1.json'
        overlay = copy.deepcopy(base.read(parent))
        overlay.update(version='evidence-complement-v8-local-qwen-1', status='prospective local restart',
            model=local.LOCAL_MODEL, endpoint=local.local_endpoint(args.endpoint),
            hosted_parent_overlay_sha256=base.sha(parent))
        overlay['selector_budget']['fairness'] = ('Same 192-token memory cap using the exact local Qwen tokenizer; '
            'whole prompt and output lengths differ. Report exact chat-template input and generated tokens.')
        overlay['execution'].update(timeout_seconds=args.timeout, concurrency=6, requests_per_minute=90,
            separate_api_batches_from_v7=False, transport='Private local HTTP only; own allocated GPU pod; fixed local-only bearer')
        overlay['local_alias_normalization'] = dict(policy='Strict JSON list of 10 strings; replace C1..C9 only when not allowed and its C01..C09 spelling is allowed; preserve order; require 10 distinct allowed IDs after correction; no other repair.', timing='Technical correction approved after two development preflight responses omitted zero padding; no quality effects inspected.', diagnostics=['raw_response','raw_strict_valid','alias_normalized','canonical_valid'], prior_generated_calls='Reuse every retained physical response; no resampling or semantic retry.')
        overlay['scope'] += (' Local Qwen2.5-7B-Instruct replication restarts every writer/reader. '
            'No pooling with GLM outputs; local GPU compute is reported separately from token counts.')
        codes = {str(Path(path).resolve().relative_to(ROOT)):base.sha(path) for path in args.backend_code}
        overlay['local_backend'] = dict(model_manifest_sha256=base.sha(manifest),
            model_manifest=str(manifest), provider_identity=identity, backend_code_sha256=codes,
            server_ready=str(Path(args.server_ready).resolve()),
            output_namespace=str(LOCAL_ROOT), hosted_cache_import=False,
            independent_v7_run='Separate idle pod permits concurrent execution; v7 quality results are not a v8 gate.',
            token_budget_unit='Frozen Qwen2.5-7B-Instruct tokens; exact only for rendered memory segment')
        base.freeze(identity_path, identity)
        base.freeze(overlay_path, overlay)
        print('LOCAL_OVERLAY_FROZEN', str(overlay_path), base.sha(overlay_path), flush=True)
        return
    api = output / 'api'
    config = base.read(api / 'config.json')
    for phase, expected in [('development',96),('confirmation',563)]:
        dry = base.read(api / phase / 'dry_run_all.json')
        if dry.get('users') != expected or dry.get('new_api_calls') != 0:
            raise ValueError('Both full local dry runs must pass')
    paths = [overlay_path, identity_path, manifest, output / 'tests.json',
        ROOT / 'configs/evidence_complement_v8_protocol.json',
        ROOT / 'scripts/run_evidence_complement_formal.py']
    paths += [ROOT / relative for relative in config['code_sha256']]
    paths += [ROOT / relative for relative in config['reference_tokenizer_sha256']]
    prepared = ROOT / 'runs/evidence_complement_v8/prepared'
    assets = ROOT / 'runs/evidence_complement_v8/baseline_assets_v2'
    paths += [prepared / name for name in ('manifest.json','DONE.json','development.json','confirmation_reserve.json','protocol_snapshot.json','score_calibration.json')]
    paths += [assets / name for name in ('manifest.json','DONE.json','development.json','confirmation_reserve.json')]
    tests = base.read(output / 'tests.json')
    if tests.get('status') != 'passed':
        raise ValueError('Local regression tests must pass before root review')
    expected = {str(path):base.sha(path) for path in paths}
    gate = dict(approved=False, backend='local_qwen25_7b', overlay=str(overlay_path),
        prepared=str(prepared), provider_reference=str(identity_path), model_manifest=str(manifest),
        development_assets=str(assets / 'development.json'), reserve_assets=str(assets / 'confirmation_reserve.json'),
        expected_sha256=expected, planned_physical_call_upper_bound=8512,
        api_config_sha256=base.digest(config), approval_scope='Local preflight then full development; variance-only freeze precedes reserve; no hosted calls or cache imports')
    base.freeze(output / 'execution_gate_pending.json', gate)
    print('LOCAL_GATE_PENDING', len(expected), 'bound files; no inference', flush=True)


if __name__ == '__main__':
    main()

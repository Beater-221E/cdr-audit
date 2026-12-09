#!/usr/bin/env python3
"""V8 local restart: fresh cache and no hosted credentials."""
from __future__ import annotations
import argparse
import fcntl
import ipaddress
from pathlib import Path
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_evidence_complement_api as base
import local_alias_normalization as alias_normalization
alias_normalization.install(base.v7.shared)
from evidence_coverage_recovery_runtime import RecoveryClient
LOCAL_ROOT = ROOT / 'runs/evidence_complement_v8/local_qwen7b_v1'
LOCAL_MODEL = 'Qwen2.5-7B-Instruct'
LOCAL_SECRET = 'local-qwen-no-external-credential'


def local_endpoint(url):
    parsed = urlsplit(url)
    try:
        address = ipaddress.ip_address(parsed.hostname or '')
    except ValueError as error:
        raise ValueError('Local inference needs a literal private IP') from error
    if (parsed.scheme != 'http' or not (address.is_private or address.is_loopback)
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path.rstrip('/') != '/v1' or parsed.port is None):
        raise ValueError('Local endpoint must be private HTTP IP:port/v1')
    return url.rstrip('/')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(request.full_url, code, 'Local inference redirects are forbidden', headers, fp)


def configure_local_transport():
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()))


def verify_backend(manifest, identity, ready, manifest_sha):
    wanted = {key: manifest[key] for key in ('model', 'system_fingerprint')}
    if identity != wanted or ready.get('provider_identity') != wanted:
        raise ValueError('Local manifest/provider/server identity mismatch')
    if any(ready.get(key) != value for key, value in wanted.items()):
        raise ValueError('Server top-level identity mismatch')
    if ready.get('model_manifest_sha256') != manifest_sha:
        raise ValueError('Server loaded a different model manifest')
    if ready.get('source_sha256') != manifest['server_source_sha256']:
        raise ValueError('Server source differs from model fingerprint')


def config(args):
    args.base_url = local_endpoint(args.base_url)
    if args.model != LOCAL_MODEL:
        raise ValueError('Local Qwen2.5-7B-Instruct is frozen')
    overlay, identity = base.read(args.overlay), base.read(args.provider_reference)
    if identity.get('model') != LOCAL_MODEL or not identity.get('system_fingerprint'):
        raise ValueError('Local model identity is missing or incorrect')
    manifest = Path(args.model_manifest)
    if base.sha(manifest) != overlay['local_backend']['model_manifest_sha256']:
        raise ValueError('Local model manifest changed')
    if identity != overlay['local_backend']['provider_identity']:
        raise ValueError('Local provider identity changed')
    verify_backend(base.read(manifest), identity, base.read(overlay['local_backend']['server_ready']), base.sha(manifest))
    ctx = base.config(args)
    for name in ('run_evidence_complement_local.py', 'run_evidence_complement_local_formal.py',
                 'report_evidence_complement_local.py', 'prepare_evidence_complement_local.py',
                 'run_evidence_complement_formal.py', 'local_alias_normalization.py',
                 'import_evidence_complement_local_calls.py'):
        path = ROOT / 'scripts' / name
        ctx['code_sha256'][str(path.relative_to(ROOT))] = base.sha(path)
    for relative, expected in overlay['local_backend']['backend_code_sha256'].items():
        if base.sha(ROOT / relative) != expected:
            raise ValueError('Reviewed backend code changed')
        ctx['code_sha256'][relative] = expected
    ctx.update(schema='evidence-complement-v8-local-qwen-1',
        model_manifest_sha256=base.sha(manifest), model_manifest=base.read(manifest),
        concurrency=args.concurrency, requests_per_minute=args.requests_per_minute,
        timeout=args.timeout, http_retries=args.http_retries,
        credential_source='local-only fixed token; no hosted credentials',
        cache_policy='fresh local namespace; no GLM reader or writer import',
        token_accounting='exact Qwen chat-template inputs and nonpadding outputs; EOS counted',
        budget_scope='192 exact Qwen tokens per competitive memory, not equal whole-prompt tokens')
    return ctx


_original_prediction = base.prediction


def prediction(material, call, ctx, phase, writer=None):
    row = _original_prediction(material, call, ctx, phase, writer)
    row.update(alias_normalization.diagnostics(call['text'], list(material['alias_to_item'])))
    return row


base.prediction = prediction


def verify_gate(args):
    if not args.gate:
        raise ValueError('Root-reviewed local execution gate required')
    gate = base.read(args.gate)
    if gate.get('approved') is not True or gate.get('backend') != 'local_qwen25_7b':
        raise ValueError('Local restart not approved')
    if Path(gate['overlay']).resolve() != Path(args.overlay).resolve():
        raise ValueError('Gate references another overlay')
    for path, expected in gate['expected_sha256'].items():
        if base.sha(path) != expected:
            raise ValueError('Reviewed local input/code changed: ' + path)


read = base.read
write = base.write
digest = base.digest
sha = base.sha
verify_frozen = base.verify_frozen
load_assets = base.load_assets
make_case = base.make_case
methods_for = base.methods_for
freeze = base.freeze
v7 = base.v7
execute = base.execute

def run(args):
    from evidence_coverage_recovery_runtime import RecoveryClient, configure_ca
    prepared, output = Path(args.prepared), Path(args.output)
    if LOCAL_ROOT.resolve() not in output.resolve().parents:
        raise ValueError('Local output must remain in new local namespace')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'HALTED.json').exists():
        raise ValueError('Existing circuit-breaker halt; inspect before any recovery')
    verify_frozen(prepared)
    cases = read(prepared/('development.json' if args.phase == 'development' else 'confirmation_reserve.json'))
    if len({case['user_id'] for case in cases}) != len(cases):
        raise ValueError('One request per native user required')
    requires_confirmation_freeze=args.phase=='confirmation' and args.command!='dry-run'
    if requires_confirmation_freeze:
        if not args.confirmation_freeze:
            raise ValueError('Development variance/precision and reserve freeze required')
        frozen = read(args.confirmation_freeze)
        if frozen['request_ids'] != [case['request_id'] for case in cases]:
            raise ValueError('Reserve population differs from pre-outcome freeze')
        if frozen['overlay_sha256'] != sha(args.overlay):
            raise ValueError('Inference overlay changed after power freeze')
    assets, assets_hash = load_assets(args.assets, cases)
    if args.suite != 'core' and not assets:
        raise ValueError('Competitive/natural suite requires frozen matched-field baseline assets')
    ctx = config(args)
    if requires_confirmation_freeze and frozen['api_config_sha256'] != digest(ctx):
        raise ValueError('Code/config changed after development and reserve freeze')
    if requires_confirmation_freeze and args.assets and frozen['baseline_done_sha256'] != sha(Path(args.assets).parent/'DONE.json'):
        raise ValueError('Baseline preparation changed after development and reserve freeze')
    freeze(output/'config.json', ctx)
    pdir = output/args.phase
    pdir.mkdir(parents=True, exist_ok=True)
    freeze(pdir/f'inputs_{args.suite}.json', dict(prepared_sha256=sha(prepared/('development.json' if args.phase == 'development' else 'confirmation_reserve.json')),
        assets_sha256=assets_hash, config_sha256=digest(ctx), cases=len(cases)))
    if args.command == 'preflight':
        if args.phase != 'development':
            raise ValueError('Preflight must use development users')
        ordered = sorted((case for case in cases if case['natural_oov_eligible']), key=lambda case: digest(['v8-preflight', case['user_id']]))
        first = ordered[0]
        second = next(case for case in ordered if case['domain'] != first['domain'])
        cases = [first, second]
    specs = [(case, method) for case in cases for method in methods_for(case, args.suite)]
    if not specs:
        raise ValueError('No scheduled conditions')
    freeze(pdir/f'{args.command}_{args.suite}_schedule.json', [dict(request_id=case['request_id'], method=method) for case, method in specs])
    if args.command == 'dry-run':
        for case, method in specs:
            if method != 'TA_coverage_summary':
                make_case(case, assets, method)
        write(pdir/f'dry_run_{args.suite}.json', dict(users=len(cases), reader_conditions=len(specs),
            summary_writers=sum(method=='TA_coverage_summary' for case, method in specs), new_api_calls=0))
        print('DRY RUN', len(cases), 'users', len(specs), 'reader conditions; no API calls', flush=True)
        return
    if args.command != 'preflight':
        markers = [output/f'PREFLIGHT_{args.suite}.json', output/'PREFLIGHT_all.json']
        if not any(path.exists() and read(path).get('ready') and read(path).get('config_sha256') == digest(ctx) for path in markers):
            raise ValueError('Matching successful technical preflight required')
    configure_ca()
    freeze(output/'provider_identity.json',ctx['provider_identity'])
    verify_gate(args)
    configure_local_transport()
    client = RecoveryClient(args, output, LOCAL_SECRET)
    try:
        execute(args, client, ctx, cases, assets, specs, pdir)
    finally:
        v7.export_physical(output)


def load_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['dry-run', 'preflight', 'run'])
    p.add_argument('--phase', choices=['development', 'confirmation'], default='development')
    p.add_argument('--suite', choices=['core', 'competitive', 'natural', 'all'], default='all')
    p.add_argument('--prepared', default=str(ROOT / 'runs/evidence_complement_v8/prepared'))
    p.add_argument('--output', default=str(LOCAL_ROOT / 'api'))
    p.add_argument('--overlay', default=str(LOCAL_ROOT / 'inference_overlay.json'))
    p.add_argument('--assets', required=True)
    p.add_argument('--confirmation-freeze')
    p.add_argument('--tokenizer', default=str(ROOT / 'data/models/Qwen2.5-7B-Instruct'))
    p.add_argument('--provider-reference', default=str(LOCAL_ROOT / 'provider_identity.json'))
    p.add_argument('--model-manifest', default=str(ROOT / 'runs/local_qwen25_7b_v1/model_manifest_v3.json'))
    p.add_argument('--gate')
    args = p.parse_args(argv)
    overlay = base.read(args.overlay)
    args.model, args.base_url = overlay['model'], overlay['endpoint']
    execution = overlay['execution']
    args.timeout, args.concurrency = execution['timeout_seconds'], execution['concurrency']
    args.requests_per_minute, args.http_retries = execution['requests_per_minute'], execution['http_retries']
    args.retry_transport_failures = True
    if args.concurrency != 6:
        raise ValueError('Reused bounded executor requires frozen concurrency 6')
    return args


def main():
    args = load_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()

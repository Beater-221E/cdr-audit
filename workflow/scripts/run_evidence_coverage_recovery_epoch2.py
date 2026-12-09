#!/usr/bin/env python3
"""Audited continuation of v7; preserve failed terminals and all physical costs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import run_evidence_coverage_recovery as previous

ROOT,BASE=previous.ROOT,previous.BASE
SOURCE=BASE/'recovery_v1'
RECOVERY=BASE/'recovery_v2'
OUTPUT=RECOVERY/'api'

def configure_namespace():
    previous.RECOVERY=RECOVERY
    previous.OUTPUT=OUTPUT

def physical_union(original,first,second,original_imports,second_imports):
    first_new=[r for r in first if r['call_id'] not in original_imports]
    second_new=[r for r in second if (r['call_id'],r['attempt']) not in second_imports]
    groups=[('api_v3',original),('recovery_v1/api',first_new),('recovery_v2/api',second_new)]
    union=[dict(r,physical_run_namespace=n) for n,rows in groups for r in rows]
    keys=[(r['physical_run_namespace'],r['call_id'],r['attempt']) for r in union]
    if len(keys)!=len(set(keys)):raise RuntimeError('Duplicate physical attempt origin')
    return groups,union

def terminal_is_final(terminal,attempts):
    if terminal is None:return False
    if terminal.get('status')=='api_error' and attempts and attempts[-1]['status']=='retryable_error' and len(attempts)<4:
        raise RuntimeError('Finalized invalid terminal must not gain extra retries')
    return True

def prepare():
    if (RECOVERY/'recovery_overlay.json').exists():
        configure_namespace();previous.verify();print('Verified epoch2 freeze');return
    previous.verify()
    state=previous.read(SOURCE/'execution_status.json')
    if state['status']!='halted' or state.get('child_pid') is not None:raise RuntimeError('Predecessor must be stopped')
    halt=previous.read(SOURCE/'api/HALTED.json')
    if halt.get('reason')!='rolling20_valid_response_rate_below_95_percent':raise RuntimeError('Unexpected halt')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    previous.v7.freeze(OUTPUT/'provider_identity.json',previous.read(SOURCE/'api/provider_identity.json'))
    protected=previous.read(SOURCE/'recovery_overlay.json')['protected_source_sha256'].copy()
    for name in ['recovery_overlay.json','ROOT_APPROVED.json','api/HALTED.json','api/health.json','api/calls.jsonl',
        'api/call_results.jsonl','api/provider_identity.json','execution_status.json']:
        path=SOURCE/name;protected[str(path.relative_to(ROOT))]=previous.sha(path)
    original_ids={r['call_id'] for r in previous.read(SOURCE/'imported_writer_provenance.json')}
    copied=[];origins=[];counts={};nonterminal=0
    for folder in sorted((SOURCE/'api/call_cache').iterdir()):
        if not folder.is_dir():continue
        request=previous.read(folder/'request.json')
        if request['identity']['phase']!='confirmation':continue
        expected_id=previous.v7.digest([previous.v7.shared.SCHEMA,request['endpoint'],request['identity'],request['request']])
        if folder.name!=expected_id or request['request_sha256']!=previous.v7.digest(request['request']):raise RuntimeError('Inherited request mismatch')
        terminal=previous.read(folder/'call.json') if (folder/'call.json').exists() else None
        attempts=[previous.read(p) for p in sorted(folder.glob('attempt_*.json'))]
        if terminal_is_final(terminal,attempts):
            if terminal['identity']!=request['identity'] or terminal['request_sha256']!=request['request_sha256']:raise RuntimeError('Inherited terminal mismatch')
            counts[terminal['status']]=counts.get(terminal['status'],0)+1
        else:nonterminal+=1
        destination=OUTPUT/'call_cache'/folder.name
        if not destination.exists():shutil.copytree(folder,destination)
        hashes={}
        for path in sorted(folder.iterdir()):
            if not path.is_file():continue
            if path.name.endswith('.tmp'):raise RuntimeError('Unresolved partial write')
            expected=previous.sha(path)
            if previous.sha(destination/path.name)!=expected:raise RuntimeError('Inherited copy mismatch')
            hashes[path.name]=expected
            if path.name.startswith('attempt_') and path.suffix=='.json':
                a=previous.read(path);origins.append(dict(call_id=folder.name,attempt=a['attempt'],file_sha256=expected,
                    origin_run_namespace='api_v3' if folder.name in original_ids else 'recovery_v1/api'))
        copied.append(dict(call_id=folder.name,stage=request['identity']['stage'],terminal_status=terminal['status'] if terminal else None,
            file_sha256=hashes,source_run='recovery_v1/api',source_call_origin='api_v3' if folder.name in original_ids else 'recovery_v1/api'))
    failures=[r for r in copied if r['terminal_status']=='api_error']
    if len(failures)!=2:raise RuntimeError('Expected two audited HTTP422 failures')
    for r in failures:
        call=previous.read(SOURCE/'api/call_cache'/r['call_id']/'call.json')
        if call.get('http_status')!=422 or call['attempts']!=1:raise RuntimeError('Unreviewed failure')
    previous.v7.freeze(RECOVERY/'cache_import_manifest.json',copied)
    previous.v7.freeze(RECOVERY/'imported_attempt_origins.json',origins)
    previous.v7.freeze(RECOVERY/'imported_writer_provenance.json',previous.read(SOURCE/'imported_writer_provenance.json'))
    code=previous.read(SOURCE/'recovery_overlay.json')['recovery_code_sha256'].copy()
    for path in [Path(__file__),ROOT/'scripts/run_evidence_coverage_recovery_formal_epoch2.py',ROOT/'scripts/test_evidence_coverage_recovery_epoch2.py']:
        code[str(path.relative_to(ROOT))]=previous.sha(path)
    meta=dict(schema='v7-technical-recovery-epoch2',created_utc=datetime.now(timezone.utc).isoformat(),
        predecessor=str(SOURCE.relative_to(ROOT)),predecessor_halt_preserved=True,protected_source_sha256=protected,
        recovery_code_sha256=code,scientific_protocol_unchanged=True,selected_users=2000,unchanged_health_thresholds=True,
        original_nonretryable_and_parse_failures_preserved=True,semantic_retries=False,inherited_cache_folders=len(copied),
        inherited_terminal_statuses=counts,inherited_nonterminal_cache_folders=nonterminal,inherited_attempts=len(origins),
        old_health_transport_label_correction='Two api_error calls were HTTP422, not TLS or connection failures.',
        fresh_development_probe=dict(reader_calls=8,writer_calls=1,imports_no_development_cache=True),
        frozen_provider=previous.read(OUTPUT/'provider_identity.json'),trusted_ca=previous.configure_ca(),
        fixed_confirmation_sha256=previous.sha(BASE/'prepared/confirmation_v3/requests.json'),
        import_manifest_sha256=previous.sha(RECOVERY/'cache_import_manifest.json'),attempt_origin_manifest_sha256=previous.sha(RECOVERY/'imported_attempt_origins.json'))
    previous.v7.freeze(RECOVERY/'recovery_overlay.json',meta)
    configure_namespace();previous.verify()
    print(json.dumps({k:meta[k] for k in ['schema','inherited_cache_folders','inherited_terminal_statuses','inherited_nonterminal_cache_folders','inherited_attempts']}))

def verify_imported_files():
    for entry in previous.read(RECOVERY/'cache_import_manifest.json'):
        for name,expected in entry['file_sha256'].items():
            if previous.sha(SOURCE/'api/call_cache'/entry['call_id']/name)!=expected:raise RuntimeError('Predecessor cache mutated')
            if previous.sha(OUTPUT/'call_cache'/entry['call_id']/name)!=expected:raise RuntimeError('Inherited artifact changed')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','verify','preflight','confirmation','auxiliary'])
    args=parser.parse_args()
    if args.command=='prepare':prepare();return
    configure_namespace();previous.verify()
    if args.command=='verify':verify_imported_files();print('Epoch2 protected hashes verified')
    else:previous.stage(args.command)

if __name__=='__main__':main()

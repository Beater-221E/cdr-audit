#!/usr/bin/env python3
"""Offline-ready continuation after budget replenishment; no failed-call reruns."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import json
import shutil
import run_evidence_coverage_recovery as previous
import run_evidence_coverage_recovery_epoch2 as lineage

ROOT,BASE=previous.ROOT,previous.BASE
SOURCE=BASE/'recovery_v2'
RECOVERY=BASE/'recovery_v3'
OUTPUT=RECOVERY/'api'

def configure_namespace():
    previous.RECOVERY=RECOVERY;previous.OUTPUT=OUTPUT
    lineage.SOURCE=SOURCE;lineage.RECOVERY=RECOVERY;lineage.OUTPUT=OUTPUT

def prepare():
    if (RECOVERY/'recovery_overlay.json').exists():
        configure_namespace();previous.verify();print('Verified epoch3 freeze');return
    previous.RECOVERY=SOURCE;previous.OUTPUT=SOURCE/'api';previous.verify()
    if previous.read(SOURCE/'api/HALTED.json').get('reason')!='three_consecutive_transport_failures':raise RuntimeError('Unexpected source halt')
    diagnostic=previous.read(SOURCE/'independent_hello_diagnostic.json')
    if diagnostic.get('http_code')!=422 or 'budget_exceeded' not in str(diagnostic.get('error')):raise RuntimeError('Expected audited budget rejection')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    previous.v7.freeze(OUTPUT/'provider_identity.json',previous.read(SOURCE/'api/provider_identity.json'))
    source_meta=previous.read(SOURCE/'recovery_overlay.json')
    protected=source_meta['protected_source_sha256'].copy()
    for name in ['recovery_overlay.json','api/HALTED.json','api/health.json','api/calls.jsonl','api/call_results.jsonl',
        'api/provider_identity.json','independent_hello_diagnostic.json','cache_import_manifest.json','imported_attempt_origins.json']:
        path=SOURCE/name;protected[str(path.relative_to(ROOT))]=previous.sha(path)
    inherited={(r['call_id'],r['attempt']):r for r in previous.read(SOURCE/'imported_attempt_origins.json')}
    source_files={r['call_id']:r['file_sha256'] for r in previous.read(SOURCE/'cache_import_manifest.json')}
    copied=[];origins=[];counts={};empty=0
    for folder in sorted((SOURCE/'api/call_cache').iterdir()):
        if not folder.is_dir():continue
        request=previous.read(folder/'request.json')
        if request['identity']['phase']!='confirmation':continue
        cid=previous.v7.digest([previous.v7.shared.SCHEMA,request['endpoint'],request['identity'],request['request']])
        if cid!=folder.name or request['request_sha256']!=previous.v7.digest(request['request']):raise RuntimeError('Inherited request drift')
        if cid not in source_files:raise RuntimeError('Confirmation cache absent from frozen source manifest')
        if {p.name for p in folder.iterdir() if p.is_file()}!=set(source_files[cid]):raise RuntimeError('Source cache file inventory changed')
        for name,expected in source_files[cid].items():
            if previous.sha(folder/name)!=expected:raise RuntimeError('Source cache differs from frozen predecessor manifest')
        terminal=previous.read(folder/'call.json') if (folder/'call.json').exists() else None
        if terminal is not None and (terminal['identity']!=request['identity'] or terminal['request_sha256']!=request['request_sha256']):
            raise RuntimeError('Inherited terminal identity/payload mismatch')
        attempts=[previous.read(p) for p in sorted(folder.glob('attempt_*.json'))]
        if lineage.terminal_is_final(terminal,attempts):counts[terminal['status']]=counts.get(terminal['status'],0)+1
        else:empty+=1
        destination=OUTPUT/'call_cache'/cid
        if not destination.exists():shutil.copytree(folder,destination)
        hashes={}
        for path in sorted(folder.iterdir()):
            if not path.is_file():continue
            if path.name.endswith('.tmp'):raise RuntimeError('Unresolved partial cache file')
            expected=previous.sha(path)
            if previous.sha(destination/path.name)!=expected:raise RuntimeError('Copied physical cache mismatch')
            hashes[path.name]=expected
            if path.name.startswith('attempt_') and path.suffix=='.json':
                attempt=previous.read(path);origin=inherited.get((cid,attempt['attempt']))
                if origin is None or origin['file_sha256']!=expected:raise RuntimeError('Missing inherited physical origin')
                origins.append(origin)
        copied.append(dict(call_id=cid,file_sha256=hashes,terminal_status=terminal['status'] if terminal else None,source_run='recovery_v2/api'))
    if counts!={'ok':3395,'api_error':2} or empty!=5 or len(origins)!=3397:raise RuntimeError('Frozen completion inventory changed')
    previous.v7.freeze(RECOVERY/'cache_import_manifest.json',copied)
    previous.v7.freeze(RECOVERY/'imported_attempt_origins.json',origins)
    code=source_meta['recovery_code_sha256'].copy()
    for path in [Path(__file__),ROOT/'scripts/run_evidence_coverage_recovery_formal_epoch3.py',ROOT/'scripts/audit_v7_recovery_costs.py']:
        code[str(path.relative_to(ROOT))]=previous.sha(path)
    metadata=dict(schema='v7-budget-continuation-epoch3',created_utc=datetime.now(timezone.utc).isoformat(),
        protected_source_sha256=protected,recovery_code_sha256=code,scientific_protocol_unchanged=True,
        selected_users=2000,source_halts_preserved=True,confirmed_blocker='provider_key_budget_exceeded',
        source_account_current_cost=25.00353665999994,source_account_max_budget=25.0,
        inherited_cache_folders=len(copied),inherited_terminal_statuses=counts,inherited_nonterminal_cache_folders=empty,
        inherited_attempts=len(origins),completed_invalid_calls_not_retried=True,health_thresholds_unchanged=True,
        fresh_probe_requires_explicit_resume_command=True,fresh_probe_writer_calls=1,fresh_probe_reader_calls=8,
        budget_restoration_flag_is_external_condition_not_new_user_permission=True,
        frozen_provider=previous.read(OUTPUT/'provider_identity.json'),trusted_ca=previous.configure_ca(),
        fixed_confirmation_sha256=previous.sha(BASE/'prepared/confirmation_v3/requests.json'),
        import_manifest_sha256=previous.sha(RECOVERY/'cache_import_manifest.json'),origin_manifest_sha256=previous.sha(RECOVERY/'imported_attempt_origins.json'))
    previous.v7.freeze(RECOVERY/'recovery_overlay.json',metadata)
    configure_namespace();previous.verify()
    print(json.dumps(dict(status='offline_ready_waiting_for_budget_restoration',new_api_calls=0,inherited_attempts=len(origins))))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','verify','preflight','confirmation','auxiliary'])
    parser.add_argument('--confirm-budget-restored',action='store_true');args=parser.parse_args()
    if args.command=='prepare':prepare();return
    configure_namespace();previous.verify()
    if args.command=='verify':lineage.verify_imported_files();print('Epoch3 frozen lineage verified; no API calls');return
    if args.command=='preflight' and not args.confirm_budget_restored:parser.error('Explicit --confirm-budget-restored acknowledges the external budget condition; no request sent')
    previous.stage(args.command)

if __name__=='__main__':main()

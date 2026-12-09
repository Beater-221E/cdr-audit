#!/usr/bin/env python3
"""Adopt identical preflight payload responses after lexical parser correction.

Client-side context identity changes; model requests/responses and physical
attempt timestamps/usages remain byte-identical. No network requests allowed.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_evidence_complement_local as local
b=local.base


def adopt(source, target, expected_calls=23):
    source,target=Path(source),Path(target)
    old,new=b.read(source/'config.json'),b.read(target/'config.json')
    for key in ('model','base_url','temperature','reader_cap','writer_cap','checkpoint_sha256',
                'prepared_manifest_sha256','prepared_done_sha256','reference_tokenizer_sha256',
                'provider_identity','model_manifest_sha256'):
        if old[key]!=new[key]:raise ValueError('Not an identical-generation parser-only correction: '+key)
    for relative,expected in old['code_sha256'].items():
        if b.sha(source.parent/'source_snapshot'/relative)!=expected:
            raise ValueError('Archived original code differs from its frozen source hash')
    endpoint=local.local_endpoint(new['base_url'])+'/chat/completions'
    folders=sorted((source/'call_cache').iterdir())
    if len(folders)!=expected_calls:raise ValueError('Unexpected source physical call count')
    plans=[]
    for folder in folders:
        record=b.read(folder/'request.json');call=b.read(folder/'call.json')
        identity=copy.deepcopy(record['identity']);payload=record['request']
        if identity.get('phase')!='development' or identity['config_sha256']!=b.digest(old):
            raise ValueError('Only original frozen development calls may be adopted')
        if call['status']!='ok' or not call['usage_complete'] or call['reasoning_tokens']!=0:
            raise ValueError('This import requires every original returned response and complete usage')
        if record['endpoint']!=endpoint or payload!=call['request'] or record['call_id']!=folder.name or call['call_id']!=folder.name:
            raise ValueError('Original physical request linkage mismatch')
        if call['identity']!=identity or identity['messages_sha256']!=b.digest(payload['messages']):
            raise ValueError('Original message or client identity mismatch')
        expected=dict(model=new['model'],messages=payload['messages'],temperature=0.,stream=False,
            max_tokens=128 if identity['stage']=='writer' else 256,chat_template_kwargs={'enable_thinking':False})
        if payload!=expected or call['request_sha256']!=b.v7.shared.digest(payload):
            raise ValueError('Original model generation payload differs')
        if dict(model=call['api_model_returned'],system_fingerprint=call['system_fingerprint'])!=new['provider_identity']:
            raise ValueError('Original provider identity differs')
        response=b.read(folder/'response.json')
        if dict(model=response.get('model'),system_fingerprint=response.get('system_fingerprint'))!=new['provider_identity'] or response['choices'][0].get('finish_reason')!=call['finish_reason']:
            raise ValueError('Saved native response identity or finish reason differs')
        if response['choices'][0]['message']['content']!=call['text']:
            raise ValueError('Original raw response changed')
        usage=b.v7.shared.usage_fields(response)
        if any(call[key]!=usage[key] for key in ('input_tokens','output_tokens','reasoning_tokens','usage_complete')):
            raise ValueError('Original usage differs from saved native response')
        identity['config_sha256']=b.digest(new)
        new_id=b.v7.shared.digest([b.v7.shared.SCHEMA,endpoint,identity,payload])
        dest=target/'call_cache'/new_id
        origin=dict(source_api=str(source.resolve()),source_call_id=folder.name,
            source_config_sha256=b.digest(old),source_files_sha256={p.name:b.sha(p) for p in folder.iterdir() if p.is_file()},
            target_call_id=new_id,request_payload_sha256=b.v7.shared.digest(payload),
            response_sha256=b.sha(folder/'response.json'),actual_new_generation=False)
        plans.append((folder,dest,record,call,identity,origin))
    lineage=[]
    for folder,dest,record,call,identity,origin in plans:
        if dest.exists():
            if b.read(dest/'call.json').get('physical_origin')!=origin:
                raise ValueError('Existing imported cache differs')
        else:
            shutil.copytree(folder,dest)
            record.update(call_id=dest.name,identity=identity)
            call.update(call_id=dest.name,identity=identity,physical_origin=origin)
            if call.get('response_path'):
                call['response_path']=str(dest/Path(call['response_path']).name)
            b.write(dest/'request.json',record);b.write(dest/'call.json',call)
        for name,expected_sha in origin['source_files_sha256'].items():
            if name=='response.json' or name.startswith(('response_','attempt_')):
                if b.sha(dest/name)!=expected_sha:
                    raise ValueError('Adopted response/attempt bytes differ from physical origin')
        lineage.append(origin)
    args=SimpleNamespace(model=new['model'],base_url=new['base_url'],timeout=new['timeout'],
        requests_per_minute=new['requests_per_minute'],http_retries=new['http_retries'],retry_transport_failures=True)
    client=b.v7.shared.APIClient(args,target,local.LOCAL_SECRET)
    with patch('urllib.request.urlopen',side_effect=AssertionError('Import must never generate a response')):
        for folder,dest,record,call,identity,origin in plans:
            reused=client.cached_call(identity,record['request']['messages'],record['request']['max_tokens'])
            if any(reused.get(key)!=call.get(key) for key in ('text','request','request_sha256','input_tokens','output_tokens','reasoning_tokens','usage_complete','finish_reason','status','identity')) or reused['physical_origin']!=origin:
                raise ValueError('Imported response was not reused exactly')
    proof=dict(status='verified',source_api=str(source.resolve()),source_config_sha256=b.digest(old),
        target_config_sha256=b.digest(new),physical_calls=len(lineage),new_model_calls=0,
        canonicalized_reader_calls=sum(local.alias_normalization.diagnostics(call['text'],[f'C{i:02d}' for i in range(1,51)])['alias_normalized'] for folder,dest,record,call,identity,origin in plans if identity['stage']=='reader'),
        cost_rule='Each imported attempt is the original physical attempt, not additional generation; use source_api/source_call_id/attempt to deduplicate across archived and active namespaces.',calls=lineage)
    b.freeze(target.parent/'imported_call_provenance.json',proof)
    print(json.dumps({key:value for key,value in proof.items() if key!='calls'}),flush=True)
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default=str(local.LOCAL_ROOT/'format_preflight_raw_v4/api'))
    p.add_argument('--target',default=str(local.LOCAL_ROOT/'api'))
    p.add_argument('--expected-calls',type=int,default=23)
    args=p.parse_args();adopt(args.source,args.target,args.expected_calls)


if __name__=='__main__':main()

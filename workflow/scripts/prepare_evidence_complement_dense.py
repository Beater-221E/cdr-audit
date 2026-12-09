#!/usr/bin/env python3
"""Prepare exact visible-text keys and encode with a pinned public Qwen model.

No labels are opened, no API is called. Only title/category metadata is embedded;
every historical event gets its actual 96-reference-token rendered metadata key.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
from datetime import datetime, timezone
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from prepare_evidence_coverage_text import render_facts, count_tokens

MODEL_ID='Qwen/Qwen3-Embedding-4B'
REVISION='5cf2132abc99cad020ac570b19d031efec650f2b'
FILES=['config.json','tokenizer.json','tokenizer_config.json','merges.txt','vocab.json',
       'model.safetensors.index.json','model-00001-of-00002.safetensors','model-00002-of-00002.safetensors']

def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');os.replace(tmp,p)

def prepare(args):
    from transformers import AutoTokenizer
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    inputs=[ROOT/'runs/evidence_complement_v8/prepared'/f for f in ('development.json','confirmation_reserve.json')]
    items_path=ROOT/'runs/evidence_coverage_v7/prepared/items.json'
    tok=AutoTokenizer.from_pretrained(ROOT/'data/models/Qwen2.5-7B-Instruct',local_files_only=True)
    items=read(items_path);texts={};rows=[];clipped=0
    def key(text):
        k=digest(text)
        if k in texts and texts[k]!=text: raise AssertionError('Hash collision')
        texts[k]=text;return k
    for inp in inputs:
        for case in read(inp):
            history=case['history']
            ids=list(dict.fromkeys(e['item_id'] for e in history))
            text,provenance=render_facts({'history':history,'target_timestamp':case['query_timestamp'],'b_item_ids':ids},items,tok,96)
            lines=text.split('\n')
            if len(lines)!=len(history): raise AssertionError('History lines lost')
            events=[]
            for i,(e,line,p) in enumerate(zip(history,lines,provenance)):
                prefix=line.split(' | ',3)
                if len(prefix)!=4: raise AssertionError('Missing event prefix')
                metadata=prefix[3]
                events.append({'history_event_index':i,'item_id':e['item_id'],'text_key':key(metadata),
                    'visible_metadata':metadata,'line':line,'provenance':p})
                clipped+=bool(p['metadata_clipped'])
            # Verify exact byte compatibility with already-frozen crossover memories.
            for mem in case['memories'].values():
                selected='\n'.join(lines[i] for i in mem['history_event_indices'])
                if selected!=mem['text']: raise AssertionError('Frozen event text changed')
            rows.append({'request_id':case['request_id'],'phase':case['phase'],
                'candidate_ids':case['candidate_ids'],
                'candidate_text_keys':{i:key(case['candidate_text'][i]) for i in case['candidate_ids']},
                'events':events})
    ordered=[{'key':k,'text':texts[k]} for k in sorted(texts)]
    manifest={'schema':'v8-visible-metadata-inputs-1','created_utc':datetime.now(timezone.utc).isoformat(),
        'encoder_id':MODEL_ID,'encoder_revision':REVISION,'fields':['title','categories'],
        'renderer':'v7 actual visible title90/category50; exact event metadata after event96 clipping',
        'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs+[items_path]},
        'code_sha256':sha(__file__),'users':len(rows),'unique_texts':len(ordered),
        'historical_events':sum(len(r['events']) for r in rows),'metadata_clipped_events':clipped,
        'labels_read':False,'synthetic_data':False,'reference_tokenizer':'local Qwen2.5-7B-Instruct'}
    for name,obj in [('texts.json',ordered),('occurrences.json',rows)]:
        if (out/name).exists() and read(out/name)!=obj: raise ValueError('Existing frozen inputs differ')
        if not (out/name).exists():write(out/name,obj)
    manifest['rendered_visible_texts_sha256']=sha(out/'texts.json')
    manifest['occurrences_sha256']=sha(out/'occurrences.json')
    if (out/'input_manifest.json').exists():
        previous=read(out/'input_manifest.json')
        for name in manifest:
            if name not in ('created_utc','code_sha256') and previous.get(name)!=manifest[name]:
                raise ValueError('Frozen visible-text manifest differs: '+name)
        print(json.dumps({'status':'verified_existing_visible_inputs','users':len(rows),'unique_texts':len(ordered)}),flush=True)
        return
    write(out/'input_manifest.json',manifest)
    print(json.dumps(manifest),flush=True)

def download(args):
    out=Path(args.model_path);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    complete=out/'DOWNLOAD_DONE.json'
    if complete.exists():
        m=read(complete)
        if m['revision']!=REVISION or any(sha(out/f)!=h for f,h in m['files'].items()):raise ValueError('Model changed')
        print('verified_existing_model',flush=True);return
    for name in FILES:
        dest=out/name
        if dest.exists(): continue
        tmp=out/(name+'.download')
        url=f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}'
        subprocess.run(['curl','--fail','--location','--retry','4','--retry-delay','3','--continue-at','-',
                        '--output',str(tmp),url],check=True)
        os.replace(tmp,dest)
    write(complete,{'model_id':MODEL_ID,'revision':REVISION,'files':{f:sha(out/f) for f in FILES},
        'download_wall_seconds':time.monotonic()-start,'created_utc':datetime.now(timezone.utc).isoformat(),
        'source':f'https://huggingface.co/{MODEL_ID}/tree/{REVISION}'})
    print('download_complete',flush=True)

def encode(args):
    import numpy as np,torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoTokenizer,AutoModel
    out=Path(args.output);model_path=Path(args.model_path)
    modelmeta=read(model_path/'DOWNLOAD_DONE.json')
    if modelmeta['revision']!=REVISION:raise ValueError('Unexpected model revision')
    data=read(out/'texts.json'); n=len(data);part=out/f'embeddings_part{args.shard}_of{args.shards}.npy'
    status=out/f'encode_part{args.shard}_of{args.shards}.json'
    indices=list(range(args.shard,n,args.shards));signature={'texts_sha256':sha(out/'texts.json'),'revision':REVISION,
        'shard':args.shard,'shards':args.shards,'indices':indices,'batch_size':args.batch_size,'dtype':'bfloat16','pooling':'last_token_l2',
        'max_length':256,'instructions':None,'model_manifest_sha256':sha(model_path/'DOWNLOAD_DONE.json')}
    if status.exists() and read(status).get('status')=='complete':
        old=read(status)
        if old['signature']!=signature or old['array_sha256']!=sha(part):raise ValueError('Frozen encoding mismatch')
        print('verified_existing_shard',flush=True);return
    torch.manual_seed(0);torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True,padding_side='left')
    model=AutoModel.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    lengths=[len(tok.encode(data[i]['text'])) for i in indices]
    if max(lengths)>256:raise ValueError('Encoding would truncate visible metadata')
    arr=np.zeros((len(indices),2560),dtype=np.float32);start=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(indices),args.batch_size):
            chunk=indices[offset:offset+args.batch_size]
            batch=tok([data[i]['text'] for i in chunk],padding=True,truncation=False,return_tensors='pt').to('cuda')
            output=model(**batch,use_cache=False).last_hidden_state[:,-1,:].float()
            vec=F.normalize(output,p=2,dim=1).cpu().numpy()
            if not np.isfinite(vec).all():raise ValueError('Nonfinite embedding')
            arr[offset:offset+len(chunk)]=vec
            write(status,{'status':'running','signature':signature,'completed':offset+len(chunk),'total':len(indices),
                'elapsed_seconds':time.monotonic()-start,'heartbeat_utc':datetime.now(timezone.utc).isoformat()})
    np.save(part,arr)
    write(status,{'status':'complete','signature':signature,'completed':len(indices),'total':len(indices),
        'elapsed_seconds':time.monotonic()-start,'array_sha256':sha(part),'gpu':torch.cuda.get_device_name(),
        'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),'torch':torch.__version__,'transformers':transformers.__version__,
        'max_input_tokens':max(lengths),'output_shape':list(arr.shape),'completed_utc':datetime.now(timezone.utc).isoformat()})
    print(f'shard {args.shard} complete {len(indices)}',flush=True)

def merge(args):
    import numpy as np
    out=Path(args.output);data=read(out/'texts.json');arr=np.zeros((len(data),2560),dtype=np.float32);shards=[]
    for i in range(args.shards):
        s=read(out/f'encode_part{i}_of{args.shards}.json');p=out/f'embeddings_part{i}_of{args.shards}.npy'
        if s['status']!='complete' or s['array_sha256']!=sha(p):raise ValueError('Invalid/incomplete shard')
        if s['signature']['texts_sha256']!=sha(out/'texts.json'):raise ValueError('Text mismatch')
        arr[s['signature']['indices']]=np.load(p);shards.append(s)
    if not np.isfinite(arr).all() or not np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-5):raise ValueError('Invalid complete embeddings')
    np.save(out/'embeddings.npy',arr)
    write(out/'DONE.json',{'schema':'v8-matched-dense-1','input_manifest_sha256':sha(out/'input_manifest.json'),
        'texts_sha256':sha(out/'texts.json'),'occurrences_sha256':sha(out/'occurrences.json'),
        'array_sha256':sha(out/'embeddings.npy'),'shape':list(arr.shape),'encoder_id':MODEL_ID,'encoder_revision':REVISION,
        'shard_compute_seconds_sum':sum(s['elapsed_seconds'] for s in shards),'shards':shards,
        'api_calls':0,'labels_read':False,'completed_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'status':'complete','shape':list(arr.shape)}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','download','encode','merge'])
    p.add_argument('--output',default=str(ROOT/'runs/evidence_complement_v8/matched_dense'))
    p.add_argument('--model-path',default=str(ROOT/'data/models/Qwen3-Embedding-4B-pinned'))
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args();globals()[a.stage](a)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Batched real local summary construction and chronological update, with ledger."""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.vendor'))
from personal_rec.llm import LocalLLM
from personal_rec.run import digest
from scripts.prepare_memory_boundary_text import read, write

def generate(llm, jobs, cap, batch_key):
    torch = llm.torch
    records = []
    for j in jobs:
        prompt = llm._render(j['messages'])
        ids = llm.tokenizer.encode(prompt, add_special_tokens=False)
        assert len(ids) + cap <= llm.context_limit
        records.append((j, prompt, ids))
    pad = llm.tokenizer.pad_token_id
    if pad is None:
        pad = llm.tokenizer.eos_token_id
    eos = llm.model.generation_config.eos_token_id
    eos_set = set(eos if isinstance(eos, list) else [eos or llm.tokenizer.eos_token_id])
    longest = max(len(ids) for _, _, ids in records)
    input_ids = torch.tensor([[pad] * (longest - len(ids)) + ids for _, _, ids in records], device=llm.device)
    masks = torch.tensor([[0] * (longest - len(ids)) + [1] * len(ids) for _, _, ids in records], device=llm.device)
    if llm.device.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = llm.model.generate(input_ids=input_ids, attention_mask=masks,
            max_new_tokens=cap, do_sample=False, num_beams=1, pad_token_id=pad,
            use_cache=True, repetition_penalty=1., temperature=1., top_p=1., top_k=0)
    if llm.device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = []
    for index, (j, prompt, ids) in enumerate(records):
        generated = outputs[index, longest:].detach().cpu().tolist()
        stops = [k for k, token in enumerate(generated) if token in eos_set]
        terminated = bool(stops)
        if stops:
            generated = generated[:stops[0] + 1]
        text = llm.tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not text:
            raise ValueError(('Empty memory output', j['request_id'], j['name']))
        # A text decode/re-encode can differ at boundaries; enforce payload cap
        # explicitly and record any clipping rather than undercounting generation.
        encoded_text = llm.tokenizer.encode(text, add_special_tokens=False)
        clipped = len(encoded_text) > cap
        if clipped:
            text = llm.tokenizer.decode(encoded_text[:cap], skip_special_tokens=True)
        assert len(llm.tokenizer.encode(text, add_special_tokens=False)) <= cap
        result.append(dict(request_id=j['request_id'], request_index=j['request_index'], name=j['name'],
            call_id=digest([batch_key, index]), batch_id=batch_key, stage=j['stage'], text=text,
            prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            input_tokens=len(ids), output_tokens=len(generated), output_token_ids=generated,
            memory_tokens=len(llm.tokenizer.encode(text, add_special_tokens=False)),
            max_new_tokens=cap, hit_output_cap=not terminated, payload_clipped=clipped,
            evidence_sha256=j['evidence_sha256'], previous_call_id=j.get('previous_call_id'),
            token_source='tokenizer_actual', elapsed_seconds=elapsed / len(jobs),
            batch_elapsed_seconds=elapsed, batch_size=len(jobs), padded_input_tokens=longest,
            model_identity={k: v for k, v in llm.identity.items() if k != 'device'}))
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', default='runs/memory_boundary_v6/llm/prepared')
    p.add_argument('--output', required=True)
    p.add_argument('--model-path', default='data/models/Qwen2.5-7B-Instruct')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'worker.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = read(Path(a.prepared) / 'writer_jobs.json')
    selected = [j for j in jobs if j['request_index'] % a.shards == a.shard]
    llm = LocalLLM(a.model_path, a.device, seed=2026, dtype_name='bfloat16')
    config = dict(selected_jobs_sha256=digest(selected), shards=a.shards, shard=a.shard,
                  batch_size=a.batch_size, model={k: v for k, v in llm.identity.items() if k != 'device'},
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out / 'config.json').exists():
        assert read(out / 'config.json') == config, 'Cannot resume changed writer configuration'
    else:
        write(out / 'config.json', config)
    cache = out / 'batch_cache'
    cache.mkdir(exist_ok=True)
    complete = {}
    for phase in ('build', 'update'):
        phase_jobs = [copy.deepcopy(j) for j in selected if j['stage'] == phase]
        if phase == 'update':
            for j in phase_jobs:
                if j['previous']:
                    prior = complete[j['request_id'], j['previous']]
                    text = prior['text']
                    j['previous_call_id'] = prior['call_id']
                else:
                    text = 'No earlier recorded interactions.'
                    j['previous_call_id'] = None
                j['messages'][1]['content'] = j['messages'][1]['content'].replace('{previous_summary}', text)
        for cap in sorted({j['cap'] for j in phase_jobs}):
            group = [j for j in phase_jobs if j['cap'] == cap]
            for start in range(0, len(group), a.batch_size):
                batch = group[start:start + a.batch_size]
                key = digest([config, phase, cap, batch])
                path = cache / f'{key}.json'
                if path.exists():
                    records = read(path)
                else:
                    records = generate(llm, batch, cap, key)
                    write(path, records)
                for record, j in zip(records, batch):
                    assert (record['request_id'], record['name']) == (j['request_id'], j['name'])
                    complete[record['request_id'], record['name']] = record
                write(out / 'progress.json', dict(complete=len(complete), expected=len(selected),
                       phase=phase, cap=cap, updated_unix=time.time()))
                if (start // a.batch_size) % 10 == 0:
                    print('WRITER', a.shard, phase, cap, len(complete), '/', len(selected), flush=True)
    assert set(complete) == {(j['request_id'], j['name']) for j in selected}
    records = [complete[j['request_id'], j['name']] for j in selected]
    # Batch caches are the durable physical ledger; exported ledger is rebuilt
    # deterministically on resume, so a completed batch is never billed twice.
    tmp = out / 'calls.jsonl.tmp'
    with tmp.open('w') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(out / 'calls.jsonl')
    write(out / 'memories.json', [{k: v for k, v in r.items() if k not in ('prompt', 'output_token_ids')} for r in records])
    write(out / 'DONE.json', dict(jobs=len(records), input_tokens=sum(r['input_tokens'] for r in records),
        output_tokens=sum(r['output_tokens'] for r in records), records_sha256=digest(records),
        hit_caps=sum(r['hit_output_cap'] for r in records), config_sha256=digest(config)))
    print('WRITER DONE', a.shard, len(records), flush=True)

if __name__ == '__main__':
    main()

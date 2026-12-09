#!/usr/bin/env python3
"""Strict-prefix adapter for the existing sibling SASRec; no old weights/splits.

Model selection uses ONLY an internal partition of frozen pre-cutoff training
users. The already inspected recommendation requests are evaluated after the
selected epoch count and refitted checkpoint have been frozen.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strict_windows(events, max_len=50):
    """No within-timestamp event is ever labeled as another's successor."""
    by_user = defaultdict(list)
    for e in events:
        by_user[e['user_id']].append(e)
    windows = []
    ties = 0
    for user, es in sorted(by_user.items()):
        past = []
        for timestamp, group in itertools.groupby(sorted(es, key=lambda e: (e['timestamp'], e['item_id'])),
                                                   key=lambda e: e['timestamp']):
            current = list(group)
            if len(current) == 1 and past:
                target = current[0]
                history = past[-max_len:]
                assert all(e['timestamp'] < timestamp for e in history)
                windows.append(dict(user_id=user, history=[e['item_id'] for e in history],
                    history_timestamps=[e['timestamp'] for e in history],
                    history_ratings=[e['rating'] for e in history],
                    target_item=target['item_id'], target_timestamp=timestamp,
                    target_rating=target['rating'], target_domain=target['domain'],
                    seen_items=sorted({e['item_id'] for e in past})))
            elif len(current) > 1:
                ties += 1
            past.extend(current)
    return windows, ties


def internal_partition(windows, seed):
    """Reserve final unambiguous target for deterministic 20% of training users."""
    last = {}
    for w in windows:
        user = w['user_id']
        if int(hashlib.sha256(f'{seed}|{user}'.encode()).hexdigest()[:8], 16) % 5 == 0:
            last[user] = max(last.get(user, -1), w['target_timestamp'])
    train, val = [], []
    for w in windows:
        timestamp = last.get(w['user_id'])
        if timestamp is None or w['target_timestamp'] < timestamp:
            train.append(w)
        elif w['target_timestamp'] == timestamp:
            val.append(w)
    assert not {(w['user_id'], w['target_timestamp']) for w in train} & {
        (w['user_id'], w['target_timestamp']) for w in val}
    assert all(w['target_timestamp'] < last[w['user_id']] for w in train if w['user_id'] in last)
    return train, val


def metric(rank):
    return dict(ndcg_at_10=float(1 / np.log2(rank + 1)) if rank <= 10 else 0.,
                recall_at_10=float(rank <= 10), coverage_at_20=float(rank <= 20),
                coverage_at_50=float(rank <= 50))


def tensorize(windows, index, encode, device, max_len):
    seq, length = encode([w['history'] for w in windows], index, max_len=max_len, device=device)
    target = torch.tensor([index[w['target_item']] for w in windows], device=device)
    assert torch.all(length > 0)
    return seq, length, target


def train_epoch(model, data, opt, batch, seed):
    model.train()
    seq, length, target = data
    order = np.random.default_rng(seed).permutation(len(target))
    total = 0.
    for start in range(0, len(order), batch):
        ix = torch.tensor(order[start:start + batch], device=seq.device)
        opt.zero_grad(set_to_none=True)
        logits = model.forward_eval(seq[ix], length[ix])
        logits[:, 0] = -1e9
        loss = F.cross_entropy(logits, target[ix])
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        opt.step()
        total += float(loss.detach()) * len(ix)
    return total / len(target)


@torch.no_grad()
def validate(model, windows, data, ids, index, domains, batch):
    model.eval()
    seq, length, target = data
    ranks = []
    for start in range(0, len(windows), batch):
        scores = model.forward_eval(seq[start:start+batch], length[start:start+batch])[:, 1:].cpu().numpy()
        for w, values in zip(windows[start:start+batch], scores):
            seen = {index[i]-1 for i in w['seen_items']}
            target_index = index[w['target_item']] - 1
            # Reviews are unique user-item records; do not repair repeated targets.
            assert target_index not in seen
            pool = np.array([i for i in domains[w['target_domain']] if i not in seen])
            rank = 1 + int(np.sum(values[pool] > values[target_index])) + int(np.sum(
                (values[pool] == values[target_index]) & (pool < target_index)))
            ranks.append(rank)
    return {k: float(np.mean([metric(r)[k] for r in ranks])) for k in metric(1)}


def self_test(SASRec, encode):
    def e(t, item):
        return dict(user_id='u', timestamp=t, item_id=item, rating=5., domain='D')
    ws, ties = strict_windows([e(1,'a'), e(1,'b'), e(2,'c'), e(3,'d'), e(3,'e'), e(4,'f')])
    assert ties == 2 and [w['target_item'] for w in ws] == ['c','f']
    assert ws[0]['history'] == ['a','b'] and ws[1]['history'] == ['a','b','c','d','e']
    assert all(max(w['history_timestamps']) < w['target_timestamp'] for w in ws)
    seed_all(7)
    model = SASRec(6, hidden=8, blocks=1, heads=2, max_len=6, dropout=0.).eval()
    index = {x:i+1 for i,x in enumerate('abcdef')}
    seq, length = encode([['a','UNKNOWN','b']], index, max_len=6)
    assert length.tolist() == [2] and seq.tolist() == [[1,2,0,0,0,0]]
    with torch.no_grad():
        assert torch.allclose(model.forward_eval(seq,length), model.forward_eval(seq[:,:2],length), atol=1e-6)
        clone = SASRec(6, hidden=8, blocks=1, heads=2, max_len=6, dropout=0.).eval()
        clone.load_state_dict(model.state_dict())
        assert torch.equal(model.forward_eval(seq,length), clone.forward_eval(seq,length))
    tr, va = internal_partition(ws, 2026)
    assert len(tr)+len(va) == len(ws)
    return dict(strict_ties=True, strict_history=True, right_padding_last_valid=True,
                oov_dropped=True, state_roundtrip=True, internal_partition=True)


def summarize(rows, old, llm_pairs, draws=2000):
    groups = defaultdict(list)
    for row in rows:
        for cohort in [row['split']] + (['llm64'] if row['pair_id'] in llm_pairs else []):
            for group, value in [('all','all'),('history','1-4' if row['target_history_length']<=4 else '5+'),
                                 ('domain',row['target_domain'])]:
                groups[(cohort,group,value,row['setting'],row['pool'])].append(row)
    result = []
    for key, group in sorted(groups.items()):
        users = sorted({r['user_id'] for r in group})
        ui = {u:i for i,u in enumerate(users)}
        cnt = np.zeros(len(users))
        sums = np.zeros((len(users),4))
        diffs = np.zeros((len(users),2))
        fields = list(metric(1))
        for r in group:
            i = ui[r['user_id']]; cnt[i] += 1
            sums[i] += [r[f] for f in fields]
            base = old[(r['pair_id'], 'cf', int(r['setting']=='cross_domain'))]
            prefix = '' if r['pool']=='sampled50' else 'full_'
            diffs[i] += [r[f]-base[prefix+f] for f in fields[:2]]
        samples = np.random.default_rng(20261106).integers(0,len(users),(draws,len(users)))
        counts = cnt[samples].sum(1)
        boot = sums[samples].sum(1)/counts[:,None]
        db = diffs[samples].sum(1)/counts[:,None]
        row = dict(zip(['cohort','group','value','setting','pool'],key), targets=len(group), users=len(users))
        for j,f in enumerate(fields):
            row[f] = float(sums[:,j].sum()/cnt.sum())
            row[f+'_ci'] = np.quantile(boot[:,j],[.025,.975]).tolist()
        for j,f in enumerate(fields[:2]):
            row['delta_vs_svd_'+f] = float(diffs[:,j].sum()/cnt.sum())
            row['delta_vs_svd_'+f+'_ci'] = np.quantile(db[:,j],[.025,.975]).tolist()
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', default='runs/study/prepared')
    parser.add_argument('--output', default='runs/mechanism_v2/backend')
    parser.add_argument('--sibling-src', default='../llm4rec-bias-Integrated/src')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    sibling = Path(args.sibling_src).resolve()
    sys.path.insert(0,str(sibling))
    from llm4rec.cf.sasrec import SASRec, encode_sequences
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    tests = self_test(SASRec, encode_sequences)
    if args.self_test:
        print(json.dumps(tests,indent=2)); return
    start = time.perf_counter()
    src, out = Path(args.prepared), Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists() or (out/'checkpoint.pt').exists():
        raise FileExistsError('Use a fresh output directory.')
    events = json.loads((src/'train_events.json').read_text())
    requests = json.loads((src/'requests_all.json').read_text())
    llm = json.loads((src/'requests_llm.json').read_text())
    metadata = json.loads((src/'items.json').read_text())
    original = json.loads((src/'manifest.json').read_text())
    ids = np.load(src/'cf.npz', allow_pickle=True)['item_ids'].tolist()
    assert ids == sorted(ids)
    index = {item:i+1 for i,item in enumerate(ids)}
    cutoff = original['cohort_manifest']['global_cutoff_timestamp']
    eval_users = {q['user_id'] for q in requests}
    assert not {e['user_id'] for e in events} & eval_users
    assert all(e['timestamp'] < cutoff and e['item_id'] in index for e in events)
    windows, ties = strict_windows(events)
    train, val = internal_partition(windows,args.seed)
    assert len(val)>100 and len(train)>100
    domains = {d:np.array([i for i,item in enumerate(ids) if metadata[item]['domain']==d])
               for d in {e['domain'] for e in events}}
    config = dict(hidden=64, blocks=2, heads=2, max_len=50, dropout=.2)
    audit = dict(status='configuration_frozen_before_evaluation',config=config,seed=args.seed,
        epochs_cap=args.epochs,patience=args.patience,batch_size=args.batch_size,lr=.001,
        source_file=str(sibling/'llm4rec/cf/sasrec.py'),source_sha256=sha(sibling/'llm4rec/cf/sasrec.py'),
        adapter_sha256=sha(__file__),input_sha256={n:sha(src/n) for n in
            ['train_events.json','cf.npz','requests_all.json','requests_llm.json','items.json','manifest.json']},
        training_events=len(events),training_users=len({e['user_id'] for e in events}),
        training_items=len(ids),eligible_windows=len(windows),internal_training_windows=len(train),
        internal_validation_windows=len(val),tie_groups=ties,cutoff_timestamp=cutoff,
        selection='Full warm target-domain internal validation NDCG@10; last singleton timestamp for hash-selected 20% training users. No original validation/test outcomes select epochs.',
        target_rule='Only singleton timestamp targets with strictly earlier prefix; equal-time history ordered by item ID.',
        objective='Last-target full-softmax CE, padding masked, joint two-domain catalog; ratings ignored.',
        max_history=50,empty_query_policy='Explicit all-zero scores, lexicographic ties; counted in report.',
        tests=tests,training_eval_users_disjoint=True,all_training_events_before_cutoff=True,
        device=str(args.device),torch_version=torch.__version__)
    dump(out/'protocol.json',audit)
    dump(out/'internal_validation.json',val)
    print('Prepared',json.dumps({k:audit[k] for k in ['eligible_windows','internal_training_windows','internal_validation_windows','tie_groups']}),flush=True)
    device = torch.device(args.device)
    train_data = tensorize(train,index,encode_sequences,device,50)
    val_data = tensorize(val,index,encode_sequences,device,50)
    # Benchmark discarded: initialization/optimizer/RNG reset before model selection.
    seed_all(args.seed)
    model = SASRec(len(ids),**config).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    tick=time.perf_counter()
    seq,length,target=train_data
    model.train()
    for step in range(100):
        offset=(step*args.batch_size) % (len(train)-args.batch_size)
        sl=slice(offset,offset+args.batch_size)
        opt.zero_grad(set_to_none=True)
        logits=model.forward_eval(seq[sl],length[sl]);logits[:,0]=-1e9
        loss=F.cross_entropy(logits,target[sl]);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    if device.type=='cuda':torch.cuda.synchronize(device)
    bench=dict(steps=100,seconds=time.perf_counter()-tick,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
        device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU')
    dump(out/'benchmark.json',bench);print('Benchmark',json.dumps(bench),flush=True)
    del model,opt
    seed_all(args.seed)
    model=SASRec(len(ids),**config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    best=-1.;best_epoch=0;stale=0;log=[]
    for epoch in range(1,args.epochs+1):
        tick=time.perf_counter()
        loss=train_epoch(model,train_data,opt,args.batch_size,args.seed+epoch)
        metrics=validate(model,val,val_data,ids,index,domains,args.batch_size)
        record=dict(stage='selection',epoch=epoch,loss=loss,seconds=time.perf_counter()-tick,**metrics)
        log.append(record);dump(out/'training_log.json',log);print(json.dumps(record),flush=True)
        if metrics['ndcg_at_10']>best+1e-12:
            best=metrics['ndcg_at_10'];best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=args.patience:break
    # Freeze model selection before any held-out recommendation outcomes are scored.
    dump(out/'selection.json',dict(selected_epochs=best_epoch,internal_validation_ndcg=best,
        rule='Earliest best internal validation NDCG@10; patience 3. Refit all strict windows from same seed.',
        original_evaluation_outcomes_used_for_selection=False))
    del model,opt,train_data,val_data
    seed_all(args.seed)
    model=SASRec(len(ids),**config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    all_data=tensorize(windows,index,encode_sequences,device,50)
    for epoch in range(1,best_epoch+1):
        tick=time.perf_counter();loss=train_epoch(model,all_data,opt,args.batch_size,args.seed+epoch)
        record=dict(stage='refit',epoch=epoch,loss=loss,seconds=time.perf_counter()-tick)
        log.append(record);dump(out/'training_log.json',log);print(json.dumps(record),flush=True)
    model.eval()
    torch.save(dict(state_dict=model.state_dict(),config=config,item_ids=ids,selected_epochs=best_epoch),out/'checkpoint.pt')
    audit.update(checkpoint_sha256=sha(out/'checkpoint.pt'),selected_epochs=best_epoch,
                 frozen_before_external_evaluation=True)
    dump(out/'protocol.json',audit)
    # Score every old development request only after weights have been frozen.
    llm_pairs={q['pair_id'] for q in llm}
    rows=[];score_rows=[];known_zero=0;oov_total=0
    ordered=sorted(requests,key=lambda q:(q['pair_id'],q['setting']))
    with torch.no_grad(),(out/'rankings.jsonl').open('w') as file:
        for start_q in range(0,len(ordered),args.batch_size):
            batch=ordered[start_q:start_q+args.batch_size]
            histories=[[e['item_id'] for e in sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']))] for q in batch]
            seq,length=encode_sequences(histories,index,max_len=50,device=device)
            all_scores=model.forward_eval(seq,length)[:,1:].cpu().numpy()
            for q,hist,known,scores in zip(batch,histories,length.cpu().tolist(),all_scores):
                assert all(e['timestamp']<q['target_timestamp'] for e in q['history'])
                oov=sum(i not in index for i in hist);oov_total+=oov
                if known==0:scores[:]=0.;known_zero+=1
                assert np.all(np.isfinite(scores))
                ti=index[q['target_id']]-1;seen={index[i]-1 for i in hist if i in index}
                candidates=np.array([index[i]-1 for i in q['candidates']])
                full=np.array([i for i in domains[q['target_domain']] if i not in seen])
                assert ti in full and ti in candidates and len(set(candidates))==50
                context=dict(pair_id=q['pair_id'],user_id=q['user_id'],setting=q['setting'],
                    split=q['cohort_split'],target_domain=q['target_domain'],
                    target_history_length=q['target_history_length'],target_id=q['target_id'],
                    known_history_length=known,oov_history_events=oov)
                for name,pool in [('sampled50',candidates),('full_catalog',full)]:
                    order=pool[np.lexsort((pool,-scores[pool]))]
                    rank=int(np.flatnonzero(order==ti)[0])+1
                    row=dict(context,pool=name,pool_size=len(pool),target_rank=rank,**metric(rank))
                    rows.append(row)
                    file.write(json.dumps(dict(row,top50=[ids[i] for i in order[:50]]))+'\n')
                if q['pair_id'] in llm_pairs:
                    score_rows.append(dict(context,request_id=q['id'],candidates=q['candidates'],scores=scores[candidates].tolist(),
                                           scores_by_item={item:float(scores[index[item]-1]) for item in q['candidates']},
                                           score_type='raw_sasrec_logit'))
    dump(out/'scores_llm64.json',score_rows)
    np.savez_compressed(out/'scores_llm64.npz',request_ids=np.array([r['pair_id']+':'+r['setting'] for r in score_rows]),
        candidate_ids=np.array([r['candidates'] for r in score_rows]),scores=np.array([r['scores'] for r in score_rows],dtype=np.float32))
    with (out/'per_request.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    old={(r['pair_id'],r['method'],r['source_weight']):r for r in json.loads((src/'offline_results.json').read_text())}
    summary=summarize(rows,old,llm_pairs)
    dump(out/'summary.json',summary)
    with (out/'summary.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    audit.update(status='complete_development_evidence_not_confirmation',seconds=time.perf_counter()-start,
        rows=len(rows),llm_score_requests=len(score_rows),zero_known_history_requests=known_zero,
        oov_history_events=oov_total,benchmark=bench,bootstrap='2000 draws, user clusters, unadjusted exploratory 95% intervals',
        limitations=['Reused local compact SASRec implementation, not an independently benchmarked official port.',
            'Fixed architecture, one seed and internal-validation-selected epoch count; not presumed stronger.',
            'Equal-time historical events use deterministic item-ID order, without a known within-time order.',
            'Full-softmax sequential objective ignores rating values; backend differences are not pure CF-signal effects.',
            'All original validation/test outcomes have previously been inspected; all are development evidence.',
            'Warm catalog and full-period 5-core preprocessing remain inherited limitations.',
            'Sampled50 includes an injected positive; full_catalog never injects or repairs targets.'])
    dump(out/'manifest.json',audit)
    (out/'DONE').write_text('complete\n')
    print(json.dumps(dict(status='DONE',selected_epochs=best_epoch,seconds=audit['seconds'],
        results=[r for r in summary if r['group']=='all' and r['cohort'] in ['test','llm64'] and r['setting']=='target_only']),indent=2),flush=True)


if __name__=='__main__':
    main()

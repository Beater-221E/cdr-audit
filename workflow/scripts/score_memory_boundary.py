#!/usr/bin/env python3
"""Score frozen independent users with existing backends, without fitting anything."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def metric(rank):
    return dict(ndcg_at_10=float(1 / np.log2(rank + 1)) if rank <= 10 else 0.,
                recall_at_10=float(rank <= 10), coverage_at_20=float(rank <= 20),
                coverage_at_50=float(rank <= 50))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', default='runs/memory_boundary_v6/prepared')
    p.add_argument('--output', default='runs/memory_boundary_v6/backend')
    p.add_argument('--reference', default='runs/verification_v5/backend')
    p.add_argument('--content', default='runs/verification_v5/llm/prepared/content.npz')
    p.add_argument('--sibling-src', default='../llm4rec-bias-Integrated/src')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=512)
    a = p.parse_args()
    src, out, ref = Path(a.prepared), Path(a.output), Path(a.reference)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise FileExistsError('Use a fresh backend output; existing protocols are immutable.')
    assert (src / 'DONE.json').exists() and (ref / 'DONE').exists()
    start = time.perf_counter()
    qs, items, ids = (read(src / n) for n in ('requests.json', 'items.json', 'catalog.json'))
    old_qs = read(ref.parent / 'prepared/requests.json')
    train_manifest = read(ref.parent / 'prepared/manifest.json')
    heldout = set(read(src / 'heldout_users.json'))
    assert len({q['user_id'] for q in qs}) == len(qs)
    assert not {q['user_id'] for q in qs} & {q['user_id'] for q in old_qs}
    assert {q['user_id'] for q in qs} <= heldout
    assert sha(src / 'train_events.json') == sha(ref.parent / 'prepared/train_events.json')
    cf, content = RankingTool.load(ref / 'cf.npz'), RankingTool.load(a.content)
    assert cf.item_ids == content.item_ids == ids
    index = {item: i for i, item in enumerate(ids)}
    popularity = np.load(ref / 'popularity.npy').astype(np.float32)
    assert len(popularity) == len(ids)
    domains = {d: np.array([i for i, item in enumerate(ids) if items[item]['domain'] == d])
               for d in {q['target_domain'] for q in qs}}
    checks = 0
    for q in qs:
        assert len(q['candidates']) == len(set(q['candidates'])) == 50
        assert q['target_id'] in q['candidates']
        assert not set(q['candidates']) & {e['item_id'] for e in q['history']}
        assert q['user_id'] != q['donor_user_id']
        assert q['donor_length_matched'] == (len(q['history']) == len(q['donor_history']))
        assert all(e['timestamp'] < q['target_timestamp'] for e in q['history'] + q['source_history'] + q['donor_history'])
        assert all(e['user_id'] == q['user_id'] for e in q['history'] + q['source_history'])
        assert all(e['user_id'] == q['donor_user_id'] and e['domain'] == q['target_domain'] for e in q['donor_history'])
        assert all(items[i]['domain'] == q['target_domain'] for i in q['candidates'])
        checks += 9
    protocol = dict(version='memory-boundary-v6-backend', frozen_unix=time.time(),
                    requests=len(qs), weights_reused_without_training=True,
                    reference=str(ref), content_reference=a.content,
                    candidate_policy='All behavioral ablations on the identical original50; no true-user CF shortlist used to test personalization.',
                    full_catalog_policy='Warm target-domain catalog excluding the actual user strict target history in every condition.',
                    tie_policy='Exact score ties sorted by native item ID.',
                    conditions='CF/content target last1,last3,all x source weights0,.1,1; empty; same-domain length-matched donor history; SAS/popularity baselines.',
                    source_rule='Domain-normalized states: target_state + lambda * source_state; each state includes rating/5 and divides by event count, matching existing tool.',
                    empty_rule='CF/content zero user vector yields all-zero scores and lexical ties; separately report popularity as nonpersonal prior.',
                    donor_rule=read(src / 'protocol.json')['donor_rule'],
                    sas_rule='Frozen v5 checkpoint; true target history only; same batch512 as saved reference.',
                    costs='All methods have zero LLM tokens; this does not imply zero compute cost.',
                    limitations=read(src / 'protocol.json')['limitations'],
                    v5_user_overlap=0, training_users=train_manifest['train_users'],
                    heldout_users=len(heldout), device=a.device, batch_size=a.batch_size,
                    input_sha256={str(x): sha(x) for x in (src / 'requests.json', src / 'items.json', src / 'train_events.json', ref / 'cf.npz', ref / 'checkpoint.pt', Path(a.content), ref / 'popularity.npy')},
                    code_sha256=sha(__file__))
    write(out / 'protocol.json', protocol)
    for name, target in [('cf.npz', ref / 'cf.npz'), ('checkpoint.pt', ref / 'checkpoint.pt'), ('content.npz', Path(a.content))]:
        (out / name).symlink_to(os.path.relpath(target, out))
    sys.path.insert(0, str(Path(a.sibling_src).resolve()))
    from llm4rec.cf.sasrec import SASRec, encode_sequences
    ck = torch.load(ref / 'checkpoint.pt', map_location='cpu', weights_only=False)
    assert ck['item_ids'] == ids
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SASRec(len(ids), **ck['config']).to(a.device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    si = {item: i + 1 for i, item in enumerate(ids)}
    rows, score_rows, variants, direct = [], [], [], []
    audit = dict(status='pass', v5_user_overlap=0, training_unchanged=True, native_source_identity_verified=True,
                 strict_history_verified=True, original50_shared_across_all_ablations=True,
                 donor_length_matched=sum(q['donor_length_matched'] for q in qs), checks=checks,
                 donor_contains_target=sum(q['target_id'] in {e['item_id'] for e in q['donor_history']} for q in qs))

    def record(q, name, values, pools, context):
        assert np.isfinite(values).all(), (q['id'], name)
        ti = index[q['target_id']]
        for pool_name, pool in pools.items():
            order = pool[np.lexsort((pool, -values[pool]))]
            rank = int(np.flatnonzero(order == ti)[0]) + 1
            result = dict(context, backend=name, pool=pool_name, pool_size=len(pool), target_rank=rank,
                          top20=[ids[i] for i in order[:20]], **metric(rank))
            rows.append(result)
            direct.append(dict(context, method=name + '_' + pool_name, ranking=[ids[i] for i in order[:10]],
                               target_rank=rank, pool=pool_name, input_tokens=0, output_tokens=0, total_tokens=0, **metric(rank)))
            if pool_name == 'sampled50':
                # An independent item-level sort checks serialized ranking/tie conventions.
                order2 = sorted(q['candidates'], key=lambda item: (-float(values[index[item]]), item))
                assert [ids[i] for i in order] == order2
                audit['checks'] += 1

    with torch.no_grad():
        for start_q in range(0, len(qs), a.batch_size):
            batch = qs[start_q:start_q + a.batch_size]
            histories = [[e['item_id'] for e in sorted(q['history'], key=lambda e: (e['timestamp'], e['item_id']))] for q in batch]
            seq, lengths = encode_sequences(histories, si, max_len=50, device=a.device)
            sas_values = model.forward_eval(seq, lengths)[:, 1:].cpu().numpy()
            for q, h, known, sas in zip(batch, histories, lengths.cpu().tolist(), sas_values):
                if known == 0:
                    sas[:] = 0.
                seen = {index[i] for i in h if i in index}
                pools = {'sampled50': np.array([index[i] for i in q['candidates']]),
                         'full_catalog': np.array([i for i in domains[q['target_domain']] if i not in seen])}
                context = {k: q[k] for k in ('pair_id', 'user_id', 'target_domain', 'target_id', 'target_timestamp', 'target_history_length', 'source_history_length')}
                context.update(request_id=q['id'], setting='target_only', donor_length_matched=q['donor_length_matched'], history_bin='1-4' if len(h) <= 4 else '5+',
                               known_history_length=known, oov_history_events=sum(i not in index for i in h))
                sr = dict(context, candidates=q['candidates'])
                vr = dict(context, candidates=q['candidates'], donor_user_id=q['donor_user_id'], scores_by_condition={})
                for backend, tool in [('cf', cf), ('content', content)]:
                    history = sorted(q['history'], key=lambda e: (e['timestamp'], e['item_id']))
                    hs = {'all': history, 'last1': history[-1:], 'last3': history[-3:]}
                    # Compute the four primitive score vectors once, then combine linearly.
                    source_values = tool.embeddings @ tool.user_state(q['source_history'])
                    for hname, current in hs.items():
                        target_values = tool.embeddings @ tool.user_state(current)
                        for weight in (0., .1, 1.):
                            name = backend + '_h_' + hname + '_source_' + format(weight, 'g')
                            values = target_values + weight * source_values
                            vr['scores_by_condition'][name] = {i: float(values[index[i]]) for i in q['candidates']}
                            record(q, name, values, pools, context)
                            if hname == 'all' and weight == 0:
                                sr[backend + '_scores_by_item'] = vr['scores_by_condition'][name]
                                record(q, backend, values, pools, context)
                            if hname == 'all' and weight == .1:
                                sr[backend + '_source01_scores_by_item'] = vr['scores_by_condition'][name]
                    for condition, hh in [('empty', []), ('donor', q['donor_history'])]:
                        values = tool.embeddings @ tool.user_state(hh)
                        name = backend + '_' + condition
                        vr['scores_by_condition'][name] = {i: float(values[index[i]]) for i in q['candidates']}
                        record(q, name, values, pools, context)
                for backend, values in [('sasrec', sas), ('popularity', popularity)]:
                    sr[backend + '_scores_by_item'] = {i: float(values[index[i]]) for i in q['candidates']}
                    record(q, backend, values, pools, context)
                score_rows.append(sr)
                variants.append(vr)
                if len(score_rows) % 100 == 0:
                    print('Scored', len(score_rows), 'users', flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row['backend'], row['pool']].append(row)
    summary = [dict(backend=k[0], pool=k[1], users=len(v), **{m: float(np.mean([r[m] for r in v])) for m in metric(1)})
               for k, v in sorted(groups.items())]
    audit.update(requests=len(qs), conditions=len(groups)//2, metric_rows=len(rows), source_prefix_available=sum(bool(q['source_history']) for q in qs))
    for name, value in [('scores.json', score_rows), ('offline_variants.json', variants), ('metrics.json', rows),
                        ('direct_results.json', direct), ('summary.json', summary), ('audit.json', audit)]:
        write(out / name, value)
    manifest = dict(status='completed', seconds=time.perf_counter()-start, requests=len(qs), metric_rows=len(rows),
                    checkpoint_sha256=sha(ref / 'checkpoint.pt'), protocol_sha256=sha(out / 'protocol.json'),
                    output_sha256={name: sha(out / name) for name in ('scores.json', 'offline_variants.json', 'metrics.json', 'direct_results.json', 'summary.json', 'audit.json')})
    write(out / 'manifest.json', manifest)
    write(out / 'DONE.json', manifest)
    (out / 'DONE').write_text('complete\n')
    print('DONE', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()

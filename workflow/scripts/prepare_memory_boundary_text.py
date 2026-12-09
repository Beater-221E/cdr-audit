#!/usr/bin/env python3
"""Freeze personal evidence and build controlled reader cases, without outcomes."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from personal_rec.run import digest, item_text
from personal_rec.metrics import ranking_metrics

SYSTEM = ('You are a personal recommendation assistant. Rank the supplied candidates using '
          'the user request, supplied personal memory, and any recommendation-tool scores. '
          'Use only the supplied candidate aliases. Return a JSON array of exactly 10 distinct '
          'candidate aliases, ordered from most to least relevant. Return no explanation.')
WRITER_SYSTEM = ('Write a concise factual summary of the shopping preferences supported by the '
                 'supplied historical interactions. Preserve specific interests when supported. '
                 'Do not invent dislikes, intentions, or product attributes. These are positive '
                 'ratings, not explicit negative feedback. Output only the preference summary.')

def read(p):
    return json.loads(Path(p).read_text())

def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    t.replace(p)

def event_text(e, items):
    day = datetime.fromtimestamp(e['timestamp'], timezone.utc).strftime('%Y-%m-%d')
    domain = e['domain'].replace('_', ' ')
    return f"{day} | {domain} | rating={e['rating']:g}/5 | {item_text(items[e['item_id']])}"

def choose(history, order, items, count, cap):
    chosen = []
    for index in order:
        trial = chosen + [index]
        text = '\n'.join(event_text(history[i], items) for i in trial)
        if count(text) <= cap:
            chosen = trial
    return chosen, '\n'.join(event_text(history[i], items) for i in chosen)

def job(q, name, text, cap, stage='build', previous=None):
    prompt = f'Use at most {max(20, int(cap * .55))} words.\nHistorical interactions:\n{text}'
    if stage == 'update':
        prompt = ('Update the earlier preference summary using only the new historical '
                  'interactions below. Preserve earlier supported preferences when relevant. '
                  f'Use at most {max(20, int(cap * .55))} words.\nEarlier summary:\n'
                  '{previous_summary}\nNew interactions:\n' + text)
    return dict(request_id=q['id'], request_index=q['request_index'], name=name,
                cap=cap, stage=stage, previous=previous,
                messages=[dict(role='system', content=WRITER_SYSTEM), dict(role='user', content=prompt)],
                evidence_text=text, evidence_sha256=digest(text))

def select(a):
    from transformers import AutoTokenizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    root, backend, out = Path(a.prepared), Path(a.backend), Path(a.output)
    if (out / 'selection.json').exists():
        raise FileExistsError('Frozen selection exists; use a fresh output directory')
    qs, items = read(root / 'requests.json'), read(root / 'items.json')
    auxiliary_ids = set()
    for domain in sorted({q['target_domain'] for q in qs}):
        group = sorted([q for q in qs if q['target_domain'] == domain], key=lambda q: digest([q['id'], 'v6-auxiliary']))
        auxiliary_ids.update(q['id'] for q in group[:128])
    scores = {r['request_id']: r for r in read(backend / 'scores.json')}
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    count = lambda text: len(tok.encode(text, add_special_tokens=False))
    # Fitted only on the old, frozen training catalog, never test targets/history.
    ids = read(root / 'catalog.json')
    vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=12000)
    vec.fit([item_text(items[i]) for i in ids])
    selected, jobs = [], []
    for qi, q in enumerate(qs):
        q['request_index'] = qi
        history = q['history']
        assert history and all(e['timestamp'] < q['target_timestamp'] for e in history + q['source_history'])
        recent = sorted(range(len(history)), key=lambda i: (-history[i]['timestamp'], history[i]['item_id']))
        shown = sorted(q['candidates'], key=lambda i: (-scores[q['id']]['cf_scores_by_item'][i], i))[:20]
        h = vec.transform([item_text(items[e['item_id']]) for e in history])
        c = vec.transform([item_text(items[i]) for i in shown])
        relevance = np.asarray((h @ c.T).toarray()).max(axis=1)
        retrieved = sorted(range(len(history)), key=lambda i: (-float(relevance[i]), -history[i]['timestamp'], history[i]['item_id']))
        pool_vectors = vec.transform([item_text(items[i]) for i in q['candidates']])
        pool_relevance = np.asarray((h @ pool_vectors.T).toarray()).max(axis=1)
        pool_retrieved = sorted(range(len(history)), key=lambda i: (-float(pool_relevance[i]), -history[i]['timestamp'], history[i]['item_id']))
        variants, indices = {}, {}
        for name, order, cap in [('recent64', recent, 64), ('recent128', recent, 128),
                                 ('recent256', recent, 256), ('retrieved128', retrieved, 128),
                                 ('poolretrieved128', pool_retrieved, 128),
                                 ('raw', recent, 2048)]:
            indices[name], variants[name] = choose(history, order, items, count, cap)
        if not variants['retrieved128']:
            raise ValueError(('No event fits128', q['id']))
        combined = sorted(history + q['source_history'], key=lambda e: (e['timestamp'], e['domain'], e['item_id']))
        source_order = sorted(range(len(q['source_history'])), key=lambda i: (-q['source_history'][i]['timestamp'], q['source_history'][i]['item_id']))
        source_indices, source_text = choose(q['source_history'], source_order, items, count, 1024)
        cross_text = variants['raw'] + ('\n' + source_text if source_text else '')
        retained = {(e['domain'], e['item_id'], e['timestamp']) for e in
                    [history[i] for i in indices['raw']] + [q['source_history'][i] for i in source_indices]}
        cross_indices = [i for i, e in enumerate(combined) if (e['domain'], e['item_id'], e['timestamp']) in retained]
        last_time = max(e['timestamp'] for e in history)
        previous = [e for e in history if e['timestamp'] < last_time]
        new_events = [e for e in history if e['timestamp'] == last_time]
        prev_order = sorted(range(len(previous)), key=lambda i: (-previous[i]['timestamp'], previous[i]['item_id']))
        prev_indices, prev_text = choose(previous, prev_order, items, count, 2048)
        new_order = list(range(len(new_events)))
        new_indices, new_text = choose(new_events, new_order, items, count, 2048)
        is_auxiliary = q['id'] in auxiliary_ids
        for cap in ((64, 128, 256) if is_auxiliary else (128,)):
            jobs.append(job(q, f'summary{cap}', variants['raw'], cap))
        jobs.append(job(q, 'compressed128', variants['retrieved128'], 128))
        if is_auxiliary:
            jobs.append(job(q, 'cross_summary128', cross_text, 128))
            if previous:
                jobs.append(job(q, 'previous128', prev_text, 128))
            jobs.append(job(q, 'updated128', new_text, 128, 'update', 'previous128' if previous else None))
        selected.append(dict(request_id=q['id'], request_index=qi, variants=variants,
            auxiliary_cohort=is_auxiliary,
            selected_event_indices=indices, payload_tokens={k: count(v) for k, v in variants.items()},
            history_sha256=digest(history), source_history_sha256=digest(q['source_history']),
            writer_evidence_count=len(indices['raw']), total_history_count=len(history),
            cross_evidence_count=len(cross_indices), cross_indices=cross_indices,
            previous_evidence_count=len(prev_indices), update_evidence_count=len(new_indices),
            previous_history_count=len(previous), update_history_count=len(new_events),
            update_matches_fresh_evidence=(len(indices['raw']) == len(history) and
                len(prev_indices) == len(previous) and len(new_indices) == len(new_events)),
            cross_target_events=sum(combined[i]['domain'] == q['target_domain'] for i in cross_indices),
            cross_source_events=sum(combined[i]['domain'] != q['target_domain'] for i in cross_indices),
            visible_ids=shown, history_relevance=relevance.tolist()))
        if (qi + 1) % 100 == 0:
            print('Evidence selected', qi + 1, flush=True)
    protocol = read(ROOT / 'configs/memory_boundary_v6_protocol.json')
    write(out / 'selection.json', selected)
    write(out / 'writer_jobs.json', jobs)
    write(out / 'requests.json', qs)
    write(out / 'protocol.json', protocol)
    write(out / 'selection_manifest.json', dict(created_unix=time.time(), requests=len(qs), jobs=len(jobs),
        requests_sha256=digest(qs), evidence_sha256=digest(selected), jobs_sha256=digest(jobs),
        protocol_sha256=digest(protocol), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        empty_recent64=sum(not r['variants']['recent64'] for r in selected),
        truncated_writer_histories=sum(r['writer_evidence_count'] < r['total_history_count'] for r in selected),
        retrieval='TFIDF training-catalog fit; max similarity to entire unlabeled CF20; no heldout-label lookup'))
    print('SELECT DONE', len(qs), len(jobs), flush=True)

def finalize(a):
    from transformers import AutoTokenizer
    root, backend, out = Path(a.prepared), Path(a.backend), Path(a.output)
    if (out / 'DONE.json').exists():
        raise FileExistsError('Reader cases already frozen')
    qs, items = read(out / 'requests.json'), read(root / 'items.json')
    selections = {r['request_id']: r for r in read(out / 'selection.json')}
    scores = {r['request_id']: r for r in read(backend / 'scores.json')}
    writer = out.parent / 'writer'
    memories, calls = {}, {}
    for shard in sorted(writer.glob('shard_*')):
        assert (shard / 'DONE.json').exists(), str(shard)
        for row in read(shard / 'memories.json'):
            key = (row['request_id'], row['name'])
            assert key not in memories
            memories[key] = row
        for line in (shard / 'calls.jsonl').read_text().splitlines():
            call = json.loads(line)
            assert call['call_id'] not in calls
            calls[call['call_id']] = call
    jobs = read(out / 'writer_jobs.json')
    assert set(memories) == {(j['request_id'], j['name']) for j in jobs}
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    count = lambda text: len(tok.encode(text, add_special_tokens=False))
    cases, direct, memory_rows, audit = [], [], [], []
    for qi, q in enumerate(qs):
        sel, score = selections[q['id']], scores[q['id']]
        shown = sel['visible_ids']
        maps = {'cf': score['cf_scores_by_item'], 'sas': score['sasrec_scores_by_item'],
                'content': score['content_scores_by_item'], 'cf_source': score['cf_source01_scores_by_item']}
        alias_items = sorted(q['candidates'])
        random.Random(int(digest([q['id'], 'v6-aliases'])[:16], 16)).shuffle(alias_items)
        aliases = {item: f'C{j + 1:02d}' for j, item in enumerate(alias_items)}
        random_order = sorted(q['candidates'], key=lambda i: digest([q['id'], 'v6-display', i]))
        variants = {'none': dict(text='', build_input_tokens=0, build_output_tokens=0,
                                update_input_tokens=0, update_output_tokens=0, reuse='none', call_ids=[])}
        for name, text in sel['variants'].items():
            variants[name] = dict(text=text, build_input_tokens=0, build_output_tokens=0,
                                 update_input_tokens=0, update_output_tokens=0, reuse='none', call_ids=[])
        for name in ('summary64', 'summary128', 'summary256', 'compressed128', 'cross_summary128', 'updated128'):
            if (q['id'], name) not in memories:
                continue
            m = memories[q['id'], name]
            previous = memories.get((q['id'], 'previous128')) if name == 'updated128' else None
            variants[name] = dict(text=m['text'],
                build_input_tokens=previous['input_tokens'] if previous else (0 if name == 'updated128' else m['input_tokens']),
                build_output_tokens=previous['output_tokens'] if previous else (0 if name == 'updated128' else m['output_tokens']),
                update_input_tokens=m['input_tokens'] if name == 'updated128' else 0,
                update_output_tokens=m['output_tokens'] if name == 'updated128' else 0,
                reuse='query_conditioned' if name == 'compressed128' else 'persistent',
                call_ids=([previous['call_id']] if previous else []) + [m['call_id']],
                build_call_id=previous['call_id'] if previous else (None if name == 'updated128' else m['call_id']),
                update_call_id=m['call_id'] if name == 'updated128' else None,
                hit_output_cap=m['hit_output_cap'])
        memory_rows.append(dict(request_id=q['id'], variants=variants))
        base = {k: q[k] for k in ('user_id', 'target_id', 'target_domain', 'target_timestamp', 'target_history_length', 'source_history_length')}
        base.update(request_id=q['id'], request_index=qi, pair_id=q['id'], setting='target_only',
                    history_bin='1-4' if len(q['history']) <= 4 else '5+',
                    history_sha256=sel['history_sha256'], candidates_sha256=digest(q['candidates']),
                    previous_history_count=sel['previous_history_count'], writer_evidence_count=sel['writer_evidence_count'],
                    auxiliary_cohort=sel['auxiliary_cohort'],
                    update_matches_fresh_evidence=sel['update_matches_fresh_evidence'],
                    cross_target_events=sel['cross_target_events'], cross_source_events=sel['cross_source_events'])
        specs = [(f'cf_{m}', 'cf', m, 20) for m in ('none', 'recent64', 'recent128', 'recent256', 'retrieved128',
                   'compressed128', 'summary64', 'summary128', 'summary256', 'cross_summary128', 'updated128')]
        specs += [(f'sas_{m}', 'sas', m, 20) for m in ('none', 'recent128', 'summary128')]
        specs += [('text50_raw', None, 'raw', 50), ('text50_summary128', None, 'summary128', 50),
                  ('text50_retrieved128', None, 'poolretrieved128', 50), ('text20_summary128', None, 'summary128', 20)]
        specs += [(f'content_{m}', 'content', m, 20) for m in ('none', 'summary128')]
        specs += [('cf_source_none', 'cf_source', 'none', 20), ('cf_source_summary128', 'cf_source', 'summary128', 20),
                  ('cf_source_cross128', 'cf_source', 'cross_summary128', 20)]
        if not sel['auxiliary_cohort']:
            specs = [s for s in specs if s[0] in ('cf_none', 'cf_recent128', 'cf_summary128', 'cf_retrieved128', 'cf_compressed128')]
        for name, tool, memory, size in specs:
            pool = shown if size == 20 else q['candidates']
            if tool:
                values = maps[tool]
                order = sorted(pool, key=lambda i: (-values[i], i))
                low, high = min(values[i] for i in pool), max(values[i] for i in pool)
                norm = {i: (values[i] - low) / (high - low) if high > low else 0. for i in pool}
                payload = '\n'.join(f"{aliases[i]} | score={norm[i]:.6f} | {item_text(items[i])}" for i in order)
            else:
                order = [i for i in random_order if i in pool]
                payload = '\n'.join(f'{aliases[i]} | {item_text(items[i])}' for i in order)
            m = variants[memory]
            messages = [dict(role='system', content=SYSTEM), dict(role='user', content=q['request'] +
                        '\nPersonal memory:\n' + (m['text'] or 'None supplied.') + '\nCandidates:\n' + payload)]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            input_tokens = count(prompt)
            if input_tokens + 61 > 6144:
                raise ValueError(('Reader context budget exceeded', q['id'], name, input_tokens))
            row = dict(base, method=name, experiment='memory_boundary_v6', tool_kind=tool or 'none',
                candidate_pool='cf20' if size == 20 else 'sampled50', target_visible=q['target_id'] in pool,
                visible_ids=order, allowed_aliases=[aliases[i] for i in order],
                alias_to_item={aliases[i]: i for i in order}, messages=messages,
                memory_kind=memory, memory_text=m['text'], memory_payload_tokens=count(m['text']),
                memory_budget=2048 if memory == 'raw' else int(''.join(filter(str.isdigit, memory)) or '0'),
                history_scope='target_plus_source' if memory == 'cross_summary128' else 'target_only',
                behavioral_history_scope='target_plus_source' if tool == 'cf_source' else ('none' if tool is None else 'target_only'),
                memory_reuse=m['reuse'], memory_call_ids=m['call_ids'],
                memory_build_call_id=m.get('build_call_id'), memory_update_call_id=m.get('update_call_id'),
                candidate_payload_tokens=count(payload), prepared_input_tokens=input_tokens,
                prompt_messages_sha256=digest(messages))
            for stage in ('build', 'update'):
                for direction in ('input', 'output'):
                    key = f'{stage}_{direction}_tokens'
                    row[f'memory_{key}'] = m[key]
            if memory in sel['selected_event_indices']:
                row['selected_event_indices'] = sel['selected_event_indices'][memory]
            if memory == 'compressed128':
                row['selected_event_indices'] = sel['selected_event_indices']['retrieved128']
            cases.append(row)
        for tool, values in maps.items():
            for size, pool in [(20, shown), (50, q['candidates'])]:
                ranking = sorted(pool, key=lambda i: (-values[i], i))
                direct.append(dict(base, method=f'direct_{tool}{size}', reader='direct', ranking=ranking[:10],
                    visible_ids=pool, target_visible=q['target_id'] in pool, input_tokens=0, output_tokens=0, total_tokens=0,
                    **ranking_metrics(ranking[:10], q['target_id'], 10)))
        audit.append(dict(request_id=q['id'], target_visible=q['target_id'] in shown,
            retrieval_same_evidence=digest(sel['variants']['retrieved128']) ==
                next(j['evidence_sha256'] for j in jobs if j['request_id'] == q['id'] and j['name'] == 'compressed128'),
            history_length=len(q['history']), writer_evidence_count=sel['writer_evidence_count'],
            source_history_length=len(q['source_history']), previous_history_count=sel['previous_history_count']))
    assert all(row['retrieval_same_evidence'] for row in audit)
    assert len(cases) == len(qs) * 5 + sum(s['auxiliary_cohort'] for s in selections.values()) * 18
    write(out / 'cases.json', cases)
    write(out / 'direct_results.json', direct)
    write(out / 'memories.json', memory_rows)
    write(out / 'audit.json', audit)
    manifest = dict(protocol='memory_boundary_v6', requests=len(qs), cases=len(cases),
        conditions=sorted({c['method'] for c in cases}), cases_sha256=digest(cases),
        source_requests_sha256=digest(qs), writer_physical_calls=len(calls),
        writer_input_tokens=sum(c['input_tokens'] for c in calls.values()),
        writer_output_tokens=sum(c['output_tokens'] for c in calls.values()),
        writer_hit_caps=sum(m['hit_output_cap'] for m in memories.values()),
        evidence_sha256=digest(read(out / 'selection.json')), visible_targets=sum(r['target_visible'] for r in audit),
        max_prepared_input_tokens=max(c['prepared_input_tokens'] for c in cases),
        primary_tests=read(out / 'protocol.json')['primary_tests'])
    write(out / 'manifest.json', manifest)
    write(out / 'DONE.json', dict(cases=len(cases), manifest_sha256=digest(manifest)))
    print(json.dumps(manifest, indent=2), flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['select', 'finalize'])
    p.add_argument('--prepared', default='runs/memory_boundary_v6/prepared')
    p.add_argument('--backend', default='runs/memory_boundary_v6/backend')
    p.add_argument('--output', default='runs/memory_boundary_v6/llm/prepared')
    p.add_argument('--model-path', default='data/models/Qwen2.5-7B-Instruct')
    a = p.parse_args()
    {'select': select, 'finalize': finalize}[a.stage](a)

if __name__ == '__main__':
    main()

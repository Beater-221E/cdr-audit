#!/usr/bin/env python3
"""Freeze v7 B evidence, stable aliases and writer inputs without API calls."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_memory_boundary_api import digest, read, write

SYSTEM = ('You are a personal recommendation assistant. Rank the supplied candidates using '
          'the user request, supplied personal memory, and any recommendation-tool scores. '
          'Use only the supplied candidate aliases. Return a JSON array of exactly 10 distinct '
          'candidate aliases, ordered from most to least relevant. Return no explanation.')
WRITER_SYSTEM = ('Write a concise factual summary of the shopping preferences supported by the '
                 'supplied historical interactions. Preserve specific interests when supported. '
                 'Do not invent dislikes, intentions, or product attributes. These are positive '
                 'ratings, not explicit negative feedback. Output only the preference summary.')

def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def item_text(meta):
    """Identical static title/category serialization to v6 personal_rec.run."""
    title = ' '.join(str(meta.get('title', '')).split())[:90]
    cats = meta.get('categories', [])
    while cats and isinstance(cats[0], list):
        cats = cats[0]
    category = '/'.join(str(c) for c in cats[-2:])[:50] if isinstance(cats, list) else str(cats)[:50]
    return f'{title} [{category}]'

def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))

def render_facts(q, items, tokenizer, event_budget=96):
    """Return (text, provenance); retain every B event, clipping metadata only.

    The old event_text ordering is date/domain/rating/item metadata. Metadata is
    v6 static title/category. No item IDs, candidates, scores or target are read.
    """
    b_ids = set(q['b_item_ids'])
    events = [e for e in q['history'] if e['item_id'] in b_ids]
    if not events or {e['item_id'] for e in events} != b_ids:
        raise ValueError('B is empty or contains an item outside the history')
    if 'b_history' in q and q['b_history'] != events:
        raise ValueError('b_history must preserve all selected events in history order')
    lines, provenance = [], []
    for index, event in enumerate(events):
        if event['timestamp'] >= q['target_timestamp']:
            raise ValueError('Evidence is not a strict pre-target prefix')
        day = datetime.fromtimestamp(event['timestamp'], timezone.utc).strftime('%Y-%m-%d')
        prefix = f"{day} | {event['domain'].replace('_', ' ')} | rating={event['rating']:g}/5 | "
        metadata = item_text(items[event['item_id']])
        full = prefix + metadata
        if count_tokens(tokenizer, prefix) > event_budget:
            raise ValueError('Mandatory event fields exceed the frozen event budget')
        # Character-prefix clipping retains exact source bytes and avoids invalid
        # token-byte suffixes. Decrement until the complete event fits, with no
        # monotonic-tokenization assumption and without discarding an event.
        clipped = metadata
        while count_tokens(tokenizer, prefix + clipped) > event_budget:
            clipped = clipped[:-1]
        line = prefix + clipped
        lines.append(line)
        provenance.append(dict(event_index=index, item_id=event['item_id'],
            timestamp=event['timestamp'], domain=event['domain'], rating=event['rating'],
            full_reference_tokens=count_tokens(tokenizer, full),
            reference_tokens=count_tokens(tokenizer, line), metadata_clipped=clipped != metadata,
            metadata_characters_removed=len(metadata)-len(clipped), event_text_sha256=digest(line)))
    return '\n'.join(lines), provenance

def writer_messages(facts):
    # Exact v6 compressed128 instruction: floor(128*.55)=70 words.
    return [dict(role='system', content=WRITER_SYSTEM),
            dict(role='user', content='Use at most 70 words.\nHistorical interactions:\n' + facts)]

def prepare(args):
    from transformers import AutoTokenizer
    requests, items = read(args.requests), read(args.items)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    rows=[]
    seen=set()
    for q in requests:
        rid=q.get('request_id', q['id'])
        if rid in seen or len(q['candidates']) != 50 or len(set(q['candidates'])) != 50:
            raise ValueError('Duplicate request or invalid fixed50 candidate pool')
        seen.add(rid)
        facts, provenance=render_facts(q,items,tok)
        candidate_text={item:item_text(items[item]) for item in q['candidates']}
        aliases={item:f'C{i+1:02d}' for i,item in enumerate(q['candidates'])}
        rows.append(dict(request_id=rid,user_id=q['user_id'],domain=q['target_domain'],
            request=q['request'],request_sha256=digest(q),facts=facts,facts_sha256=digest(facts),
            facts_reference_tokens=count_tokens(tok,facts), b_item_ids=q['b_item_ids'],
            event_provenance=provenance, candidate_ids=q['candidates'],candidate_text=candidate_text,
            aliases=aliases,writer_messages=writer_messages(facts),
            writer_messages_sha256=digest(writer_messages(facts)),
            duplicate_events=len(provenance)-len(q['b_item_ids'])))
    tokenizer_files={str(p.relative_to(Path(args.model_path))):sha_file(p)
        for p in sorted(Path(args.model_path).glob('*'))
        if p.is_file() and p.name in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json')}
    manifest=dict(schema='evidence-coverage-text-v1',requests=len(rows),
        protocol_sha256=sha_file(args.protocol),requests_sha256=sha_file(args.requests),
        items_sha256=sha_file(args.items),code_sha256=sha_file(__file__),
        tokenizer_files=tokenizer_files,reference_event_budget=96,
        candidate_metadata='v6 item_text: title90/category50, static fields only',
        native_item_ids_sent=False,all_selected_events_retained=True,
        selected_events=sum(len(r['event_provenance']) for r in rows),
        clipped_events=sum(p['metadata_clipped'] for r in rows for p in r['event_provenance']),
        text_records_sha256=digest(rows),writer_instruction_sha256=digest(WRITER_SYSTEM))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'text.json').exists():
        if read(out/'text.json') != rows or read(out/'manifest.json') != manifest:
            raise ValueError('Frozen text changed; use a new version/output')
    else:
        write(out/'text.json',rows);write(out/'manifest.json',manifest)
    print(json.dumps(dict(status='text_frozen',requests=len(rows),selected_events=manifest['selected_events'],clipped_events=manifest['clipped_events'])))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--requests',required=True);p.add_argument('--items',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--model-path',default=str(ROOT/'data/models/Qwen2.5-7B-Instruct'))
    p.add_argument('--protocol',default=str(ROOT/'configs/evidence_coverage_v7_protocol.json'))
    prepare(p.parse_args())

if __name__=='__main__':main()

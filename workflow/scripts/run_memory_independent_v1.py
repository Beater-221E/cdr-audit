#!/usr/bin/env python3
"""Fresh-user study. Frozen rules, append-only dispatch, physical receipts, no retries.

All paths are derived from this checkout so the same files work on the login
node and the existing GPU pod. No previously resident process is stopped.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_independent_confirmation_v1'
REPORT = ROOT / 'reports/memory_independent_confirmation_v1'
RUN_ID = 'memory_independent_confirmation_v1'
N_USERS = 196
N_CORE = N_USERS * 7
MAX_INVALID = 4
QWEN = 'Qwen2.5-7B-Instruct'
MISTRAL = 'Mistral-7B-Instruct-v0.3'
MISTRAL_PATH = ROOT / 'data/models/Mistral-7B-Instruct-v0.3-pinned'
SERVERS = [
    {'url': 'http://127.0.0.1:18090', 'log': 'runs/interecagent_reproduction/local_server/requests.jsonl'},
    {'url': 'http://127.0.0.1:18092', 'log': 'runs/interecagent_reproduction/local_server_7b_gpu2_0_v2/requests.jsonl'},
]
MSERVERS = [{'url': f'http://127.0.0.1:{18120+2*g}',
    'log': f'runs/memory_independent_confirmation_v1/mistral_server_gpu{g}/requests.jsonl'} for g in (0,1)]
LOCK = threading.Lock()
STOP = threading.Event()
DISPATCHED = Counter()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

import run_cross_domain_memory_use as base
audit = load_module('independent_receipt_helpers', ROOT / 'runs/memory_mechanism_full_v1/run_full.py')
audit.RUN_ID = RUN_ID
construct = load_module('independent_text_helpers', ROOT / 'runs/memory_mechanism_full_v1/prepare_full.py')
old_sres = load_module('independent_rewrite_constants', ROOT / 'runs/memory_summary_replication_v1/run_sres.py')

def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def digest(v): return hashlib.sha256(audit.payload_bytes(v)).hexdigest()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, v): audit.atomic_json(Path(p), v)
def frozen(p, v):
    p = Path(p)
    if p.exists():
        assert read(p) == v, 'Frozen file differs: ' + str(p)
    else: audit.exclusive_json(p, v)

def tok_load(model=QWEN):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT / 'data/models/Qwen2.5-7B-Instruct' if model == QWEN else MISTRAL_PATH, local_files_only=True)

def token_count(tok, payload):
    ids = tok.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)
    assert isinstance(ids, list) and all(type(i) is int for i in ids)
    assert len(ids) + payload['max_tokens'] <= 32768, 'No context truncation allowed'
    return len(ids)

def health(server):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(server['url'] + '/v1/health', timeout=15) as f:
        h = json.load(f)
    assert h['status'] == 'ready'
    m = h['manifest']
    identity = {k: h['model'] if k == 'model' else m[k] for k in audit.IDENTITY_KEYS}
    return h, identity

def request(row, arm, payload, stage, model=QWEN, repeat=1):
    uid = row['user_id']
    key = [RUN_ID, model, stage, uid, arm, repeat]
    return {'call_id': 'mic1-' + digest(key)[:24], 'user_id': uid, 'arm': arm,
            'stage': stage, 'model': model, 'repeat': repeat,
            'target_domain': row.get('target_domain'), 'payload': payload,
            'request_sha256': audit.payload_hash(payload)}

def payload(row, text, model=QWEN):
    # Preserve the original serializer as well as original reader instructions.
    p = base.reader_payload(row, text)
    p['model'] = model
    return p

def positive_cases():
    """Known synthetic preferences, not measured Amazon relevance or retrieval."""
    rows = []
    colors = [('red', 'blue'), ('green', 'black'), ('white', 'pink'), ('blue', 'green'), ('black', 'red')]
    for i in range(100):
        good, other = colors[i % len(colors)]
        target_rank = [11, 15, 20, 25, 30][(i // 5) % 5]
        aliases = sorted(range(50), key=lambda j: digest(['positive', i, j]))
        candidates = []
        for rank in range(1, 51):
            color = good if rank == target_rank else other
            candidates.append({'alias': f'X{aliases[rank-1]+1:03}', 'cf_score': round(1-rank/100, 4),
                'cf_rank': rank, 'text': f'Title: Document folder, {color}; Category: Office folders; Brand: Example; Color: {color}'})
        uid = f'synthetic-{i:03}'
        row = {'user_id': uid, 'target_domain': 'Office_Products', 'candidates': candidates,
            'target_alias': candidates[target_rank-1]['alias'], 'target_cf_rank': target_rank,
            'matching': f'The user explicitly stated a preference for {good} office supplies and a dislike of {other} office supplies.',
            'mismatching': f'The user explicitly stated a preference for {other} office supplies and a dislike of {good} office supplies.'}
        assert sum(f'Color: {good}' in c['text'] for c in candidates) == 1
        assert row['target_alias'] not in [c['alias'] for c in candidates[:10]]
        rows.append(row)
    return rows

def source_manifest():
    names = ['scripts/run_memory_independent_v1.py', 'scripts/analyze_memory_independent_v1.py',
        'scripts/prepare_memory_independent_v1.py', 'scripts/run_cross_domain_memory_use.py',
        'scripts/prepare_cross_domain_memory_use.py', 'scripts/audit_cross_domain_transfer_users_v1.py',
        'personal_rec/cf.py',
        'runs/memory_mechanism_full_v1/run_full.py', 'runs/memory_mechanism_full_v1/prepare_full.py',
        'runs/memory_summary_replication_v1/run_sres.py', 'integrations/interecagent/serve_local.py',
        'runs/memory_boundary_supplement_v1/MODEL_DOWNLOAD.json']
    names += [str(p.relative_to(ROOT)) for p in sorted((RUN/'prepared').glob('*.json'))]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'data/models/Qwen2.5-7B-Instruct').glob('*'))
              if p.name in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'config.json']]
    names += [str(p.relative_to(ROOT)) for p in sorted(MISTRAL_PATH.glob('*'))
              if p.name in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'config.json']]
    return {name: sha(ROOT/name) for name in names}

def prepare():
    assert not (RUN/'LAUNCH.json').exists(), 'Already launched'
    rows = read(RUN/'prepared/confirmation.json')
    assert len(rows) == N_USERS and len({r['user_id'] for r in rows}) == N_USERS
    assert sorted(Counter(r['target_domain'] for r in rows).values()) == [98, 98]
    by = {r['user_id']: r for r in rows}
    assert sum(r['repeat_selected'] for r in rows) == N_USERS
    for r in rows:
        d = by[r['donor_user_id']]
        assert d['donor_user_id'] == r['user_id'] and d['user_id'] != r['user_id']
        assert d['target_domain'] == r['target_domain']
        assert d['donor_component_id'] == r['donor_component_id']
        assert max(x['timestamp'] for x in r['source_evidence']) < min(r['target_timestamp'], d['target_timestamp'])
        assert max(x['timestamp'] for x in d['source_evidence']) < min(r['target_timestamp'], d['target_timestamp'])
        assert d['repeat_selected'] == r['repeat_selected']
        assert len(r['candidates']) == 50 and len({c['alias'] for c in r['candidates']}) == 50
    tok = tok_load()
    style_users = sorted(rows, key=lambda r: digest(['style-before-outcome', r['user_id']]))
    style, checks = [], []
    for row in style_users:
        a = row['source_text']
        b = re.sub(r'\s*\n\s*', ' ', a)
        assert re.sub(r'\s+', ' ', a).strip() == re.sub(r'\s+', ' ', b).strip()
        na, nb = len(tok.encode(a, add_special_tokens=False)), len(tok.encode(b, add_special_tokens=False))
        checks.append({'user_id': row['user_id'], 'tokens_record_lines': na, 'tokens_one_paragraph': nb,
                       'relative_token_delta': abs(na-nb)/max(na,1), 'identical': a == b})
        for arm, text in [('LINE', a), ('PARAGRAPH', b)]:
            style.append(request(row, arm, payload(row, text), 'layout'))
    style_ok = all(x['relative_token_delta'] <= .05 for x in checks) and sum(not x['identical'] for x in checks)>=math.ceil(.9*N_USERS)
    frozen(RUN/'layout_checks.json', {'passed': style_ok, 'n': N_USERS, 'checks': checks,
        'meaning': 'Whitespace layout only; exact normalized text; not semantic compression or natural-profile style'})
    frozen(RUN/'layout_requests.json', style if style_ok else [])
    pos = positive_cases()
    frozen(RUN/'positive_control/cases.json', pos)
    reqs = [request(r, arm, payload(r, r[text]), 'positive') for r in pos
            for arm, text in [('MATCH', 'matching'), ('MISMATCH', 'mismatching')]]
    frozen(RUN/'positive_control/requests.json', reqs)
    writers = [request(r, 'M1', base.writer_payload(r), 'writer_m1') for r in rows]
    frozen(RUN/'writer_m1_requests.json', writers)
    protocol = {
        'schema': RUN_ID, 'frozen_before_calls': True, 'user_authorization': read(RUN/'INTENT.json')['authorized_by'],
        'cohort': 'IO fresh users, sample-limited independent replication', 'users': N_USERS, 'target_domain_counts': dict(Counter(r['target_domain'] for r in rows)),
        'feasibility_amendment': read(RUN/'AMENDMENT.json'),
        'selection_seed': 20261117, 'source_facts': 'Original <=6 strict-before positive metadata facts',
        'population_boundary': 'Original eligible_request reused; fresh historical-user exclusions and reciprocal time-compatible-pair eligibility are additional restrictions. New fixed domain-assignment seed; not an unconditional sample of the original cohort population.',
        'donor': 'Same target domain; disjoint reciprocal pairs; both histories before both target events',
        'donor_marginals': 'Reciprocal permutation uses each new M1 text once as own and once as donor within domain; marginal text-length/content distribution is identical across these arms',
        'arms': ['F', 'N', 'M1', 'M3', 'M4', 'D1'], 'same_text_repeat_users': N_USERS,
        'primary_by_reader': ['HR(M1)-HR(D1)', 'pairwise_hit_disagreement(M1,M3,M4)-hit_disagreement(M1,M1r), on identical repeat users'],
        'confidence': {'primary_per_reader': .975, 'secondary': .95, 'layout': .95, 'synthetic_positive': .95,
                       'family_note': 'Two primary hypotheses per reader; no omnibus cross-experiment significance claim'},
        'bootstrap': {'replicates': 10000, 'seed': 20261117, 'unit': 'reciprocal donor pair',
                      'strata': 'target domain', 'weights': 'fixed original 0.5/0.5; report exclusions'},
        'practical_threshold': {'ndcg': .01, 'hr': .01, 'meaning': 'precision reference, not powered equivalence guarantee'},
        'writer': {'model': QWEN, 'temperature': 0, 'max_tokens': 192,
                   'M1': base.WRITER_SYSTEM, 'M3': old_sres.WRITER_SYS, 'M4': old_sres.WRITER_SYS_M4,
                   'invalid_policy': 'M1 uses own F; M3/M4 use new M1; retained ITT, separately reported'},
        'reader': {'primary': QWEN, 'replication': MISTRAL, 'temperature': 0, 'max_tokens': 256,
                   'replicas': 'Two identical per-model services; fixed user-to-replica assignment',
                   'primary_invalid_policy': 'strict-zero only for reconciled format-invalid generations; no CF fallback',
                   'sensitivity': 'common-valid and no-writer-fallback; never silent replacement'},
        'neutral': 'Reuse frozen complete-sentence exact-token-budget constructor from v5, matched to new M1',
        'caps': {'writer': N_USERS*3, 'qwen_reader': 16+N_CORE+200+(N_USERS*2 if style_ok else 0), 'mistral_reader': 16+N_CORE,
                 'encoder': 0, 'automatic_retries': 0},
        'stages': ['Qwen format technical 16', 'M1 writers 196', 'M3/M4 writers 392',
                   'freeze readers', 'Qwen 1372 + positive 200 + feasible layout 392',
                   'independent offline analysis', 'spare-memory Mistral technical16 + 1372', 'final offline analysis'],
        'gates': {'technical': 'All 16 valid; output repeat differences recorded, not used to select/retune',
                  'writer_invalid_per_version_max': MAX_INVALID, 'reader_invalid_per_arm_max': MAX_INVALID,
                  'transport_or_receipt_unknown': 'Stop current batch/study; no automatic retry or partial confirmatory analysis',
                  'mistral': 'Only start on verified spare memory; never stop pre-existing service'},
        'layout': {'enabled': style_ok, 'n': N_USERS, 'fact_preservation': 'exact whitespace-normalized string equality',
                   'length_tolerance': .05, 'minimum_changed_users':math.ceil(.9*N_USERS), 'not_claimed': 'semantic compression or human-validated natural style'},
        'positive_control': {'cases': 100, 'primary': 'known-compatible target HR(MATCH)-HR(MISMATCH)',
                             'scope': 'synthetic assay sensitivity, not real recommendation effectiveness'},
        'no_human_audit': True, 'no_ai_judge_used_as_human': True,
        'natural_candidate_analysis': 'Coverage only; no natural-pool LLM calls in this bounded launch',
        'interpretation': 'Independent user confirmation within this new eligibility/assignment cohort; no general memory or unified mechanism claim'
    }
    frozen(RUN/'protocol.json', protocol)
    files = source_manifest()
    for p in [RUN/'INTENT.json', RUN/'AMENDMENT.json', RUN/'protocol.json', RUN/'resource_preflight.json', RUN/'offline_validation.json', RUN/'layout_checks.json', RUN/'layout_requests.json',
              RUN/'positive_control/cases.json', RUN/'positive_control/requests.json', RUN/'writer_m1_requests.json']:
        files[str(p.relative_to(ROOT))] = sha(p)
    frozen(RUN/'FREEZE.json', {'created_utc': now(), 'files': files})
    print(json.dumps({'status': 'PREPARED', 'caps': protocol['caps'], 'layout': style_ok}))

def verify():
    for name, h in read(RUN/'FREEZE.json')['files'].items():
        assert sha(ROOT/name) == h, 'Frozen input/code changed: ' + name

def make_stage(name, reqs, tok):
    reqs = sorted(reqs, key=lambda r: digest(['dispatch', r['call_id']]))
    for r in reqs:
        assert audit.payload_hash(r['payload']) == r['request_sha256']
        r['prompt_tokens'] = token_count(tok, r['payload'])
    frozen(RUN/'stages'/f'{name}.json', reqs)
    frozen(RUN/'stages'/f'{name}.freeze.json', {'requests_sha256': sha(RUN/'stages'/f'{name}.json'), 'count': len(reqs)})
    return reqs

def infer(r, server, identity):
    if STOP.is_set(): return None
    verify_payload = audit.payload_hash(r['payload'])
    assert verify_payload == r['request_sha256']
    with LOCK:
        sent = RUN/'sent'/f"{r['call_id']}.json"
        assert not sent.exists(), 'Duplicate/unknown attempted request; never auto-resend'
        caps = read(RUN/'protocol.json')['caps']
        kind = 'writer' if r['stage'].startswith('writer') else ('qwen_reader' if r['model']==QWEN else 'mistral_reader')
        assert DISPATCHED[kind] < caps[kind], 'Per-kind call budget exhausted'
        log = ROOT/server['log']; st = log.stat()
        marker = {'call_id': r['call_id'], 'request_sha256': r['request_sha256'], 'server': server,
                  'started_utc': now(), 'log_offset': st.st_size, 'log_inode': st.st_ino,
                  'model': r['model'], 'stage': r['stage'], 'arm': r['arm']}
        audit.exclusive_json(sent, marker)
        audit.append_ledger(RUN/'attempts.jsonl', marker)
        DISPATCHED[kind] += 1
    rec = {**r, **marker, 'valid': False, 'executed': False, 'execution_unknown': True}
    start = time.monotonic()
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(server['url']+'/v1/chat/completions', data=audit.payload_bytes(r['payload']),
            headers={'Content-Type': 'application/json', 'X-Experiment-Run': RUN_ID, 'X-Experiment-Client-Call': r['call_id']})
        with op.open(req, timeout=600) as f:
            raw = f.read().decode(); status = f.status
        save(RUN/'responses'/f"{r['call_id']}.json", {'raw_response': raw, 'http_status': status, 'received_utc': now()})
        body = audit.strict_json(raw)
        assert status == 200 and body['model'] == identity['model'] == r['model']
        assert len(body['choices']) == 1
        c = body['choices'][0]; text = c['message']['content']; finish = c['finish_reason']; usage = body['usage']
        audit.validate_usage(usage, r['payload']['max_tokens'])
        assert usage['prompt_tokens'] == r['prompt_tokens'], 'Tokenizer usage mismatch'
        assert (ROOT/server['log']).stat().st_ino == marker['log_inode']
        receipt = audit.validate_receipt(audit.read_physical(ROOT/server['log'], marker['log_offset']), r, body, text, usage, finish)
        assert receipt['effective']['temperature'] == 0 and receipt['effective']['max_tokens'] == r['payload']['max_tokens']
        rec.update(raw_response=raw, raw_output=text, finish_reason=finish, usage=usage,
                   response_id=body['id'], response_model=body['model'], executed=True, execution_unknown=False,
                   server_receipt=receipt, physical_record_reconciled=True)
        if r['stage'].startswith('writer'):
            valid, why = old_sres.valid_summary(text)
            rec.update(valid=bool(valid and finish == 'stop'), validation_errors=[] if valid and finish == 'stop' else [why, finish])
        else:
            doc = json.loads(r['payload']['messages'][1]['content'])
            rec.update(audit.validate_generation(text, [c['alias'] for c in doc['candidates']], finish, status))
    except Exception as e:
        rec['error'] = repr(e); STOP.set()
    rec.update(elapsed_seconds=time.monotonic()-start, completed_utc=now())
    save(RUN/'records'/f"{r['call_id']}.json", rec)
    return rec

def dispatch(name, reqs, servers, tok, writer=False, technical=False):
    verify()
    reqs = make_stage(name, reqs, tok)
    identities = []
    for s in servers:
        h, identity = health(s); identities.append(identity)
        assert identity['model'] == reqs[0]['model']
        assert identity['chat_template_sha256'] == hashlib.sha256(tok.chat_template.encode()).hexdigest()
        reference = (sha(ROOT/'runs/memory_boundary_supplement_v1/MODEL_DOWNLOAD.json')
            if reqs[0]['model'] == MISTRAL else
            read(RUN/'resource_preflight.json')['health']['18090']['manifest']['reference_manifest_sha256'])
        assert identity['reference_manifest_sha256'] == reference, 'Model reference changed'
        assert identity['server_source_sha256'] == sha(ROOT/'integrations/interecagent/serve_local.py')
        expected_runtime = read(RUN/'resource_preflight.json')['health']['18090']['manifest']['runtime']
        assert h['manifest']['runtime'] == expected_runtime, 'Runtime changed'
    assert all(x == identities[0] for x in identities)
    frozen(RUN/'stages'/f'{name}.servers.json', {'identities': identities, 'servers': servers})
    buckets = [[] for _ in servers]
    for r in reqs: buckets[int(digest(['server', r['user_id']])[:8],16)%len(servers)].append(r)
    result = []; invalid = Counter(); completed = 0; started = time.time()
    def slot(i):
        nonlocal completed
        local = []
        for r in buckets[i]:
            if STOP.is_set(): break
            try: rec = infer(r, servers[i], identities[i])
            except Exception:
                STOP.set()
                raise
            if rec is None: break
            local.append(rec)
            with LOCK:
                completed += 1
                if not rec['valid']: invalid[rec['arm']] += 1
                if rec.get('execution_unknown') or (technical and not rec['valid']) or invalid[rec['arm']] > MAX_INVALID: STOP.set()
                save(RUN/'STATUS.json', {'status': 'RUNNING', 'stage': name, 'completed': completed,
                    'planned': len(reqs), 'invalid_by_arm': dict(invalid), 'updated_utc': now(),
                    'stage_elapsed_seconds': time.time()-started,
                    'stage_remaining_seconds_estimate': (time.time()-started)/completed*(len(reqs)-completed)})
            if completed % 50 == 0: print(f'{name}: {completed}/{len(reqs)}', flush=True)
        return local
    with ThreadPoolExecutor(max_workers=len(servers)) as pool:
        for f in as_completed([pool.submit(slot, i) for i in range(len(servers))]): result.extend(f.result())
    ok = len(result) == len(reqs) and not STOP.is_set()
    for i,s in enumerate(servers):
        assert health(s)[1] == identities[i]
    frozen(RUN/'stages'/f'{name}.result.json', {'passed': ok, 'expected': len(reqs), 'actual': len(result),
        'invalid_by_arm': dict(invalid), 'physical_receipts_verified': sum(bool(r.get('physical_record_reconciled')) for r in result),
        'elapsed_seconds': time.time()-started})
    if not ok: raise RuntimeError('Stage failed; no retries: ' + name)
    return result

def technical(rows, model):
    chosen = []
    for domain in sorted({r['target_domain'] for r in rows}):
        chosen += sorted([r for r in rows if r['target_domain']==domain], key=lambda r:digest(['tech',r['user_id']]))[:4]
    return [request(r, 'F', payload(r, r['source_text'], model), 'technical', model, repeat)
            for r in chosen for repeat in (1,2)]

def readers(rows, texts, model):
    result = []
    for row in rows:
        u = row['user_id']
        for arm in ['F','N','M1','M3','M4','D1']:
            t = texts[row['donor_user_id']]['M1'] if arm == 'D1' else texts[u][arm]
            result.append(request(row, arm, payload(row,t,model), 'core', model))
        if row['repeat_selected']:
            result.append(request(row,'M1r',payload(row,texts[u]['M1'],model),'core',model))
    assert len(result)==N_CORE
    return result

def analyze():
    subprocess.run([sys.executable, '-B', str(ROOT/'scripts/analyze_memory_independent_v1.py')], cwd=ROOT, check=True)

def start_mistral():
    memory={g:int(subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip()) for g in (0,1)}
    assert all(v>=23500 for v in memory.values()), f'Mistral spare memory gate failed: {memory}'
    for g in (0,1):
        with socket.socket() as s:s.bind(('127.0.0.1',18120+2*g))
    frozen(RUN/'MISTRAL_ADMISSION.json', {'free_MiB':memory,'required_MiB_per_gpu':23500,
                                        'no_existing_process_stopped':True,'utc':now()})
    processes=[]
    try:
        for g in (0,1):
            with (RUN/f'mistral_server_gpu{g}.log').open('xb') as log:
                processes.append(subprocess.Popen([sys.executable,'-B','-u',__file__,'--mistral-server','--gpu',str(g)],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
        frozen(RUN/'MISTRAL_PROCESS.json',{'pids':[p.pid for p in processes],'owned_by':RUN_ID,'utc':now()})
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            if any(p.poll() is not None for p in processes):raise RuntimeError('Owned Mistral server exited during startup')
            try:
                if all(health(s)[0]['model']==MISTRAL for s in MSERVERS):return processes
            except Exception:pass
            time.sleep(5)
        raise TimeoutError('Owned Mistral servers startup timed out')
    except Exception:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:p.kill();p.wait(timeout=30)
        raise

def mistral_server(gpu):
    import torch
    torch.cuda.set_per_process_memory_fraction(.48,gpu)
    mod=load_module('independent_mistral_http',ROOT/'integrations/interecagent/serve_local.py')
    mod.MODEL=MISTRAL
    sys.argv=[str(ROOT/'integrations/interecagent/serve_local.py'),'--model-path',str(MISTRAL_PATH),
        '--reference-manifest',str(ROOT/'runs/memory_boundary_supplement_v1/MODEL_DOWNLOAD.json'),
        '--output',str(RUN/f'mistral_server_gpu{gpu}'),'--gpu',str(gpu),'--host','127.0.0.1','--port',str(18120+2*gpu)]
    mod.main()

def worker():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify(); owned=[]
        try:
            assert not (RUN/'attempts.jsonl').exists(), 'No automatic resume'
            rows=read(RUN/'prepared/confirmation.json'); by={r['user_id']:r for r in rows}; tok=tok_load()
            dispatch('qwen_technical',technical(rows,QWEN),SERVERS,tok,technical=True)
            m1=dispatch('writer_m1',read(RUN/'writer_m1_requests.json'),SERVERS,tok,writer=True)
            texts={r['user_id']:{'F':r['source_text']} for r in rows}; fallbacks=[]
            for rec in m1:
                u=rec['user_id'];texts[u]['M1']=rec['raw_output'].strip() if rec['valid'] else texts[u]['F']
                if not rec['valid']: fallbacks.append({'user_id':u,'arm':'M1'})
            rewrites=[]
            for row in rows:
                for arm,system in [('M3',old_sres.WRITER_SYS),('M4',old_sres.WRITER_SYS_M4)]:
                    p={'model':QWEN,'temperature':0,'stream':False,'max_tokens':192,
                        'messages':[{'role':'system','content':system},{'role':'user','content':texts[row['user_id']]['M1']}]}
                    rewrites.append(request(row,arm,p,'writer_rewrite'))
            rw=dispatch('writer_rewrite',rewrites,SERVERS,tok,writer=True)
            for rec in rw:
                u=rec['user_id'];a=rec['arm'];texts[u][a]=rec['raw_output'].strip() if rec['valid'] else texts[u]['M1']
                if not rec['valid']:fallbacks.append({'user_id':u,'arm':a})
            neutral_audit=[]
            for u,t in texts.items():
                n, check=construct.public_placeholder(tok,'N',len(tok.encode(t['M1'],add_special_tokens=False)))
                assert check['exact_roundtrip'],'Neutral exact budget gate'
                t['N']=n;neutral_audit.append({'user_id':u,**check})
            frozen(RUN/'source_texts.json',texts);frozen(RUN/'writer_fallbacks.json',fallbacks)
            frozen(RUN/'neutral_construction.json',neutral_audit)
            dispatch('qwen_core',readers(rows,texts,QWEN),SERVERS,tok)
            dispatch('positive',read(RUN/'positive_control/requests.json'),SERVERS,tok)
            style=read(RUN/'layout_requests.json')
            if style:dispatch('layout',style,SERVERS,tok)
            analyze()
            save(RUN/'STATUS.json',{'status':'QWEN_COMPLETE_STARTING_MISTRAL','updated_utc':now()})
            owned=start_mistral(); mtok=tok_load(MISTRAL)
            dispatch('mistral_technical',technical(rows,MISTRAL),MSERVERS,mtok,technical=True)
            dispatch('mistral_core',readers(rows,texts,MISTRAL),MSERVERS,mtok)
            analyze();verify()
            save(RUN/'STATUS.json',{'status':'COMPLETED','updated_utc':now(),'automatic_retries':0})
        except Exception as exc:
            save(RUN/'STATUS.json',{'status':'HALTED','error':repr(exc),'updated_utc':now(),'automatic_retries':0})
            try:analyze()
            except Exception as secondary:print('Partial-status analysis:',repr(secondary),flush=True)
            raise
        finally:
            for process in owned:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=30)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=30)

def launch():
    verify()
    assert socket.gethostname()=='user-1928703','Run on the verified existing two-GPU pod'
    for server in SERVERS:
        h,_=health(server);assert h['model']==QWEN
    assert not (RUN/'LAUNCH.json').exists()
    audit.exclusive_json(RUN/'LAUNCH.json',{'status':'RESERVED','utc':now(),'freeze':sha(RUN/'FREEZE.json')})
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    with (RUN/'background.log').open('xb') as log:
        child=subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    receipt={'status':'LAUNCHED','pid':child.pid,'host':socket.gethostname(),'utc':now(),
             'caps':read(RUN/'protocol.json')['caps'],'freeze_sha256':sha(RUN/'FREEZE.json')}
    save(RUN/'LAUNCH.json',receipt);print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','launch','worker','mistral-server']:g.add_argument('--'+flag,action='store_true')
    p.add_argument('--gpu',type=int,choices=(0,1),default=0)
    args=p.parse_args()
    if args.prepare:prepare()
    elif args.launch:launch()
    elif args.worker:worker()
    else:mistral_server(args.gpu)

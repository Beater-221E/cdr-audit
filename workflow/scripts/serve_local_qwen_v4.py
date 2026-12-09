#!/usr/bin/env python3
"""Private-network, credential-free Transformers chat service for local experiments.

Only implements the narrow, greedy OpenAI chat-completions subset used here.
Each GPU owns one independent model replica. Batches contain equal generation
caps; actual input tokens exclude padding, output tokens include the first EOS.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future
import hashlib
import importlib.metadata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import multiprocessing as mp
import os
import platform
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import uuid

MODEL = 'Qwen2.5-7B-Instruct'
SCHEMA = 'local-qwen-transformers-v1'
GENERATION = dict(do_sample=False, num_beams=1, repetition_penalty=1.0,
                  dtype='bfloat16', attention='sdpa', seed=0,
                  temperature=None, top_p=None, top_k=None, use_cache=True)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                   separators=(',', ':')).encode()).hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def runtime_versions():
    return {**{name: importlib.metadata.version(name) for name in
               ('torch', 'transformers', 'tokenizers', 'accelerate')},
            'python': platform.python_version()}


def make_manifest(model_path, destination, previous_manifest=None):
    root = Path(model_path)
    names = ['config.json', 'generation_config.json', 'tokenizer.json',
             'tokenizer_config.json', 'vocab.json', 'merges.txt',
             'model.safetensors.index.json']
    names += sorted(p.name for p in root.glob('model-*.safetensors'))
    if not names[-1].endswith('.safetensors'):
        raise ValueError('No local weight shards found')
    previous_files = json.loads(Path(previous_manifest).read_text())['files'] if previous_manifest else None
    if previous_files is not None:
        assert set(previous_files) == set(names)
        assert all((root / name).stat().st_size == previous_files[name]['bytes'] for name in names)
        files = previous_files
    else:
        files = {name: {'sha256': sha_file(root / name), 'bytes': (root / name).stat().st_size}
                 for name in names}
    config = json.loads((root / 'config.json').read_text())
    tokconf = json.loads((root / 'tokenizer_config.json').read_text())
    identity = dict(schema=SCHEMA, model=MODEL, files=files,
                    chat_template_sha256=digest(tokconf.get('chat_template')),
                    architecture=config.get('architectures'),
                    context_limit=config.get('max_position_embeddings'),
                    generation=GENERATION, server_source_sha256=sha_file(__file__),
                    source_path='scripts/' + Path(__file__).name,
                    runtime=runtime_versions())
    manifest = dict(**identity, identity_sha256=digest(identity),
                    system_fingerprint='local-qwen25-7b-' + digest(identity)[:24],
                    token_accounting=dict(prompt='actual apply_chat_template token IDs; no left padding',
                                          completion='actual generated token IDs through first EOS inclusive; no right padding',
                                          reasoning_tokens=0, cached_tokens=0,
                                          truncation='never; reject context overflow'))
    if Path(destination).exists():
        assert json.loads(Path(destination).read_text()) == manifest, 'Manifest changed'
    else:
        write(destination, manifest)
    return manifest


def validate_payload(payload):
    if not isinstance(payload, dict) or payload.get('model') != MODEL:
        raise ValueError('Expected model ' + MODEL)
    if payload.get('stream', False) or payload.get('temperature', 0) != 0:
        raise ValueError('Only nonstreaming temperature=0 is supported')
    allowed = {'model', 'messages', 'max_tokens', 'temperature', 'stream', 'chat_template_kwargs'}
    if set(payload) - allowed:
        raise ValueError('Unsupported request fields: ' + ','.join(sorted(set(payload) - allowed)))
    extra = payload.get('chat_template_kwargs', {})
    if extra not in ({}, {'enable_thinking': False}):
        raise ValueError('Unsupported chat template options')
    messages = payload.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('Nonempty messages required')
    for message in messages:
        if not isinstance(message, dict) or set(message) != {'role', 'content'}:
            raise ValueError('Only role and content message fields supported')
        if message['role'] not in {'system', 'user', 'assistant'} or not isinstance(message['content'], str):
            raise ValueError('Expected text-only standard chat roles')
    cap = payload.get('max_tokens')
    if not isinstance(cap, int) or isinstance(cap, bool) or not 1 <= cap <= 2048:
        raise ValueError('max_tokens must be integer in [1,2048]')
    return messages, cap


def count_output(tokens, eos_ids, pad_id):
    for index, token in enumerate(tokens):
        if token in eos_ids:
            trailing = tokens[index + 1:]
            if any(value != pad_id for value in trailing):
                raise ValueError('Non-padding tokens after EOS')
            return tokens[:index + 1], 'stop'
    return tokens, 'length'


def chat_token_ids(tokenizer, messages):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        return_dict=False)
    if not isinstance(ids, list) or not ids or any(type(value) is not int for value in ids):
        raise TypeError('Chat template must return a nonempty one-dimensional integer token list')
    return ids


def worker(gpu, args, manifest, tasks, results):
    try:
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        assert runtime_versions() == manifest['runtime'], 'Runtime differs from frozen identity'
        torch.set_num_threads(2)
        torch.cuda.set_device(gpu)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, padding_side='left')
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True,
            device_map={'': 'cuda:' + str(gpu)}).eval()
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        results.put({'event': 'ready', 'gpu': gpu, 'torch': torch.__version__,
                     'transformers': transformers.__version__, 'eos_token_ids': sorted(eos_ids),
                     'pad_token_id': pad_id, 'chat_template_sha256': digest(tokenizer.chat_template)})
        pending = []
        while True:
            first = pending.pop(0) if pending else tasks.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + args.batch_wait_ms / 1000
            while len(batch) < args.batch_size:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    break
                try:
                    item = tasks.get(timeout=wait)
                except queue.Empty:
                    break
                if item is None:
                    tasks.put(None)
                    break
                if item['cap'] == first['cap']:
                    batch.append(item)
                else:
                    pending.append(item)
            encoded, accepted = [], []
            for item in batch:
                ids = chat_token_ids(tokenizer, item['messages'])
                if len(ids) + item['cap'] > manifest['context_limit']:
                    results.put({'id': item['id'], 'error': 'context_length_exceeded', 'status': 422,
                                 'prompt_tokens': len(ids)})
                    continue
                encoded.append(ids)
                accepted.append(item)
            if not accepted:
                continue
            width = max(map(len, encoded))
            input_ids = [[pad_id] * (width - len(ids)) + ids for ids in encoded]
            masks = [[0] * (width - len(ids)) + [1] * len(ids) for ids in encoded]
            inputs = dict(input_ids=torch.tensor(input_ids, dtype=torch.long, device='cuda:' + str(gpu)),
                          attention_mask=torch.tensor(masks, dtype=torch.long, device='cuda:' + str(gpu)))
            started = time.monotonic()
            batch_id = uuid.uuid4().hex
            try:
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=first['cap'], do_sample=False,
                        temperature=None, top_p=None, top_k=None, num_beams=1, use_cache=True,
                        repetition_penalty=1.0, pad_token_id=pad_id, eos_token_id=sorted(eos_ids))
                suffixes = generated[:, width:].detach().cpu().tolist()
                elapsed = time.monotonic() - started
                for item, ids, suffix in zip(accepted, encoded, suffixes):
                    output, finish = count_output(suffix, eos_ids, pad_id)
                    body = dict(id='chatcmpl-local-' + item['id'], object='chat.completion',
                        created=int(time.time()), model=MODEL, system_fingerprint=manifest['system_fingerprint'],
                        choices=[dict(index=0, message=dict(role='assistant', content=tokenizer.decode(output, skip_special_tokens=True)),
                                      finish_reason=finish)],
                        usage=dict(prompt_tokens=len(ids), completion_tokens=len(output), total_tokens=len(ids) + len(output),
                                   prompt_tokens_details=dict(cached_tokens=0), completion_tokens_details=dict(reasoning_tokens=0)),
                        local_runtime=dict(gpu=gpu, batch_id=batch_id, batch_size=len(accepted), elapsed_seconds=elapsed,
                                           input_ids_sha256=digest(ids), output_token_ids=output,
                                           token_source='tokenizer_actual', eos_included=finish == 'stop'))
                    results.put({'id': item['id'], 'body': body, 'status': 200})
            except Exception as exc:
                for item in accepted:
                    results.put({'id': item['id'], 'error': type(exc).__name__ + ': ' + str(exc), 'status': 500})
                # Runtime errors invalidate this server epoch; do not silently retry.
                raise
    except BaseException:
        results.put({'event': 'fatal', 'gpu': gpu, 'traceback': traceback.format_exc()})
        raise


def serve(args):
    manifest = json.loads(Path(args.manifest).read_text())
    # Verify every model/tokenizer byte before serving, never trust a stale marker.
    assert make_manifest(args.model_path, args.manifest) == manifest
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    context = mp.get_context('spawn')
    tasks, results = context.Queue(), context.Queue()
    processes = [context.Process(target=worker, args=(gpu, args, manifest, tasks, results), daemon=True)
                 for gpu in args.gpus]
    for process in processes:
        process.start()
    pending, lock, ready, errors = {}, threading.Lock(), [], []
    receipt_lock, batches = threading.Lock(), set()

    def receipt(name, row):
        with receipt_lock:
            with (root / name).open('a') as handle:
                handle.write(json.dumps(dict(timestamp_unix=time.time(), **row), ensure_ascii=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())

    def unhealthy():
        return bool(errors) or any(not process.is_alive() for process in processes)

    def fail_waiters(reason):
        with lock:
            for future in pending.values():
                if not future.done():
                    future.set_result({'status': 503, 'error': reason})
            pending.clear()

    def collect():
        while True:
            value = results.get()
            if value.get('event') == 'ready':
                ready.append(value)
                write(root / 'loading.json', {'workers_ready': ready, 'expected_workers': len(processes)})
            elif value.get('event') == 'fatal':
                errors.append(value)
                write(root / 'FAILED.json', value)
                receipt('requests.jsonl', {'event': 'worker_failed', 'gpu': value['gpu']})
                fail_waiters('worker_failed')
            else:
                body = value.get('body', {})
                runtime = body.get('local_runtime', {})
                receipt('requests.jsonl', dict(event='request_terminal', request_id=value['id'],
                    status=value['status'], usage=body.get('usage'), error=value.get('error'),
                    system_fingerprint=body.get('system_fingerprint'),
                    batch_id=runtime.get('batch_id'), elapsed_seconds=runtime.get('elapsed_seconds')))
                batch_id = runtime.get('batch_id')
                if batch_id and batch_id not in batches:
                    batches.add(batch_id)
                    receipt('batches.jsonl', dict(event='batch_completed', batch_id=batch_id,
                        gpu=runtime['gpu'], batch_size=runtime['batch_size'],
                        elapsed_seconds=runtime['elapsed_seconds']))
                with lock:
                    future = pending.pop(value['id'], None)
                if future is not None and not future.done():
                    future.set_result(value)

    threading.Thread(target=collect, daemon=True).start()

    def watch_workers():
        while True:
            dead = [p.pid for p in processes if not p.is_alive()]
            if dead:
                state = {'event': 'worker_exited', 'pids': dead}
                errors.append(state)
                receipt('requests.jsonl', state)
                write(root / 'FAILED.json', state)
                fail_waiters('worker_exited')
                return
            time.sleep(1)

    threading.Thread(target=watch_workers, daemon=True).start()
    deadline = time.monotonic() + 900
    while len(ready) < len(processes):
        if errors or time.monotonic() > deadline or any(not p.is_alive() for p in processes):
            raise RuntimeError('A local worker did not load; inspect loading/FAILED/log')
        time.sleep(0.25)
    versions = {(v['torch'], v['transformers'], v['chat_template_sha256']) for v in ready}
    assert len(versions) == 1
    assert ready[0]['chat_template_sha256'] == manifest['chat_template_sha256']
    state = dict(schema=SCHEMA, model=MODEL, system_fingerprint=manifest['system_fingerprint'],
                 source_path=manifest['source_path'],
                 provider_identity=dict(model=MODEL, system_fingerprint=manifest['system_fingerprint']),
                 model_path=args.model_path,
                 model_manifest_sha256=sha_file(args.manifest), source_sha256=sha_file(__file__),
                 pid=os.getpid(), workers=ready, batch_size=args.batch_size, batch_wait_ms=args.batch_wait_ms,
                 host=args.host, port=args.port, started_unix=time.time(), token_accounting=manifest['token_accounting'])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *values):
            pass  # No history content, authorization headers or credentials in logs.

        def respond(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            try:
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path in ('/health', '/v1/health'):
                failed = unhealthy()
                self.respond(503 if failed else 200, dict(state, status='failed' if failed else 'ready'))
            elif self.path == '/v1/models':
                self.respond(200, {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'local'}]})
            else:
                self.respond(404, {'error': 'unknown_path'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                return self.respond(404, {'error': 'unknown_path'})
            if unhealthy():
                return self.respond(503, {'error': 'worker_failed'})
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 4 * 1024 * 1024:
                    raise ValueError('Invalid payload size')
                payload = json.loads(self.rfile.read(length))
                messages, cap = validate_payload(payload)
            except (ValueError, TypeError) as exc:
                return self.respond(400, {'error': str(exc)})
            request_id, future = uuid.uuid4().hex, Future()
            with lock:
                pending[request_id] = future
            receipt('requests.jsonl', dict(event='request_started', request_id=request_id,
                payload_sha256=digest(payload), max_tokens=cap))
            tasks.put({'id': request_id, 'messages': messages, 'cap': cap})
            try:
                result = future.result(timeout=1800)
            except TimeoutError:
                with lock:
                    pending.pop(request_id, None)
                receipt('requests.jsonl', dict(event='request_timeout_outcome_unknown', request_id=request_id))
                return self.respond(504, {'error': 'local_generation_timeout'})
            self.respond(result['status'], result.get('body', {'error': result.get('error')}))

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    write(root / 'ready.json', state)
    print(json.dumps({'event': 'ready', **state}), flush=True)
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-only', action='store_true')
    parser.add_argument('--previous-manifest')
    parser.add_argument('--output')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0])
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--batch-wait-ms', type=int, default=50)
    args = parser.parse_args()
    if args.manifest_only:
        print(json.dumps(make_manifest(args.model_path, args.manifest, args.previous_manifest), indent=2))
    else:
        if args.host != '0.0.0.0' and not ipaddress.ip_address(args.host).is_private:
            parser.error('Server binds only private/loopback addresses')
        if not args.output:
            parser.error('--output required for serving')
        serve(args)


if __name__ == '__main__':
    main()

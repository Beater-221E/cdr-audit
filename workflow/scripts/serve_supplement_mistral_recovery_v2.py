#!/usr/bin/env python3
"""Dedicated Mistral service using the existing audited HTTP response schema."""
import hashlib
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_boundary_supplement_v1'
MODEL = 'Mistral-7B-Instruct-v0.3'


def main():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_memory_boundary_supplement_v1 import verify_freeze, payload_for
    import run_cross_domain_memory_use as original
    verify_freeze()
    torch.set_num_threads(2)
    output = RUN / 'p1_reader_replication/recovery_v2/execution/p1_reader_replication/server'
    output.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / 'data/models/Mistral-7B-Instruct-v0.3-pinned'
    download = json.loads((RUN / 'MODEL_DOWNLOAD.json').read_text())
    source = json.loads((RUN / 'MODEL_SOURCE.json').read_text())
    if download['revision'] != source['sha']:
        raise ValueError('Download revision mismatch')
    for name, meta in download['files'].items():
        if (model_path / name).stat().st_size != meta['bytes']:
            raise ValueError('Downloaded file size changed: ' + name)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    rows = original.prepare_rows(ROOT / 'runs/cross_domain_memory_use_v1/prepared/confirmation.json')
    max_prompt = 0
    for row in rows:
        writer = json.loads((ROOT / 'runs/cross_domain_memory_use_v1/reader/confirmation/writers' / (row['episode_key'] + '.json')).read_text())
        for evidence in (None, row['source_text'], writer['summary']):
            payload = payload_for(row, evidence, 'p1_reader_replication', MODEL)
            ids = tokenizer.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)
            if not isinstance(ids, list) or any(type(x) is not int for x in ids):
                raise TypeError('Expected flat chat-template token IDs')
            max_prompt = max(max_prompt, len(ids))
    context = json.loads((model_path / 'config.json').read_text())['max_position_embeddings']
    if max_prompt + 256 > context:
        raise ValueError('Context overflow: no automatic truncation permitted')
    original.frozen_json(output / 'TOKEN_AUDIT.json', {'requests': 2520, 'max_prompt_tokens': max_prompt,
                         'output_budget': 256, 'model_context': context, 'truncated_tokens': 0,
                         'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()})
    # Use only spare memory; never terminate another process to obtain a GPU.
    deadline = time.monotonic() + 300
    while True:
        free = {gpu: torch.cuda.mem_get_info(gpu)[0] for gpu in (1, 2)}
        total = {gpu: torch.cuda.mem_get_info(gpu)[1] for gpu in (1, 2)}
        required = {gpu: int(0.24 * total[gpu]) + 512 * 1024**2 for gpu in (1, 2)}
        if all(free[gpu] >= required[gpu] for gpu in (1, 2)):
            original.frozen_json(output / 'RECOVERY_MEMORY_ADMISSION.json', {
                'free_bytes': free, 'total_bytes': total, 'required_free_bytes': required,
                'allocator_fraction_unchanged': 0.24, 'additional_reserve_bytes': 512 * 1024**2,
                'caveat': 'Allocator cap does not reserve memory or cover all CUDA allocations.',
                'recovery_freeze_sha256': hashlib.sha256((RUN / 'p1_reader_replication/recovery_v2/RECOVERY_FREEZE.json').read_bytes()).hexdigest()})
            break
        print(json.dumps({'event': 'waiting_for_spare_memory', 'free_bytes': free}), flush=True)
        if time.monotonic() > deadline:
            raise TimeoutError('Insufficient spare GPU memory after five-minute recovery admission wait')
        time.sleep(30)
    for gpu in (1, 2):
        torch.cuda.set_per_process_memory_fraction(0.24, gpu)
    device_map = {'model.embed_tokens': 1, 'model.norm': 2, 'lm_head': 2}
    for layer in range(32):
        device_map[f'model.layers.{layer}'] = 1 if layer < 16 else 2
    from cuda_host_bridge_v1 import install as install_host_bridge
    bridge = install_host_bridge(torch)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device_map).eval()
    original.frozen_json(output / 'RECOVERY_LOADED_MEMORY.json', {str(g): {
        'allocated_bytes': torch.cuda.memory_allocated(g), 'reserved_bytes': torch.cuda.memory_reserved(g),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(g), 'free_bytes': torch.cuda.mem_get_info(g)[0]} for g in (1, 2)})
    torch.cuda.set_device(1)
    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    spec = importlib.util.spec_from_file_location('supplement_http_helpers', ROOT / 'integrations/interecagent/serve_local.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.MODEL = MODEL
    manifest = {'schema': 'memory-boundary-mistral-server-v1', 'model': MODEL,
        'revision': source['sha'], 'model_path': str(model_path),
        'reference_manifest_sha256': hashlib.sha256((RUN / 'MODEL_SOURCE.json').read_bytes()).hexdigest(),
        'server_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'chat_template_sha256': hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        'runtime': {'torch': torch.__version__, 'transformers': transformers.__version__},
        'dtype': 'bfloat16', 'attention': 'sdpa', 'device_map': device_map,
        'quantization': None, 'input_truncation': False, 'max_tokens': 256,
        'inter_gpu_transport': 'blocking_cpu_staging',
        'host_bridge_sha256': hashlib.sha256((ROOT / 'scripts/cuda_host_bridge_v1.py').read_bytes()).hexdigest(),
        'copy_validation_sha256': hashlib.sha256((RUN / 'p1_reader_replication/recovery_v2/EXTENDED_COPY_VALIDATION.json').read_bytes()).hexdigest(),
        'sampling': 'greedy; num_beams=1; repetition_penalty=1.0; no top-k/top-p sampling',
        'source_weights_verified_by_downloader': True, 'created_unix': time.time()}
    original.frozen_json(output / 'manifest.json', manifest)
    lock = threading.Lock()

    def generate(payload):
        messages, cap, temperature, stops, seed, top_p = helper.validate(payload)
        if cap != 256 or temperature != 0 or stops:
            raise ValueError('Only frozen supplement generation is permitted')
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if len(ids) + cap > context:
            raise ValueError('Context overflow')
        tensor = torch.tensor([ids], dtype=torch.long, device='cuda:1')
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            seq = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                max_new_tokens=cap, do_sample=False, num_beams=1, repetition_penalty=1.0,
                eos_token_id=eos_ids, pad_token_id=pad, use_cache=True,
                temperature=None, top_p=None, top_k=None)[0]
        bridge_snapshot = {'counts': dict(bridge['counts']), 'prompt_tokens': len(ids),
                           'output_budget': cap, 'updated_unix': time.time()}
        original.atomic_json(output / 'HOST_BRIDGE_STATUS.json', bridge_snapshot)
        if not (output / 'HOST_BRIDGE_FIRST_REQUEST.json').exists():
            original.frozen_json(output / 'HOST_BRIDGE_FIRST_REQUEST.json', bridge_snapshot)
        if not (output / 'RECOVERY_FIRST_REQUEST_MEMORY.json').exists():
            original.frozen_json(output / 'RECOVERY_FIRST_REQUEST_MEMORY.json', {str(g): {
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(g),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(g),
                'prompt_tokens': len(ids), 'output_budget': cap} for g in (1, 2)})
        generated = seq[len(ids):].tolist()
        content = tokenizer.decode(generated, skip_special_tokens=True)
        reason = 'stop' if generated and generated[-1] in eos_ids else 'length'
        usage = {'prompt_tokens': len(ids), 'completion_tokens': len(generated), 'total_tokens': len(ids) + len(generated)}
        audit = {'requested': payload, 'effective': {'temperature': 0, 'seed': seed, 'max_tokens': cap},
                 'raw_generated_text': content, 'returned_content': content, 'generated_token_ids': generated,
                 'finish_reason': reason, 'usage': usage,
                 'host_bridge_counts': dict(bridge['counts'])}
        return content, reason, usage, audit

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ('/health', '/v1/health'):
                self.send_json(200, {'status': 'ready', 'model': MODEL, 'manifest': manifest})
            elif self.path == '/v1/models':
                self.send_json(200, {'data': [{'id': MODEL}]})
            else:
                self.send_json(404, {'error': 'not_found'})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.send_json(404, {'error': 'not_found'})
                return
            request_id = 'chatcmpl-' + uuid.uuid4().hex
            started = time.time()
            with lock:
                def read_payload():
                    n = int(self.headers.get('Content-Length', '0'))
                    if not 0 < n <= 2_000_000:
                        raise ValueError('Invalid payload size')
                    return json.loads(self.rfile.read(n))
                helper.complete_and_deliver(read_payload, generate, self.send_json,
                    output, request_id, started, self.headers)

    print(json.dumps({'event': 'ready', 'model': MODEL, 'port': 18110}), flush=True)
    ThreadingHTTPServer(('127.0.0.1', 18110), Handler).serve_forever()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Single-GPU local chat service for the unmodified InteRecAgent LLM client.

Separate from the frozen v4 server. Sampling and string stop are implemented,
not discarded. Every physical request and actual generated token is logged.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import ipaddress
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid

MODEL = "Qwen2.5-7B-Instruct"


def validate(payload):
    allowed = {"model", "messages", "temperature", "max_tokens", "stop", "stream", "seed", "top_p"}
    if not isinstance(payload, dict) or set(payload) - allowed:
        raise ValueError("Unsupported request fields")
    if payload.get("model") != MODEL or payload.get("stream", False):
        raise ValueError("Expected supported model and nonstreaming request")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Nonempty messages required")
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] not in {"system", "user", "assistant"} or not isinstance(message["content"], str):
            raise ValueError("Only standard text chat messages supported")
    cap = payload.get("max_tokens", 512)
    if type(cap) is not int or not 1 <= cap <= 4096:
        raise ValueError("max_tokens must be in [1,4096]")
    temp = payload.get("temperature", 1.0)
    top_p = payload.get("top_p", 1.0)
    if type(temp) not in {int, float} or not math.isfinite(temp) or not 0 <= temp <= 2:
        raise ValueError("temperature must be in [0,2]")
    if type(top_p) not in {int, float} or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0,1]")
    stop = payload.get("stop")
    if stop is None:
        stop = []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or len(stop) > 4 or any(not isinstance(s, str) or not s for s in stop):
        raise ValueError("stop must be up to four nonempty strings")
    seed = payload.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32 bit integer")
    return messages, cap, float(temp), stop, seed, float(top_p)


def split_stop(text, stops):
    found = [(text.find(s), i, s) for i, s in enumerate(stops) if s in text]
    if not found:
        return text, None
    offset, _, stop = min(found)
    return text[:offset], stop


def append_audit(output, row):
    with (Path(output) / "requests.jsonl").open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def complete_and_deliver(read_payload, generate, send_json, output, request_id,
                         started, headers):
    """Write one physical-request row, then independently audit HTTP delivery.

    A disconnected client does not undo generation or create a second physical
    request. The retained usage remains authoritative even if delivery fails.
    This helper has no GPU dependencies and accepts the real handler operations.
    """
    identity = {
        "request_id": request_id,
        "client_run_id": headers.get("X-Experiment-Run"),
        "client_call_id": headers.get("X-Experiment-Client-Call"),
    }
    payload = None
    try:
        payload = read_payload()
        content, reason, usage, audit = generate(payload)
        response = {"id": request_id, "object": "chat.completion", "created": int(started),
                    "model": MODEL, "choices": [{"index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": reason}], "usage": usage}
        status = 200
        audit.update(status="ok")
    except Exception as exc:
        audit = {"status": "error", "requested": payload,
                 "error_type": type(exc).__name__, "error": str(exc), "usage": None,
                 "usage_note": "No token usage inferred for failed generation"}
        status = 400 if isinstance(exc, (ValueError, TypeError)) else 500
        response = {"error": {"message": str(exc), "type": type(exc).__name__, "code": "local_error"}}
    audit.update(identity, record_type="physical_completion", started_unix=started,
                 elapsed_seconds=time.time() - started)
    append_audit(output, audit)
    try:
        send_json(status, response)
    except OSError as exc:
        append_audit(output, {**identity, "record_type": "delivery",
                     "event": "response_delivery_failed", "error_type": type(exc).__name__,
                     "error": str(exc), "http_status": status,
                     "usage_accounting": "No additional generation; usage retained in the physical_completion row"})
        return status, False
    return status, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18090)
    args = parser.parse_args()
    if args.host != "0.0.0.0" and not ipaddress.ip_address(args.host).is_private:
        raise ValueError("Only loopback/private-network binding allowed")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    torch.set_num_threads(2)
    torch.cuda.set_device(args.gpu)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads(Path(args.reference_manifest).read_text())
    for name, meta in reference["files"].items():
        if (Path(args.model_path) / name).stat().st_size != meta["bytes"]:
            raise ValueError("Model file differs in size from frozen reference: " + name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True,
        device_map={"": "cuda:" + str(args.gpu)}).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = eos if isinstance(eos, list) else [eos]
    manifest = {
        "schema": "interecagent-local-qwen-chat-v1", "model": MODEL,
        "model_path": args.model_path, "gpu": args.gpu, "port": args.port,
        "reference_model_manifest": args.reference_manifest,
        "reference_manifest_sha256": hashlib.sha256(Path(args.reference_manifest).read_bytes()).hexdigest(),
        "weight_verification": "Previously recorded weight hashes; file sizes rechecked, not rehashed at this launch",
        "server_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__},
        "sampling": "temperature=0 greedy; >0 sampling at requested temperature/top_p, top_k=0",
        "seed": "Per-request seed; default 0, reset before each generation",
        "stop": "Checks decoded generated suffix each token; generation stops on first observed match; API content excludes matched string",
        "token_accounting": "Prompt actual chat-template IDs; completion ALL generated IDs including stop-string and EOS IDs, before response trimming",
        "created_unix": time.time(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lock = threading.Lock()

    class StopOnText(StoppingCriteria):
        def __init__(self, prefix, stops):
            self.prefix, self.stops, self.match = prefix, stops, None

        def __call__(self, input_ids, scores, **kwargs):
            decoded = tokenizer.decode(input_ids[0, self.prefix:], skip_special_tokens=True)
            _, self.match = split_stop(decoded, self.stops)
            return torch.tensor([self.match is not None], device=input_ids.device)

    def generate(payload):
        messages, cap, temperature, stops, seed, top_p = validate(payload)
        prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if not isinstance(prompt_ids, list) or not prompt_ids or any(type(i) is not int for i in prompt_ids):
            raise TypeError("Expected a one-dimensional integer token list from the chat template")
        if len(prompt_ids) + cap > min(model.config.max_position_embeddings, 32768):
            raise ValueError("Context overflow; no automatic truncation")
        tensor = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        stop_on_text = StopOnText(len(prompt_ids), stops)
        kwargs = dict(max_new_tokens=cap, do_sample=temperature > 0, num_beams=1,
            repetition_penalty=1.0, eos_token_id=eos_ids, pad_token_id=tokenizer.pad_token_id,
            use_cache=True, stopping_criteria=StoppingCriteriaList([stop_on_text]))
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
        else:
            kwargs.update(temperature=None, top_p=None, top_k=None)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            sequence = model.generate(input_ids=tensor, attention_mask=torch.ones_like(tensor), **kwargs)[0]
        generated_ids = sequence[len(prompt_ids):].tolist()
        raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        content, matched_stop = split_stop(raw, stops)
        reason = "stop" if matched_stop or (generated_ids and generated_ids[-1] in eos_ids) else "length"
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(generated_ids),
                 "total_tokens": len(prompt_ids) + len(generated_ids)}
        audit = {"requested": payload, "effective": {"temperature": temperature,
            "do_sample": temperature > 0, "top_p": top_p if temperature > 0 else None,
            "top_k": 0 if temperature > 0 else None, "seed": seed, "stop": stops,
            "max_tokens": cap}, "raw_generated_text": raw, "generated_token_ids": generated_ids,
            "returned_content": content, "matched_stop": matched_stop, "finish_reason": reason, "usage": usage}
        return content, reason, usage, audit

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *values):
            return

        def send_json(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in {"/health", "/v1/health"}:
                self.send_json(200, {"status": "ready", "model": MODEL, "manifest": manifest})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]})
            else:
                self.send_json(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_json(404, {"error": "not_found"}); return
            request_id = "chatcmpl-" + uuid.uuid4().hex
            started = time.time()
            with lock:
                def read_payload():
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 2_000_000:
                        raise ValueError("Invalid payload size")
                    return json.loads(self.rfile.read(size))
                complete_and_deliver(read_payload, generate, self.send_json, output,
                                     request_id, started, self.headers)

    print(json.dumps({"event": "ready", "host": args.host, "port": args.port, "gpu": args.gpu}), flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

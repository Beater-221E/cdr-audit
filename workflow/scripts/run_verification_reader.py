#!/usr/bin/env python3
"""Frozen-case local reader with append-only progress and auditable resume.

The optional template overlay changes only a copied tokenizer configuration;
weights and the original tokenizer files remain unchanged. The Vicuna single
turn template implements FastChat vicuna_v1.1 with the experiment's supplied
system message, and explicit BOS because LocalLLM does not add special tokens.
"""
from __future__ import annotations
import argparse
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.vendor'))
from personal_rec.constrained import UniqueRankingGrammar
from personal_rec.metrics import ranking_metrics
from personal_rec.run import digest

PROTOCOL = "verification-reader-v5"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path):
    """Recover only an incomplete final write; never silently ignore bad rows."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        boundary = data.rfind(b"\n") + 1
        tail = data[boundary:]
        backup = path.with_name(path.name + ".incomplete." + hashlib.sha256(tail).hexdigest()[:12])
        if not backup.exists():
            backup.write_bytes(tail)
        with path.open("r+b") as stream:
            stream.truncate(boundary)
        data = data[:boundary]
    return [json.loads(line) for line in data.splitlines() if line]


def identity(model):
    return {key: value for key, value in model.items() if key != "device"}


def generate_batch(llm, records, batch_id):
    """Left padding is computational only; bill original unpadded prompts."""
    torch = llm.torch
    pad_id = llm.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = llm.tokenizer.eos_token_id
    padded_length = max(record['input_tokens'] for record in records)
    input_ids, masks = [], []
    for record in records:
        ids = record['input_ids']
        padding = padded_length - len(ids)
        input_ids.append([pad_id] * padding + ids)
        masks.append([0] * padding + [1] * len(ids))
    inputs = {'input_ids': torch.tensor(input_ids, dtype=torch.long, device=llm.device),
              'attention_mask': torch.tensor(masks, dtype=torch.long, device=llm.device)}
    eos_ids = {record['grammar'].eos_token_id for record in records}
    assert len(eos_ids) == 1
    eos_id = eos_ids.pop()

    def constraint(batch_index, sequence):
        grammar = records[batch_index]['grammar']
        generated = sequence[padded_length:].tolist()
        # Transformers continues invoking constraints for finished rows while
        # peers finish; their suffix can contain only the generation pad token.
        if eos_id in generated:
            stop = generated.index(eos_id)
            grammar.validate(generated[:stop + 1])
            assert all(token == pad_id for token in generated[stop + 1:])
            return [pad_id]
        return grammar._walk(generated)[0]

    if llm.device.type == 'cuda':
        torch.cuda.synchronize(llm.device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = llm.model.generate(**inputs,
            max_new_tokens=max(record['grammar'].max_new_tokens for record in records),
            do_sample=False, num_beams=1, pad_token_id=pad_id, eos_token_id=eos_id,
            use_cache=True, repetition_penalty=1.0, prefix_allowed_tokens_fn=constraint)
    if llm.device.type == 'cuda':
        torch.cuda.synchronize(llm.device)
    elapsed = time.perf_counter() - started
    calls = []
    for index, record in enumerate(records):
        token_ids = generated[index, padded_length:].detach().cpu().tolist()
        if eos_id not in token_ids:
            raise ValueError('Batch output did not finish with EOS')
        stop = token_ids.index(eos_id)
        assert all(token == pad_id for token in token_ids[stop + 1:])
        token_ids = token_ids[:stop + 1]
        grammar = record['grammar']
        grammar.validate(token_ids)
        calls.append({'call_id': record['call_id'],
            'text': llm.tokenizer.decode(token_ids, skip_special_tokens=True),
            'prompt': record['prompt'], 'prompt_sha256': record['prompt_sha256'],
            'input_tokens': record['input_tokens'], 'output_tokens': len(token_ids),
            'output_token_ids': token_ids, 'token_source': 'tokenizer_actual', 'stage': 'query',
            'elapsed_seconds': elapsed / len(records), 'batch_elapsed_seconds': elapsed,
            'batch_id': batch_id, 'batch_index': index, 'batch_size': len(records),
            'padded_input_tokens': padded_length, 'max_new_tokens': grammar.max_new_tokens,
            'grammar_version': grammar.version, 'grammar': grammar.metadata(),
            'allowed_aliases': record['case']['allowed_aliases'],
            'model_identity': identity(llm.identity), 'physical_device': str(llm.device)})
    return calls


def prefetch_cases(selected, llm, canonical, args, output, completed):
    cache = output / 'call_cache'
    batch_cache = output / 'batch_cache'
    batch_cache.mkdir(exist_ok=True)
    for start in range(0, len(selected), args.batch_size):
        chunk = selected[start:start + args.batch_size]
        keys = [(c['request_id'], c['method']) for c in chunk]
        if all(key in completed for key in keys):
            for c, key in zip(chunk, keys):
                yield c, completed[key]['call_id'], True
            continue
        records = []
        for c in chunk:
            prompt = llm._render(c['messages'])
            ids = llm.tokenizer.encode(prompt, add_special_tokens=False)
            grammar = UniqueRankingGrammar(llm.tokenizer, c['allowed_aliases'], 10)
            if len(ids) + grammar.max_new_tokens > min(args.budget, llm.context_limit):
                raise ValueError(('Budget/context infeasible', c['request_id'], c['method'], len(ids)))
            records.append({'case': c, 'prompt': prompt, 'input_ids': ids, 'input_tokens': len(ids), 'grammar': grammar, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
        batch_id = digest([PROTOCOL, canonical, args.batch_size, [(r['prompt'], r['grammar'].metadata()) for r in records]])
        for index, r in enumerate(records):
            r['call_id'] = digest([PROTOCOL, batch_id, index, r['prompt_sha256']])
        batch_path = batch_cache / (batch_id + '.json')
        hit = batch_path.exists()
        if hit:
            batch = read(batch_path)
            assert batch['batch_id'] == batch_id
            calls = batch['calls']
        else:
            if any(key in completed for key in keys):
                raise ValueError('Partial result batch is missing atomic batch cache')
            calls = generate_batch(llm, records, batch_id)
            atomic(batch_path, {'batch_id': batch_id, 'calls': calls})
        assert len(calls) == len(records)
        for r, call in zip(records, calls):
            assert call['call_id'] == r['call_id'] and call['prompt'] == r['prompt']
            assert call['input_tokens'] == r['input_tokens'] and call['model_identity'] == canonical
            path = cache / (call['call_id'] + '.json')
            if path.exists():
                assert read(path) == call, 'Batch and individual cache disagree'
            else:
                atomic(path, call)
            yield r['case'], call['call_id'], hit


def template_overlay(source, output, template_file):
    """Use relative symlinks so login-node and pod mount aliases both work."""
    source = Path(source).resolve(strict=True)
    if template_file is None:
        return source, None
    template_file = Path(template_file).resolve(strict=True)
    template = template_file.read_text()
    original = read(source / "tokenizer_config.json")
    adapted = dict(original, chat_template=template)
    target = Path(output) / "model_template_overlay"
    target.mkdir(exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.name == "tokenizer_config.json":
            continue
        link = target / entry.name
        relative = os.path.relpath(entry, target)
        if link.is_symlink():
            if os.readlink(link) != relative:
                raise ValueError("Changed template-overlay source: " + str(link))
        elif link.exists():
            raise ValueError("Unexpected file in model overlay: " + str(link))
        else:
            link.symlink_to(relative, target_is_directory=entry.is_dir())
    config_path = target / "tokenizer_config.json"
    if config_path.exists() and read(config_path) != adapted:
        raise ValueError("Refusing changed template overlay")
    if not config_path.exists():
        atomic(config_path, adapted)
    return target, {"source_model": str(source), "template_file": str(template_file),
                    "template_sha256": sha(template_file),
                    "original_tokenizer_config_sha256": sha(source / "tokenizer_config.json"),
                    "adapted_tokenizer_config_sha256": sha(config_path)}


def smoke(args, model_path, adapter):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError("Tokenizer lacks an explicit chat template")
    aliases = [f"C{i:02d}" for i in range(1, 21)]
    grammar = UniqueRankingGrammar(tokenizer, aliases, 10)
    tokens = list(grammar.first[aliases[0]])
    for alias in aliases[1:10]:
        tokens.extend(grammar.rest[alias])
    tokens.extend(grammar.closing)
    assert grammar.validate(tokens) == aliases[:10]
    assert json.loads(tokenizer.decode(tokens, skip_special_tokens=True)) == aliases[:10]
    messages = [{"role": "system", "content": "Rank candidates."},
                {"role": "user", "content": "Return 10 IDs."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer.encode(prompt, add_special_tokens=False)
    if args.chat_template_file and Path(args.chat_template_file).name == "vicuna_single_turn.jinja":
        assert prompt == tokenizer.bos_token + " Rank candidates. USER: Return 10 IDs. ASSISTANT:"
        expected = tokenizer.encode("Rank candidates. USER: Return 10 IDs. ASSISTANT:", add_special_tokens=True)
        assert encoded == expected, "Explicit BOS differs from standard tokenizer special tokens"
    result = {"protocol": PROTOCOL, "tokenizer_class": type(tokenizer).__name__,
              "adapter": adapter, "grammar": grammar.metadata(), "output_tokens": len(tokens),
              "sample_prompt": prompt, "sample_prompt_tokens": len(encoded),
              "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
              "complete_json_roundtrip": True, "model_loaded": False}
    atomic(Path(args.output) / "tokenizer_smoke.json", result)
    print(json.dumps(result), flush=True)


def run(args):
    import torch
    from personal_rec.llm import LocalLLM
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "process.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    model_path, adapter = template_overlay(args.model_path, output, args.chat_template_file)
    if args.tokenizer_only:
        smoke(args, model_path, adapter)
        return
    if not args.prepared:
        raise ValueError("--prepared is required for inference")
    cases = read(Path(args.prepared) / "cases.json")
    selected = [case for case in cases if case["request_index"] % args.shards == args.shard
                and (args.limit_requests is None or case["request_index"] < args.limit_requests)
                and (not args.methods or case["method"] in args.methods)]
    keys = [(case["request_id"], case["method"]) for case in selected]
    if not selected or len(keys) != len(set(keys)):
        raise ValueError("Selected cases must be nonempty and uniquely keyed")
    llm = LocalLLM(model_path, args.device, seed=args.seed, dtype_name="bfloat16")
    # The overlay does not alter weights; use their source path in cache identity.
    llm.identity["model_path"] = str(Path(args.model_path).resolve(strict=True))
    canonical_config = llm.model.config.to_dict()
    canonical_config['_name_or_path'] = llm.identity['model_path']
    llm.identity['config_sha256'] = hashlib.sha256(json.dumps(canonical_config, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    llm.identity["reader_adapter"] = None if adapter is None else {
        key: value for key, value in adapter.items() if key not in ("source_model", "template_file")}
    canonical = identity(llm.identity)
    stable_args = {key: value for key, value in vars(args).items() if key not in ("device", "tokenizer_only")}
    config = {"protocol": PROTOCOL, "args": stable_args, "cases_sha256": digest(cases),
              "selected_cases_sha256": digest(selected), "selected_rows": len(selected),
              "model": canonical, "adapter": adapter,
              "code_sha256": {str(path.relative_to(ROOT)): sha(path) for path in
                              (Path(__file__), ROOT / "personal_rec/llm.py", ROOT / "personal_rec/constrained.py")},
              "packages": {name: importlib.metadata.version(name) for name in
                           ("torch", "transformers", "tokenizers", "numpy")}}
    config_path = output / "config.json"
    if config_path.exists() and read(config_path) != config:
        raise ValueError("Refusing changed resume configuration")
    if not config_path.exists():
        atomic(config_path, config)
    append(output / "executions.jsonl", {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "pid": os.getpid(), "physical_device": str(llm.device), "model": canonical})
    cache = output / "call_cache"
    cache.mkdir(exist_ok=True)
    completed = read_jsonl(output / "results.jsonl")
    completed_by_key = {(row["request_id"], row["method"]): row for row in completed}
    if len(completed_by_key) != len(completed) or not set(completed_by_key) <= set(keys):
        raise ValueError("Duplicate or foreign resume result rows")
    calls = read_jsonl(output / "calls.jsonl")
    ledger = {call["call_id"]: call for call in calls}
    if len(ledger) != len(calls):
        raise ValueError("Duplicate physical call ledger rows")
    for case, prefetched_call_id, prefetched_hit in prefetch_cases(selected, llm, canonical, args, output, completed_by_key):
        row_key = case["request_id"], case["method"]
        if row_key in completed_by_key:
            row = completed_by_key[row_key]
            if row["case_sha256"] != digest(case) or not (cache / (row["call_id"] + ".json")).exists():
                raise ValueError("Resume case/cache mismatch")
            continue
        prompt = llm._render(case["messages"])
        encoded = llm.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = int(encoded["input_ids"].shape[-1])
        grammar = UniqueRankingGrammar(llm.tokenizer, case["allowed_aliases"], 10)
        limit = grammar.max_new_tokens
        if length + limit > min(args.budget, llm.context_limit):
            raise ValueError(("Budget/context infeasible", case["request_id"], case["method"], length, limit))
        call_id = prefetched_call_id
        call_path = cache / (call_id + ".json")
        hit = call_path.exists()
        if hit:
            call = read(call_path)
            assert call["prompt"] == prompt and call["input_tokens"] == length
            assert call["model_identity"] == canonical
        else:
            inputs = {key: value.to(llm.device) for key, value in encoded.items()}
            if llm.device.type == "cuda":
                torch.cuda.synchronize(llm.device)
            started = time.perf_counter()
            with torch.inference_mode():
                generated = llm.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                    num_beams=1, pad_token_id=llm.tokenizer.pad_token_id if llm.tokenizer.pad_token_id is not None else grammar.eos_token_id,
                    eos_token_id=grammar.eos_token_id, use_cache=True, repetition_penalty=1.0,
                    prefix_allowed_tokens_fn=grammar.prefix_allowed_tokens_fn(length))
            if llm.device.type == "cuda":
                torch.cuda.synchronize(llm.device)
            elapsed = time.perf_counter() - started
            token_ids = generated[0, length:].detach().cpu().tolist()
            grammar.validate(token_ids)
            call = {"call_id": call_id, "text": llm.tokenizer.decode(token_ids, skip_special_tokens=True),
                    "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "input_tokens": length, "output_tokens": len(token_ids), "output_token_ids": token_ids,
                    "token_source": "tokenizer_actual", "stage": "query", "elapsed_seconds": elapsed,
                    "max_new_tokens": limit, "grammar_version": grammar.version,
                    "grammar": grammar.metadata(), "allowed_aliases": case["allowed_aliases"],
                    "model_identity": canonical, "physical_device": str(llm.device)}
            atomic(call_path, call)
        # Recover a cache write interrupted immediately before ledger append.
        if call_id not in ledger:
            append(output / "calls.jsonl", call)
            ledger[call_id] = call
        elif ledger[call_id] != call:
            raise ValueError("Cache and physical-call ledger differ")
        aliases = grammar.validate(call["output_token_ids"])
        assert aliases == json.loads(call["text"])
        ranking = [case["alias_to_item"][alias] for alias in aliases]
        row = {key: value for key, value in case.items() if key not in ("messages", "memory_text")}
        row.update(reader=args.reader, ranking=ranking, output_aliases=aliases, status="ok",
                   call_id=call_id, cache_hit=prefetched_hit, case_sha256=digest(case),
                   input_tokens=length, output_tokens=call["output_tokens"],
                   total_tokens=length + call["output_tokens"], elapsed_seconds=call["elapsed_seconds"],
                   physical_device=call["physical_device"], budget=args.budget,
                   prompt_sha256=call["prompt_sha256"], grammar_version=grammar.version,
                   **ranking_metrics(ranking, case["target_id"], 10))
        append(output / "results.jsonl", row)
        completed_by_key[row_key] = row
        if len(completed_by_key) % 25 == 0:
            print(json.dumps({"reader": args.reader, "shard": args.shard,
                              "rows": len(completed_by_key), "expected": len(selected),
                              "physical_calls": len(ledger)}), flush=True)
    rows = [completed_by_key[key] for key in keys]
    atomic(output / "results.json", rows)
    done = {"rows": len(rows), "users": len({row["user_id"] for row in rows}),
            "actual_calls": len(ledger), "actual_input_tokens": sum(call["input_tokens"] for call in ledger.values()),
            "actual_output_tokens": sum(call["output_tokens"] for call in ledger.values()),
            "logical_input_tokens": sum(row["input_tokens"] for row in rows),
            "logical_output_tokens": sum(row["output_tokens"] for row in rows),
            "physical_seconds": sum(call["elapsed_seconds"] for call in ledger.values()),
            "results_sha256": digest(rows), "selected_cases_sha256": digest(selected),
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(llm.device) if llm.device.type == 'cuda' else 0}
    atomic(output / "DONE.json", done)
    print(json.dumps(done), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--reader", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit-requests", type=int)
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--budget", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--chat-template-file")
    parser.add_argument("--tokenizer-only", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Require 0 <= shard < shards")
    if args.batch_size < 1:
        parser.error('Require batch-size >= 1')
    run(args)


if __name__ == "__main__":
    main()

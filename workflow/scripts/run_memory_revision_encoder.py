#!/usr/bin/env python3
"""Frozen ending-token adapter audit; never modifies the original experiment.

CPU preflight must precede the shared FREEZE. GPU stages require that freeze,
successful technical checks, and a separate cache identity. Confirmation emits
rankings only; effects remain deferred to the joint revision analysis.
"""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[1]
SCRIPT = "scripts/run_memory_revision_encoder.py"
END_ID = 151643
CHUNK = 384
BATCH = 8
TECH_BUDGET = 256
EXPECTED = {"documents": 33156, "chunks": 33856, "tokens": 2416882}


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value, immutable=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and immutable:
        if read(path) != value:
            raise RuntimeError("Immutable output differs: " + str(path))
        return
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def progress(out, **kwargs):
    data = {"updated_utc": now(), **kwargs}
    atomic_json(out / "progress.json", data, immutable=False)
    print(canonical(data), flush=True)


def append_receipt(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(canonical({"utc": now(), **value}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def episode_key(row):
    return digest({k: row[k] for k in ("user_id", "request_id")})


def load_inputs(old):
    texts, phases, records = {}, {}, {}
    paths = [old / "protocol.json", old / "EXECUTION_FREEZE.json",
             old / "embeddings/encoder_identity.json", REPO / "scripts/encode_cross_domain_memory_use.py"]
    original_freeze = read(old / "EXECUTION_FREEZE.json")
    if original_freeze["protocol_sha256"] != sha(old / "protocol.json"):
        raise RuntimeError("Original protocol no longer matches its historical freeze")
    if original_freeze["source_sha256"]["scripts/encode_cross_domain_memory_use.py"] != sha(paths[-1]):
        raise RuntimeError("Original encoder source no longer matches its historical freeze")
    for phase in ("development", "confirmation"):
        prepared = old / "prepared" / (phase + ".json")
        donor_path = old / "reader" / phase / "donors.json"
        writer_files = sorted((old / "reader" / phase / "writers").glob("*.json"))
        writers = {}
        for path in writer_files:
            writer = read(path)
            if writer["request_id"] in writers:
                raise RuntimeError("Duplicate writer request_id")
            writers[writer["request_id"]] = writer
        rows = read(prepared)
        donors = read(donor_path)
        by_key = {episode_key(row): row for row in rows}
        assert set(writers) == {row["request_id"] for row in rows}
        materials, phase_texts = {}, {}
        for row in rows:
            donor = donors[episode_key(row)]
            own = writers[row["request_id"]]["summary"]
            other = writers[by_key[donor["donor_episode_key"]]["request_id"]]["summary"]
            assert digest(own) == donor["own_summary_hash"]
            assert digest(other) == donor["donor_summary_hash"]
            material = {"F": row["source_text"], "M": own, "D": other}
            materials[row["request_id"]] = material
            for text in list(material.values()) + [c["text"] for c in row["candidates"]]:
                key = digest(text)
                if key in texts and texts[key] != text:
                    raise RuntimeError("Text digest collision")
                texts[key] = phase_texts[key] = text
        audit_path = old / "embeddings" / f"token_audit_{phase}.json"
        audit = {x["text_sha256"]: x for x in read(audit_path)["documents"]}
        assert set(audit) == set(phase_texts)
        phases[phase] = {"rows": rows, "donors": donors, "materials": materials,
                         "text_keys": sorted(phase_texts), "audit": audit}
        paths.extend([prepared, donor_path, audit_path,
                      old / "embeddings" / f"fusion_{phase}.json", *writer_files])
    for path in paths:
        records[str(path.relative_to(REPO))] = sha(path)
    return texts, phases, records


def software_identity():
    import torch
    names = ("torch", "transformers", "tokenizers", "numpy", "safetensors")
    return {**{name: importlib.metadata.version(name) for name in names},
            "torch_runtime": torch.__version__, "torch_cuda": torch.version.cuda}


def model_identity(model_path, verify_weights=False):
    manifest = read(model_path / "DOWNLOAD_DONE.json")
    for name, expected in manifest["files"].items():
        path = model_path / name
        if not path.is_file():
            raise RuntimeError("Missing pinned model file: " + name)
        if verify_weights or not name.endswith(".safetensors"):
            if sha(path) != expected:
                raise RuntimeError("Pinned model file hash mismatch: " + name)
    return {"manifest_sha256": sha(model_path / "DOWNLOAD_DONE.json"),
            "model_revision": manifest["revision"],
            "file_sha256": manifest["files"],
            "weight_file_stats": {name: {"bytes": (model_path / name).stat().st_size,
                                          "mtime_ns": (model_path / name).stat().st_mtime_ns}
                                  for name in manifest["files"] if name.endswith(".safetensors")}}


def tokenizer_gate(tokenizer, texts, phases):
    import numpy as np
    ids_by_key, documents = {}, []
    probes = ["Office supplies and paper.", "型号 A-123，蓝色", " ", "\n\t",
              "<|endoftext|>", "<|im_end|>", "a " * 800]
    for text in probes:
        raw = tokenizer.encode(text, add_special_tokens=False)
        native = tokenizer.encode(text, add_special_tokens=True)
        assert native == raw + [END_ID], "Native tokenizer template changed"
    for key, text in sorted(texts.items()):
        ids = tokenizer.encode(text, add_special_tokens=False)
        native = tokenizer.encode(text, add_special_tokens=True)
        if not ids or native != ids + [END_ID]:
            raise RuntimeError("Native token gate failed for text " + key)
        spans = [[i, min(i + CHUNK, len(ids))] for i in range(0, len(ids), CHUNK)]
        for phase in phases.values():
            if key in phase["audit"]:
                original = phase["audit"][key]
                assert original["tokens"] == len(ids)
                assert original["ranges"] == spans
                assert original["truncated_tokens"] == 0
        ids_by_key[key] = ids
        documents.append({"text_sha256": key, "content_tokens": len(ids),
                          "ranges": spans, "content_ids_sha256": digest(ids)})
    counts = {"documents": len(documents),
              "chunks": sum(len(x["ranges"]) for x in documents),
              "tokens": sum(x["content_tokens"] for x in documents)}
    assert counts == EXPECTED, (counts, EXPECTED)
    assert tokenizer.pad_token_id == END_ID
    # A real suffix remains attended even when its ID equals the padding ID.
    fixture = [[1, 2, END_ID], [3, END_ID]]
    padded, masks = pad_batch(fixture, END_ID)
    assert masks.tolist() == [[1, 1, 1], [0, 1, 1]]
    assert np.all(masks[:, -1] == 1)
    return ids_by_key, documents, counts


def sentinel_keys(documents):
    buckets = [[], [], [], []]
    for doc in documents:
        n = doc["content_tokens"]
        bucket = 0 if n <= 64 else 1 if n <= 256 else 2 if n <= CHUNK else 3
        buckets[bucket].append(doc)
    selected = []
    for bucket in buckets:
        selected.extend(sorted(bucket, key=lambda x: x["text_sha256"])[:4])
    # At most 64 content chunks makes four diagnostic passes fit the hard cap.
    chunks = sum(len(x["ranges"]) for x in selected)
    if chunks > 64:
        raise RuntimeError("Fixed technical sample exceeds 256 chunk-pass bound")
    return sorted(x["text_sha256"] for x in selected)


def adapter_identity(model_path, protocol, input_manifest_hash):
    return {"schema": "ending-token-adapter-v1", "source_sha256": sha(__file__),
            "model": model_identity(model_path), "software": software_identity(),
            "original_encoder": protocol["encoder"], "input_manifest_sha256": input_manifest_hash,
            "content_chunk_tokens": CHUNK, "suffix_ids": [END_ID],
            "pooling": "last attended native ending token; L2 per chunk",
            "aggregation": "original content-token-count weighted mean; final L2",
            "instruction_prefix": None, "dtype": "bfloat16", "attention": "sdpa",
            "padding_side": "left", "batch_size": BATCH}


def preflight(args, out):
    from transformers import AutoTokenizer
    texts, phases, inputs = load_inputs(args.old_root)
    model = model_identity(args.model_path, verify_weights=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True,
                                               padding_side="left")
    _, documents, counts = tokenizer_gate(tokenizer, texts, phases)
    selected = sentinel_keys(documents)
    original_identity = read(args.old_root / "embeddings/encoder_identity.json")
    original_version = original_identity["torch"]
    current_version = software_identity()["torch_runtime"]
    if current_version != original_version:
        raise RuntimeError(f"Torch environment drift: {current_version} != {original_version}")
    cache_checks = {}
    for key in selected:
        path = args.old_root / "embeddings/cache" / (key + ".npy")
        cache_checks[key] = sha(path)
    manifest = {"source_files": inputs, "model": model,
                "sentinel_legacy_cache_sha256": cache_checks,
                "source_text_set_sha256": digest(sorted(texts)),
                "original_token_audit_ids_not_recorded": True}
    atomic_json(out / "INPUT_MANIFEST.json", manifest)
    atomic_json(out / "token_manifest.json", {"documents": documents, "counts": counts})
    identity = adapter_identity(args.model_path, read(args.old_root / "protocol.json"),
                                sha(out / "INPUT_MANIFEST.json"))
    atomic_json(out / "adapter_identity.json", identity)
    selected_documents = [doc for doc in documents if doc["text_sha256"] in selected]
    technical_chunks = sum(len(x["ranges"]) for x in selected_documents)
    native_short = sum(len(x["ranges"]) == 1 for x in selected_documents)
    technical_plan = {"sentinel_keys": selected,
                      "selection": "first four text hashes in each <=64, <=256, <=384, >384 token bucket",
                      "diagnostics": ["legacy versus original cache", "new batched versus singleton",
                                      "new single-chunk versus native tokenizer"],
                      "planned_chunk_passes": 3 * technical_chunks + native_short,
                      "hard_chunk_pass_limit": TECH_BUDGET,
                      "norm_atol": 1e-5, "cosine_min": 0.999, "max_coordinate_atol": 0.01}
    assert technical_plan["planned_chunk_passes"] <= TECH_BUDGET
    atomic_json(out / "technical_plan.json", technical_plan)
    phase_counts = {name: {"users": len(p["rows"]), "documents": len(p["text_keys"]),
                          "chunks": sum(len(p["audit"][key]["ranges"]) for key in p["text_keys"])}
                    for name, p in phases.items()}
    report = {"status": "passed", "source_sha256": sha(__file__), "counts": counts,
              "phase_counts": phase_counts, "technical_chunk_passes": technical_plan["planned_chunk_passes"],
              "adapter_identity_sha256": sha(out / "adapter_identity.json"),
              "input_manifest_sha256": sha(out / "INPUT_MANIFEST.json"),
              "token_manifest_sha256": sha(out / "token_manifest.json"),
              "technical_plan_sha256": sha(out / "technical_plan.json"),
              "model_files_full_hash_verified": True, "native_suffix_id": END_ID,
              "legacy_content_ids_reconstructable_but_not_historically_logged": True}
    atomic_json(out / "preflight.json", report)
    progress(out, stage="preflight", status="complete", **counts)


def verify_freeze(args, out):
    freeze_path = args.root / "FREEZE.json"
    if not freeze_path.is_file():
        raise RuntimeError("Shared FREEZE.json must exist before inference")
    freeze = read(freeze_path)
    sources = freeze.get("source_sha256", {})
    actual = sha(__file__)
    if sources.get(SCRIPT) != actual:
        raise RuntimeError("Shared freeze does not match encoder runner source")
    if freeze.get("protocol_sha256") != sha(args.root / "protocol.json"):
        raise RuntimeError("Shared protocol hash mismatch")
    if "input_manifest_sha256" in freeze:
        if freeze["input_manifest_sha256"] != sha(args.root / "INPUT_MANIFEST.json"):
            raise RuntimeError("Shared input manifest hash mismatch")
    pre = read(out / "preflight.json")
    if pre["source_sha256"] != actual:
        raise RuntimeError("Encoder preflight source mismatch")
    # Root may put this artifact in the shared inputs map or the dedicated key.
    frozen_preflight = freeze.get("encoder_preflight_sha256")
    if frozen_preflight is None:
        frozen_preflight = freeze.get("input_sha256", {}).get(
            str((out / "preflight.json").relative_to(REPO)))
    if frozen_preflight != sha(out / "preflight.json"):
        raise RuntimeError("Shared freeze must bind encoder_preflight_sha256")
    for name in ("adapter_identity", "INPUT_MANIFEST", "token_manifest", "technical_plan"):
        key = "input_manifest_sha256" if name == "INPUT_MANIFEST" else name + "_sha256"
        if pre[key] != sha(out / (name + ".json")):
            raise RuntimeError("Preflight artifact changed: " + name)
    inputs = read(out / "INPUT_MANIFEST.json")
    for name, expected in inputs["source_files"].items():
        if sha(REPO / name) != expected:
            raise RuntimeError("Original frozen input changed: " + name)
    for key, expected in inputs["sentinel_legacy_cache_sha256"].items():
        if sha(args.old_root / "embeddings/cache" / (key + ".npy")) != expected:
            raise RuntimeError("Legacy sentinel cache changed")
    identity = read(out / "adapter_identity.json")
    current = adapter_identity(args.model_path, read(args.old_root / "protocol.json"),
                               sha(out / "INPUT_MANIFEST.json"))
    if identity != current:
        raise RuntimeError("Adapter/model/software identity changed")
    return identity


def pad_batch(sequences, pad_id):
    import numpy as np
    maximum = max(map(len, sequences))
    ids = np.array([[pad_id] * (maximum - len(seq)) + list(seq) for seq in sequences], dtype=np.int64)
    mask = np.array([[0] * (maximum - len(seq)) + [1] * len(seq) for seq in sequences], dtype=np.int64)
    assert (mask[:, -1] == 1).all()
    return ids, mask


def load_model(args):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(2)
    free, _ = torch.cuda.mem_get_info(args.gpu)
    if free < 12 * 1024 ** 3:
        raise RuntimeError("Insufficient free GPU memory; do not disturb resident tasks")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True,
                                               padding_side="left")
    model = AutoModel.from_pretrained(str(args.model_path), local_files_only=True,
                                     dtype=torch.bfloat16, attn_implementation="sdpa")
    return model.to(f"cuda:{args.gpu}").eval(), tokenizer


def forward(model, sequences, gpu):
    import torch
    ids, masks = pad_batch(sequences, END_ID)
    with torch.inference_mode():
        hidden = model(input_ids=torch.as_tensor(ids, device=f"cuda:{gpu}"),
                       attention_mask=torch.as_tensor(masks, device=f"cuda:{gpu}"),
                       use_cache=False).last_hidden_state[:, -1, :].float()
        result = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
    check_vectors(result)
    return result


def check_vectors(vectors):
    import numpy as np
    vectors = np.asarray(vectors)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    if not np.isfinite(vectors).all():
        raise RuntimeError("Non-finite embedding")
    if np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1.)) > 1e-5:
        raise RuntimeError("Embedding L2 norm gate failed")


def combine(chunks, lengths):
    import numpy as np
    result = sum(vector * length for vector, length in zip(chunks, lengths)) / sum(lengths)
    result = result / max(float(np.linalg.norm(result)), 1e-12)
    check_vectors(result)
    return result


def compare_vectors(left, right):
    import numpy as np
    check_vectors(left)
    check_vectors(right)
    cosine = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))
    maximum = float(np.max(np.abs(left - right)))
    return {"cosine": cosine, "max_coordinate_error": maximum,
            "passed": cosine >= 0.999 and maximum <= 0.01}


def technical(args, out):
    import numpy as np
    verify_freeze(args, out)
    if (out / "technical_result.json").exists():
        if read(out / "technical_result.json")["status"] != "passed":
            raise RuntimeError("Prior failed technical stage; no automatic retry")
        print("TECHNICAL_ALREADY_COMPLETE", flush=True)
        return
    receipt = out / "technical_receipts.jsonl"
    if receipt.exists():
        raise RuntimeError("Technical attempts already exist without completion; reconcile before any retry")
    plan = read(out / "technical_plan.json")
    texts, _, _ = load_inputs(args.old_root)
    model, tokenizer = load_model(args)
    content = {key: tokenizer.encode(texts[key], add_special_tokens=False) for key in plan["sentinel_keys"]}
    flat = [(key, j, ids[i:i + CHUNK]) for key, ids in content.items()
            for j, i in enumerate(range(0, len(ids), CHUNK))]
    passed = 0

    def run(label, subset, end=True):
        nonlocal passed
        if passed + len(subset) > TECH_BUDGET:
            raise RuntimeError("Technical chunk-pass budget exceeded")
        append_receipt(receipt, {"event": "started", "check": label, "chunk_passes": len(subset),
                                 "chunk_keys": [[k, j] for k, j, _ in subset]})
        passed += len(subset)
        before = time.monotonic()
        vectors = forward(model, [ch + [END_ID] if end else ch for _, _, ch in subset], args.gpu)
        append_receipt(receipt, {"event": "completed", "check": label, "chunk_passes": len(subset),
                                 "seconds": time.monotonic() - before})
        return {(k, j): vector for (k, j, _), vector in zip(subset, vectors)}

    old, new, single = {}, {}, {}
    for start in range(0, len(flat), BATCH):
        sub = flat[start:start + BATCH]
        old.update(run("legacy_batch", sub, end=False))
        new.update(run("native_end_batch", sub))
    for entry in flat:
        single.update(run("native_end_singleton", [entry]))
    checks = []
    for key, ids in content.items():
        spans = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)]
        lengths = list(map(len, spans))
        legacy = combine([old[key, j] for j in range(len(spans))], lengths)
        cached = np.load(args.old_root / "embeddings/cache" / (key + ".npy"), allow_pickle=False)
        checks.append({"check": "legacy_cache", "text_sha256": key, **compare_vectors(legacy, cached)})
        for j in range(len(spans)):
            checks.append({"check": "batch_padding", "text_sha256": key, "chunk": j,
                           **compare_vectors(new[key, j], single[key, j])})
        if len(spans) == 1:
            native_ids = tokenizer.encode(texts[key], add_special_tokens=True)
            # Pass native tokenizer output directly; no manually appended suffix in this branch.
            native = run("native_tokenizer_short", [(key, 0, native_ids)], end=False)[key, 0]
            checks.append({"check": "native_short", "text_sha256": key,
                           **compare_vectors(new[key, 0], native)})
    assert passed == plan["planned_chunk_passes"]
    result = {"status": "passed" if all(c["passed"] for c in checks) else "failed",
              "completed_utc": now(), "chunk_passes": passed, "checks": checks,
              "adapter_identity_sha256": sha(out / "adapter_identity.json"),
              "new_vectors_reused_as_formal_cache": False,
              "gpu_name": __import__("torch").cuda.get_device_name(args.gpu)}
    atomic_json(out / "technical_result.json", result)
    progress(out, stage="technical", status=result["status"], chunk_passes=passed)
    if result["status"] != "passed":
        raise RuntimeError("Technical vector/cache drift: frozen thresholds failed; do not continue")


def load_cache(path, key, identity_sha, document):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        vector = data["vector"].copy()
        metadata = json.loads(str(data["metadata"].item()))
    assert metadata["text_sha256"] == key
    assert metadata["adapter_identity_sha256"] == identity_sha
    assert metadata["content_ids_sha256"] == document["content_ids_sha256"]
    assert metadata["vector_sha256"] == hashlib.sha256(vector.tobytes()).hexdigest()
    assert metadata["ranges"] == document["ranges"]
    assert vector.ndim == 1
    assert metadata.get("dimension", len(vector)) == len(vector)
    check_vectors(vector)
    return vector


def rank(row, scores, weight):
    dense = sorted(row["candidates"], key=lambda c: (-scores[c["alias"]], c["item_id"]))
    dense_ranks = {c["alias"]: i + 1 for i, c in enumerate(dense)}
    return [c["alias"] for c in sorted(row["candidates"], key=lambda c: (
        -((1 - weight) / (60 + c["cf_rank"]) + weight / (60 + dense_ranks[c["alias"]])),
        c["item_id"]))[:10]]


def ndcg(row, ranking):
    target = next(c["alias"] for c in row["candidates"] if c["item_id"] == row["target_item_id"])
    return 1 / math.log2(ranking.index(target) + 2) if target in ranking else 0.


def formal(args, out, phase):
    import numpy as np
    verify_freeze(args, out)
    technical_result = read(out / "technical_result.json")
    if technical_result["status"] != "passed":
        raise RuntimeError("Technical stage has not passed")
    if technical_result["adapter_identity_sha256"] != sha(out / "adapter_identity.json"):
        raise RuntimeError("Technical result identity mismatch")
    if phase == "confirmation" and not (out / "competitive_freeze.json").is_file():
        raise RuntimeError("Development selection must be frozen first")
    completion_path = out / phase / "completion.json"
    if completion_path.exists():
        completion = read(completion_path)
        if completion["fusion_sha256"] != sha(out / f"fusion_{phase}.json"):
            raise RuntimeError("Completed fusion output hash mismatch")
        if completion["adapter_identity_sha256"] != sha(out / "adapter_identity.json"):
            raise RuntimeError("Completed phase identity mismatch")
        print("FORMAL_ALREADY_COMPLETE", phase, flush=True)
        return
    texts, phases, _ = load_inputs(args.old_root)
    original_protocol = read(args.old_root / "protocol.json")
    p = phases[phase]
    identity_sha = sha(out / "adapter_identity.json")
    documents = {d["text_sha256"]: d for d in read(out / "token_manifest.json")["documents"]}
    cache = out / "cache" / identity_sha
    vectors, pending = {}, []
    for key in p["text_keys"]:
        path = cache / (key + ".npz")
        if path.exists():
            vectors[key] = load_cache(path, key, identity_sha, documents[key])
        else:
            pending.append(key)
    stage = out / phase
    stage.mkdir(parents=True, exist_ok=True)
    execution_path = stage / "execution_plan.json"
    if execution_path.exists():
        execution = read(execution_path)
        if execution["adapter_identity_sha256"] != identity_sha:
            raise RuntimeError("Execution plan identity mismatch")
        pending = execution["pending_text_keys"]
    else:
        execution = {"adapter_identity_sha256": identity_sha, "phase": phase,
                     "pending_text_keys": pending,
                     "flat_chunks": [[key, j] for key in pending for j in range(len(documents[key]["ranges"]))],
                     "reused_documents": len(vectors), "batch_size": BATCH}
        atomic_json(execution_path, execution)
    flat = execution["flat_chunks"]
    # Completed physical batches are durable, preventing hidden re-execution on resume.
    receipts = stage / "physical_receipts.jsonl"
    started, completed_hashes = set(), {}
    if receipts.exists():
        for line in receipts.read_text().splitlines():
            rec = json.loads(line)
            if rec["event"] == "started":
                if rec["batch"] in started:
                    raise RuntimeError("Duplicate physical batch start in ledger")
                started.add(rec["batch"])
            elif rec["event"] == "completed":
                if rec["batch"] in completed_hashes:
                    raise RuntimeError("Duplicate physical batch completion in ledger")
                completed_hashes[rec["batch"]] = rec["output_sha256"]
    chunks, model, tokenizer, ids_by_key = {}, None, None, {}
    for batch_index, start in enumerate(range(0, len(flat), BATCH)):
        subset = flat[start:start + BATCH]
        output_path = stage / "batches" / f"{batch_index:06d}.npz"
        if output_path.exists():
            if batch_index not in started:
                raise RuntimeError("Durable batch has no physical start receipt")
            if batch_index in completed_hashes and sha(output_path) != completed_hashes[batch_index]:
                raise RuntimeError("Durable batch checksum mismatch")
            with np.load(output_path, allow_pickle=False) as result:
                array = result["vectors"].copy()
                if str(result["chunk_keys_sha256"].item()) != digest(subset):
                    raise RuntimeError("Completed batch identity mismatch")
            check_vectors(array)
            if batch_index not in completed_hashes:
                # A crash after atomic output but before the final receipt requires
                # reconciliation, not a second forward pass.
                append_receipt(receipts, {"event": "completed", "batch": batch_index,
                    "chunk_passes": len(subset), "output_sha256": sha(output_path),
                    "recovered_from_durable_output": True, "seconds": None})
        else:
            if batch_index in started:
                raise RuntimeError(f"Unknown prior physical execution for batch {batch_index}; no automatic retry")
            if model is None:
                model, tokenizer = load_model(args)
            sequences = []
            for key, j in subset:
                if key not in ids_by_key:
                    raw = tokenizer.encode(texts[key], add_special_tokens=False)
                    if digest(raw) != documents[key]["content_ids_sha256"]:
                        raise RuntimeError("Content IDs drifted after preflight")
                    ids_by_key[key] = raw
                left, right = documents[key]["ranges"][j]
                sequences.append(ids_by_key[key][left:right] + [END_ID])
            append_receipt(receipts, {"event": "started", "batch": batch_index,
                                      "chunk_passes": len(subset), "chunk_keys_sha256": digest(subset)})
            before = time.monotonic()
            array = forward(model, sequences, args.gpu)
            atomic_npz(output_path, vectors=array, chunk_keys_sha256=np.array(digest(subset)))
            append_receipt(receipts, {"event": "completed", "batch": batch_index,
                                      "chunk_passes": len(subset), "seconds": time.monotonic() - before,
                                      "output_sha256": sha(output_path)})
        for pair, vector in zip(subset, array):
            chunks[tuple(pair)] = vector
        if batch_index % 25 == 0:
            progress(out, stage=phase, status="encoding", completed_chunks=start + len(subset),
                     planned_chunks=len(flat), completed_batches=batch_index + 1)
    for key in pending:
        doc = documents[key]
        lengths = [right - left for left, right in doc["ranges"]]
        vector = combine([chunks[key, j] for j in range(len(lengths))], lengths)
        metadata = {"text_sha256": key, "adapter_identity_sha256": identity_sha,
                    "content_ids_sha256": doc["content_ids_sha256"], "ranges": doc["ranges"],
                    "content_tokens": doc["content_tokens"], "dimension": len(vector),
                    "vector_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
                    "norm": float(np.linalg.norm(vector)), "finite": True}
        path = cache / (key + ".npz")
        if path.exists():
            existing = load_cache(path, key, identity_sha, doc)
            if not np.array_equal(existing, vector):
                raise RuntimeError("Existing same-identity vector differs")
        else:
            atomic_npz(path, vector=vector, metadata=np.array(canonical(metadata)))
        vectors[key] = vector
    if model is not None:
        del model
        __import__("torch").cuda.empty_cache()
    grid = original_protocol["fusion"]["competitive_dev_grid"]
    assert grid == [0, 0.25, 0.5, 0.75, 1]
    results = []
    for row in p["rows"]:
        materials = p["materials"][row["request_id"]]
        scores = {name: {c["alias"]: float(vectors[digest(text)] @ vectors[digest(c["text"])])
                         for c in row["candidates"]} for name, text in materials.items()}
        ranks = {name: {str(w): rank(row, score, w) for w in grid} for name, score in scores.items()}
        cf = [c["alias"] for c in sorted(row["candidates"], key=lambda c: c["cf_rank"])[:10]]
        for name, score in scores.items():
            assert ranks[name]["0"] == cf
            dense = [c["alias"] for c in sorted(row["candidates"], key=lambda c: (-score[c["alias"]], c["item_id"]))[:10]]
            assert ranks[name]["1"] == dense
        item = {"request_id": row["request_id"], "user_id": row["user_id"],
                "donor_component_id": p["donors"][episode_key(row)]["donor_component_id"],
                "source_hashes": {k: digest(v) for k, v in materials.items()},
                "dense_scores": scores, "rankings_by_lambda": ranks}
        item.update({"B" + name: rank(row, score, 0.5) for name, score in scores.items()})
        results.append(item)
    if phase == "development":
        performance = {name: {str(w): float(np.mean([ndcg(row, item["rankings_by_lambda"][name][str(w)])
                                                    for row, item in zip(p["rows"], results)]))
                              for w in grid} for name in ("F", "M")}
        chosen = {name: min(grid, key=lambda w: (-performance[name][str(w)], w)) for name in performance}
        selection_path = out / "competitive_freeze.json"
        created_utc = read(selection_path)["created_utc"] if selection_path.exists() else now()
        atomic_json(selection_path, {
            "created_utc": created_utc, "chosen_lambda": chosen, "development_ndcg10": performance,
            "grid": grid, "adapter_identity_sha256": identity_sha,
            "shared_protocol_sha256": sha(args.root / "protocol.json"),
            "old_confirmation_outcomes_previously_known": True,
            "new_confirmation_effects_analyzed": False})
    else:
        selection = read(out / "competitive_freeze.json")
        assert selection["adapter_identity_sha256"] == identity_sha
        chosen = selection["chosen_lambda"]
    for item in results:
        for name in ("F", "M"):
            item["B" + name + "_competitive"] = item["rankings_by_lambda"][name][str(chosen[name])]
    atomic_json(out / f"fusion_{phase}.json", results)
    atomic_json(stage / "completion.json", {"completed_utc": now(), "status": "complete",
        "users": len(results), "documents": len(p["text_keys"]), "new_documents": len(pending),
        "formal_chunk_passes": len(flat), "batches": math.ceil(len(flat) / BATCH),
        "adapter_identity_sha256": identity_sha, "execution_plan_sha256": sha(execution_path),
        "fusion_sha256": sha(out / f"fusion_{phase}.json"),
        "confirmation_effects_not_computed": phase == "confirmation"})
    progress(out, stage=phase, status="complete", users=len(results), formal_chunk_passes=len(flat))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("preflight", "technical", "development", "confirmation"))
    parser.add_argument("--root", type=Path, default=REPO / "runs/memory_revision_v1")
    parser.add_argument("--old-root", type=Path, default=REPO / "runs/cross_domain_memory_use_v1")
    parser.add_argument("--model-path", type=Path, default=REPO / "data/models/Qwen3-Embedding-4B-pinned")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.old_root = args.old_root.resolve()
    args.model_path = args.model_path.resolve()
    if args.root == args.old_root or args.old_root in args.root.parents:
        raise RuntimeError("New output must not be inside frozen original experiment")
    out = args.root / "encoder"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "RUN.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another encoder audit process owns the task lock")
        try:
            if args.mode == "preflight":
                preflight(args, out)
            elif args.mode == "technical":
                technical(args, out)
            else:
                formal(args, out, args.mode)
        except Exception as exc:
            progress(out, stage=args.mode, status="stopped", error_type=type(exc).__name__, error=str(exc))
            raise


if __name__ == "__main__":
    main()

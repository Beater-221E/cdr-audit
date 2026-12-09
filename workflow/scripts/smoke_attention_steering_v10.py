#!/usr/bin/env python3
"""Numerical and optional real-model smoke checks for Qwen2 attention steering."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run_tiny():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from personal_rec.attention_steering import steering_context
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    config = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
        pad_token_id=0, bos_token_id=1, eos_token_id=2)
    config._attn_implementation = 'sdpa'
    model = Qwen2ForCausalLM(config).eval()
    inputs = torch.tensor([[1, 6, 9, 11, 17, 22, 13, 31, 42, 8, 51, 12]])
    positions, layers, heads = [3, 5], [1, 3], {1: [1], 3: [0, 2]}
    original = ALL_ATTENTION_FUNCTIONS['sdpa']
    with torch.inference_mode():
        baseline = model(inputs, use_cache=False).logits
        with steering_context(model, positions, layers, heads, delta=0) as zero:
            noop = model(inputs, use_cache=False).logits
        assert torch.equal(baseline, noop), 'delta=0 is not an exact identity'
        with steering_context(model, positions, layers, heads, delta=0, force_bias=True) as sham:
            sham_logits = model(inputs, use_cache=False).logits
        torch.testing.assert_close(baseline, sham_logits, atol=1e-6, rtol=1e-5)
        with steering_context(model, positions, layers, heads, delta=math.log(2)) as steered:
            out = model(inputs, use_cache=True)
            decode = model(torch.tensor([[7]]), past_key_values=out.past_key_values, use_cache=True)
        with steering_context(model, positions, layers, heads, delta=math.log(2)):
            full = model(torch.cat([inputs, torch.tensor([[7]])], dim=1), use_cache=False)
        torch.testing.assert_close(decode.logits[:, -1], full.logits[:, -1], atol=1e-6, rtol=1e-5)
        assert float((baseline - out.logits).abs().max()) > 1e-5, 'Steering had no numerical effect'
        # No query before the first selected key can see a changed attention logit.
        torch.testing.assert_close(baseline[:, :3], out.logits[:, :3], atol=1e-6, rtol=1e-5)
        changed = inputs.clone()
        changed[:, 8:] = torch.tensor([[21, 29, 35, 63]])
        with steering_context(model, positions, layers, heads, delta=math.log(2)):
            future = model(changed, use_cache=False).logits
        torch.testing.assert_close(out.logits[:, :8], future[:, :8], atol=1e-6, rtol=1e-5)
        assert steered['prefill_calls'] == 2 and steered['decode_calls'] == 2
        assert all(c['mass_identity_abs_error'] < 2e-7 for c in steered['probability_checks'])
        assert all(c['blocked_probability_after'] == 0 for c in steered['probability_checks'])
        assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original
        try:
            with steering_context(model, positions, layers, heads, delta=1):
                raise RuntimeError('intentional restore check')
        except RuntimeError:
            pass
        assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original
    return dict(status='passed', model='random tiny Qwen2; synthetic numerical check only',
        grouped_query_attention=dict(query_heads=4, kv_heads=2),
        delta_zero_max_abs=float((baseline - noop).abs().max()),
        zero_mask_sham_max_abs=float((baseline - sham_logits).abs().max()),
        steering_max_abs=float((baseline - out.logits).abs().max()),
        cached_vs_full_last_logit_max_abs=float((decode.logits[:, -1] - full.logits[:, -1]).abs().max()),
        future_token_isolation_max_abs=float((out.logits[:, :8] - future[:, :8]).abs().max()),
        registry_restored=True, audit=steered)


def run_real(model_path, device):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from personal_rec.attention_steering import steering_context
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': device}).eval()
    messages = [dict(role='user', content='Past interests: science fiction, comedy. Which interest is listed first? Answer briefly.')]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    start = rendered.index('science fiction')
    stop = start + len('science fiction')
    positions = [i for i, (a, b) in enumerate(enc['offset_mapping']) if a < stop and b > start]
    inputs = torch.tensor([enc['input_ids']], device=device)
    layers = list(range(model.config.num_hidden_layers - 4, model.config.num_hidden_layers))
    started = time.monotonic()
    with torch.inference_mode():
        baseline = model(inputs, use_cache=False).logits
        with steering_context(model, positions, layers, delta=0):
            noop = model(inputs, use_cache=False).logits
        assert torch.equal(baseline, noop)
        with steering_context(model, positions, layers, delta=0, force_bias=True) as sham:
            sham_logits = model(inputs, use_cache=False).logits
        with steering_context(model, positions, layers, delta=math.log(2)) as audit:
            out = model(inputs, use_cache=True)
            decoded = model(torch.tensor([[int(out.logits[:, -1].argmax())]], device=device),
                            past_key_values=out.past_key_values, use_cache=True)
        assert audit['prefill_calls'] == 4 and audit['decode_calls'] == 4
        assert all(c['mass_identity_abs_error'] < 2e-6 for c in audit['probability_checks'])
        assert all(c['blocked_probability_after'] == 0 for c in audit['probability_checks'])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return dict(status='passed', model_path=str(model_path), device=device,
        torch=torch.__version__, transformers=transformers.__version__, input_tokens=inputs.shape[-1],
        elapsed_seconds=time.monotonic() - started,
        delta_zero_max_abs=float((baseline - noop).abs().max()),
        zero_mask_sham_max_abs=float((baseline - sham_logits).abs().max()),
        zero_mask_sham_last_argmax_unchanged=bool(baseline[:, -1].argmax() == sham_logits[:, -1].argmax()),
        steering_max_abs=float((baseline - out.logits).abs().max()),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device), audit=audit)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path')
    p.add_argument('--device', default='cuda:1')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = dict(schema='attention-steering-v10-numerical-validation', tiny=run_tiny())
    if args.model_path:
        result['real_model'] = run_real(args.model_path, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v['status'] for k, v in result.items() if isinstance(v, dict)}))


if __name__ == '__main__':
    main()

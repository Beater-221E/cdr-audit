"""Inference-only PASTA-style key-span attention bias for local Qwen2 SDPA.

This is an intervention primitive, not a reproduction of PASTA's head profiling
or AutoPASTA's automatic selection. Positive delta multiplies selected-key
attention odds by exp(delta) before normalization. It changes neither tokens nor
weights. Only batch size one, contiguous prefill and DynamicCache decoding are
supported. The process-global HF SDPA dispatcher is restored on exit; concurrent
steering contexts in one process are rejected.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import threading

_LOCK = threading.Lock()


def _base_mask(query, key, attention_mask):
    """Materialize causal permission for diagnostics / an explicit additive bias."""
    import torch
    qlen, klen = query.shape[-2], key.shape[-2]
    if attention_mask is None:
        if qlen > 1 and qlen != klen:
            raise ValueError('Only contiguous prefill or single-token cached decode is supported')
        mask = torch.zeros((1, 1, qlen, klen), device=query.device, dtype=query.dtype)
        if qlen > 1:
            allowed = torch.ones((qlen, klen), device=query.device, dtype=torch.bool).tril()
            mask.masked_fill_(~allowed, float('-inf'))
        return mask
    if attention_mask.ndim != 4 or attention_mask.shape[-1] != klen:
        raise ValueError('Expected a 4-D attention mask matching the current key length')
    if attention_mask.dtype == torch.bool:
        return torch.zeros_like(attention_mask, dtype=query.dtype).masked_fill(
            ~attention_mask, float('-inf'))
    return attention_mask.to(dtype=query.dtype)


def _key_bias(query, key, token_positions, selected_heads, delta):
    import torch
    head_count = query.shape[1]
    all_heads = len(selected_heads) == head_count
    bias = torch.zeros((1, 1 if all_heads else head_count, 1, key.shape[-2]),
                       dtype=query.dtype, device=query.device)
    positions = torch.tensor(token_positions, device=query.device, dtype=torch.long)
    if all_heads:
        bias[:, :, :, positions] = delta
    else:
        for head in selected_heads:
            bias[:, head:head + 1, :, positions] = delta
    return bias


def _probability_check(module, query, key, base_mask, bias, positions, head, scaling):
    """Last-query selected mass, using the *actual* model Q/K and causal mask."""
    import torch
    kv_head = head // module.num_key_value_groups
    score = (query[0, head, -1].float() @ key[0, kv_head].float().T) * scaling
    mh = 0 if base_mask.shape[1] == 1 else head
    mq = 0 if base_mask.shape[-2] == 1 else base_mask.shape[-2] - 1
    score = score + base_mask[0, mh, mq].float()
    bh = 0 if bias.shape[1] == 1 else head
    after = score + bias[0, bh, 0].float()
    p0, p1 = torch.softmax(score, -1), torch.softmax(after, -1)
    mass0, mass1 = float(p0[list(positions)].sum()), float(p1[list(positions)].sum())
    actual_delta = float(bias[0, bh, 0, positions[0]])
    expected = math.exp(actual_delta) * mass0 / (1 - mass0 + math.exp(actual_delta) * mass0)
    blocked = torch.isneginf(base_mask[0, mh, mq]) | (base_mask[0, mh, mq] < -1e10)
    return dict(query_length=query.shape[-2], key_length=key.shape[-2], head=head,
                selected_mass_before=mass0, selected_mass_after=mass1,
                expected_mass_after=expected, mass_identity_abs_error=abs(expected - mass1),
                blocked_probability_after=float(p1[blocked].sum()),
                requested_bias_dtype=str(query.dtype), realized_delta=actual_delta)


@contextmanager
def steering_context(model, token_positions, layers=None, heads=None, delta=0.0,
                     audit_probabilities=True, force_bias=False):
    """Temporarily boost selected absolute prompt-token keys in Qwen2 attention.

    Args:
      model: eval-mode HF Qwen2ForCausalLM loaded with attn_implementation='sdpa'.
      token_positions: sorted/unsorted absolute token indices, excluding padding.
      layers: decoder layer indices; None selects all layers.
      heads: query-head indices shared by selected layers, or {layer: indices}.
        None selects all query heads, including all GQA groups.
      delta: additive attention-logit bias. delta=0 is an exact no-op by default.
      force_bias: materialize the same mask path even at delta=0; useful as a
        numerical sham control. This may select a different SDPA kernel.
      audit_probabilities: record first prefill/decode last-query mass per layer.

    Yields a JSON-serializable audit dict, populated during inference. Model
    parameters/configuration and token sequence are never modified. Caller must
    use a fresh DynamicCache for each generation, not a cross-arm reused cache.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
    import torch

    if model.training:
        raise ValueError('Inference-only: call model.eval() first')
    if not math.isfinite(delta):
        raise ValueError('delta must be finite')
    positions = tuple(sorted(set(int(p) for p in token_positions)))
    if not positions or min(positions) < 0:
        raise ValueError('A nonempty set of nonnegative prompt token positions is required')
    modules = {m.layer_idx: m for m in model.modules() if isinstance(m, Qwen2Attention)}
    selected_layers = tuple(sorted(modules if layers is None else set(layers)))
    if not selected_layers or any(i not in modules for i in selected_layers):
        raise ValueError('Requested Qwen2 decoder layer does not exist')
    per_layer_heads = {}
    for layer in selected_layers:
        module = modules[layer]
        if module.config._attn_implementation != 'sdpa' or module.sliding_window is not None:
            raise ValueError('Only non-sliding Qwen2 SDPA attention is supported')
        count = module.config.num_attention_heads
        chosen = heads.get(layer) if isinstance(heads, dict) else heads
        chosen = tuple(range(count)) if chosen is None else tuple(sorted(set(chosen)))
        if not chosen or min(chosen) < 0 or max(chosen) >= count:
            raise ValueError('Invalid query-head selection')
        per_layer_heads[layer] = chosen
    module_ids = {id(modules[i]) for i in selected_layers}
    audit = dict(schema='qwen2-key-attention-bias-v1', delta=float(delta),
                 force_bias=bool(force_bias), token_positions=list(positions),
                 layers=list(selected_layers), heads={str(k): list(v) for k, v in per_layer_heads.items()},
                 selected_layer_calls=0, prefill_calls=0, decode_calls=0,
                 probability_checks=[], implementation='additive attention-logit key bias; frozen weights')
    observed = set()
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('Concurrent or nested steering contexts are not supported')
    original = ALL_ATTENTION_FUNCTIONS['sdpa']

    def steered(module, query, key, value, attention_mask, **kwargs):
        if id(module) not in module_ids:
            return original(module, query, key, value, attention_mask, **kwargs)
        if query.shape[0] != 1:
            raise ValueError('Only batch-size-one unpadded prompts are supported')
        if max(positions) >= key.shape[-2]:
            raise ValueError('Selected prompt token lies outside the available key cache')
        if kwargs.get('position_bias') is not None:
            raise ValueError('Existing position bias is unsupported')
        phase = 'prefill' if query.shape[-2] > 1 else 'decode'
        audit['selected_layer_calls'] += 1
        audit[phase + '_calls'] += 1
        if delta == 0 and not force_bias:
            return original(module, query, key, value, attention_mask, **kwargs)
        base = _base_mask(query, key, attention_mask)
        bias = _key_bias(query, key, positions, per_layer_heads[module.layer_idx], delta)
        marker = (module.layer_idx, phase)
        if audit_probabilities and marker not in observed:
            with torch.no_grad():
                check = _probability_check(module, query, key, base, bias, positions,
                    per_layer_heads[module.layer_idx][0], kwargs.get('scaling', module.scaling))
            audit['probability_checks'].append(dict(layer=module.layer_idx, phase=phase, **check))
            observed.add(marker)
        # Explicit causal/padding mask remains additive; no re-causalization in
        # SDPA, and decode uses unchanged absolute prompt-key positions.
        kwargs = dict(kwargs, is_causal=False)
        return original(module, query, key, value, base + bias, **kwargs)

    ALL_ATTENTION_FUNCTIONS.register('sdpa', steered)
    try:
        yield audit
    finally:
        ALL_ATTENTION_FUNCTIONS.register('sdpa', original)
        _LOCK.release()

"""Fixed-first-slot, batch-one choice probes for Qwen recommendation prompts.

This scores the two digits after a forced ``[\"C`` continuation. It is not a
probability of appearing in an unconstrained, freely generated top-ten list.
Each condition owns a fresh cache and a matched steering context. No labels are
accepted by this interface. See ``score_choices`` for the JSON result schema.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
import time


@contextmanager
def _attach_failure_cost(counts):
    try:
        yield
    except Exception as exc:
        exc.choice_probe_counts = dict(counts)
        raise


def _restore_cache(cache, length):
    remove = cache.get_seq_length() - length
    if remove < 0:
        raise AssertionError('Cannot restore a cache prefix that is not present')
    if remove:
        cache.crop(-remove)
    if cache.get_seq_length() != length:
        raise AssertionError('Cache crop did not restore the expected length')


def build_choice_scheme(tokenizer):
    """Validate Qwen's digit-by-digit C01..C50 encoding, without model weights."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    aliases = [f'C{i:02d}' for i in range(1, 51)]
    prefix = '["C'
    prefix_ids = encode(prefix)
    digits = {str(i): encode(str(i)) for i in range(10)}
    closing = encode('",')
    if any(len(v) != 1 for v in digits.values()) or len(closing) != 1:
        raise ValueError('Expected one token per digit and one closing-delimiter token')
    suffixes = {}
    for alias in aliases:
        expected = prefix_ids + digits[alias[1]] + digits[alias[2]]
        if encode('["' + alias) != expected:
            raise ValueError(f'Unexpected contextual alias tokenization: {alias}')
        if encode('["' + alias + '",') != expected + closing:
            raise ValueError(f'Unexpected closing-delimiter boundary: {alias}')
        suffixes[alias] = expected[len(prefix_ids):]
    return dict(schema='qwen-c01-c50-choice-scheme-v1', aliases=aliases,
                prefix_text=prefix, prefix_ids=prefix_ids,
                digit_ids={k: v[0] for k, v in digits.items()},
                alias_suffix_ids=suffixes, closing_text='",', closing_id=closing[0])


def validate_prompt_boundary(tokenizer, prompt, prompt_ids, scheme):
    """Verify the fixed assistant continuation preserves frozen prompt tokens."""
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    if encode(prompt) != list(prompt_ids):
        raise ValueError('Prompt text does not reproduce its frozen input IDs')
    for alias in (scheme['aliases'][0], scheme['aliases'][-1]):
        for ending in ('', scheme['closing_text']):
            continuation = '["' + alias + ending
            expected = list(prompt_ids) + scheme['prefix_ids'] + scheme['alias_suffix_ids'][alias]
            if ending:
                expected += [scheme['closing_id']]
            if encode(prompt + continuation) != expected:
                raise ValueError('Assistant-continuation boundary changes frozen tokenization')
    return dict(prompt_tokens_preserved=True, checked_aliases=[scheme['aliases'][0],
                scheme['aliases'][-1]], checked_open_and_closed=True)


def _summarize(joints):
    import torch
    aliases = list(joints)
    values = torch.tensor([joints[a] for a in aliases], dtype=torch.float32)
    if not torch.isfinite(values).all():
        raise ValueError('Nonfinite candidate log joint')
    log_mass = torch.logsumexp(values, 0)
    normalized = values - log_mass
    probs = normalized.exp()
    if float(log_mass) > 1e-5 or abs(float(probs.sum()) - 1) > 2e-6:
        raise AssertionError('Candidate probability mass/normalization check failed')
    return dict(log_joint={a: float(values[i]) for i, a in enumerate(aliases)},
                log_probabilities={a: float(normalized[i]) for i, a in enumerate(aliases)},
                probabilities={a: float(probs[i]) for i, a in enumerate(aliases)},
                log_mass=float(log_mass), mass=float(log_mass.exp()),
                normalized_sum=float(probs.sum()))


def score_choices(model, prompt_ids, scheme, *, token_positions=None, layers=None,
                  heads=None, delta=0.0, force_bias=True, repetition_penalty=1.05,
                  closed=False, branch_order=None, mode='cached',
                  audit_probabilities=False):
    """Score all 50 Cxx aliases under the unchanged ranking prompt.

    ``raw`` and ``processed`` contain alias-keyed log_joint, log_probabilities,
    probabilities, and the unnormalized union mass. Processed logits apply only
    HF RepetitionPenaltyLogitsProcessor to each complete branch prefix; they do
    not silently inherit other generation processors. With ``closed=True``,
    closed_raw/closed_processed additionally include the exact ``\",`` token.

    Cached mode: 1 shared prefill plus 6 single-token branch forwards (57 total
    with closing punctuation). Cache crop restores the common prefix before
    every branch. Independent mode recomputes each full prefix with no cache;
    it provides a slower numerical validation, not a zero-cost control.

    ``token_positions=None`` disables steering for standalone tests. Otherwise
    the same steering_context spans every forward in this condition, including
    its zero-delta sham. Never share a cache across conditions. ``branch_order``
    is a permutation of the strings '0' through '5', for mutation-safety tests.
    No model parameters are updated. All log-softmax arithmetic is float32;
    the model's internal dtype and its associated numerical error are unchanged.
    """
    import torch
    from transformers import RepetitionPenaltyLogitsProcessor
    from personal_rec.attention_steering import steering_context

    if model.training:
        raise ValueError('Inference-only: model must be in eval mode')
    if mode not in ('cached', 'independent'):
        raise ValueError('mode must be cached or independent')
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError('Invalid repetition penalty')
    aliases = scheme['aliases']
    if aliases != [f'C{i:02d}' for i in range(1, 51)]:
        raise ValueError('This probe requires the complete C01..C50 candidate set')
    branch_order = list('012345') if branch_order is None else list(branch_order)
    if len(branch_order) != 6 or set(branch_order) != set('012345'):
        raise ValueError('branch_order must be a permutation of 0..5')
    prompt_ids = list(map(int, prompt_ids))
    if not prompt_ids:
        raise ValueError('Empty prompt')
    if token_positions is not None and (not token_positions or
            min(token_positions) < 0 or max(token_positions) >= len(prompt_ids)):
        raise ValueError('Steered token positions must be within the original prompt')
    device = next(model.parameters()).device
    base_ids = prompt_ids + list(scheme['prefix_ids'])
    base_length = len(base_ids)
    penalty_processor = RepetitionPenaltyLogitsProcessor(float(repetition_penalty))
    counts = dict(model_forward_calls=0, forward_input_tokens=0,
                  prefill_forward_calls=0, decode_forward_calls=0)
    node_scores, cache_events = {}, []
    started = time.perf_counter()

    def forward(ids, cache=None):
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        counts['model_forward_calls'] += 1
        counts['forward_input_tokens'] += len(ids)
        counts['decode_forward_calls' if cache is not None else 'prefill_forward_calls'] += 1
        # Last-position logits suffice; avoid materializing prompt_length*vocab.
        return model(input_ids=ids_tensor, past_key_values=cache,
                     use_cache=(mode == 'cached'), logits_to_keep=1,
                     return_dict=True)

    def distribution(logits, complete_prefix, scored_token_ids):
        raw = logits[0, -1].float()
        processed = penalty_processor(
            torch.tensor([complete_prefix], dtype=torch.long, device=device),
            raw.unsqueeze(0).clone())[0]
        chosen = list(dict.fromkeys(int(x) for x in scored_token_ids))
        result = {}
        for name, values in (('raw', raw), ('processed', processed)):
            logp = torch.log_softmax(values, dim=-1)
            if not torch.isfinite(logp).all():
                raise ValueError('Nonfinite full-vocabulary log probabilities')
            result[name] = dict(
                logits={str(i): float(values[i]) for i in chosen},
                log_probabilities={str(i): float(logp[i]) for i in chosen},
                log_normalizer=float(torch.logsumexp(values, -1)))
        result['prefix_tokens'] = len(complete_prefix)
        return result

    context = (steering_context(model, token_positions, layers=layers, heads=heads,
                    delta=delta, force_bias=force_bias,
                    audit_probabilities=audit_probabilities)
               if token_positions is not None else nullcontext(None))
    with _attach_failure_cost(counts), torch.inference_mode(), context as attention_audit:
        initial = forward(base_ids)
        digit_token_ids = [scheme['digit_ids'][str(i)] for i in range(10)]
        node_scores['common'] = distribution(initial.logits, base_ids, digit_token_ids)
        cache = initial.past_key_values if mode == 'cached' else None
        if mode == 'cached' and (cache is None or not hasattr(cache, 'crop')
                or cache.get_seq_length() != base_length):
            raise ValueError('Expected a croppable DynamicCache with the full prefix')
        del initial
        for tens in branch_order:
            tens_id = scheme['digit_ids'][tens]
            tens_prefix = base_ids + [tens_id]
            if mode == 'cached':
                _restore_cache(cache, base_length)
                before = cache.get_seq_length()
                if before != base_length:
                    raise AssertionError('Failed to restore common cache prefix')
                output = forward([tens_id], cache)
                cache = output.past_key_values
                after = cache.get_seq_length()
                if after != base_length + 1:
                    raise AssertionError('Incorrect tens-branch cache length')
                cache_events.append(dict(node=tens, before=before, after=after))
            else:
                output = forward(tens_prefix)
            node_scores[tens] = distribution(output.logits, tens_prefix, digit_token_ids)
            del output
            if closed:
                for alias in [a for a in aliases if a[1] == tens]:
                    ones_id = scheme['digit_ids'][alias[2]]
                    ones_prefix = tens_prefix + [ones_id]
                    if mode == 'cached':
                        _restore_cache(cache, base_length + 1)
                        before = cache.get_seq_length()
                        if before != base_length + 1:
                            raise AssertionError('Failed to restore tens-branch prefix')
                        output = forward([ones_id], cache)
                        cache = output.past_key_values
                        after = cache.get_seq_length()
                        if after != base_length + 2:
                            raise AssertionError('Incorrect ones-branch cache length')
                        cache_events.append(dict(node=alias, before=before, after=after))
                    else:
                        output = forward(ones_prefix)
                    node_scores[alias] = distribution(output.logits, ones_prefix,
                                                       [scheme['closing_id']])
                    del output
        if cache is not None:
            _restore_cache(cache, base_length)
        del cache

    results = {}
    for name in ('raw', 'processed'):
        joints, closed_joints = {}, {}
        for alias in aliases:
            tens, ones = alias[1], alias[2]
            first = node_scores['common'][name]['log_probabilities'][str(scheme['digit_ids'][tens])]
            second = node_scores[tens][name]['log_probabilities'][str(scheme['digit_ids'][ones])]
            joints[alias] = first + second
            if closed:
                closed_joints[alias] = first + second + node_scores[alias][name][
                    'log_probabilities'][str(scheme['closing_id'])]
        results[name] = _summarize(joints)
        if closed:
            results['closed_' + name] = _summarize(closed_joints)
    expected_calls = 57 if closed else 7
    if counts['model_forward_calls'] != expected_calls:
        raise AssertionError('Unexpected physical model-forward count')
    return dict(schema='qwen-fixed-first-slot-choice-probe-v1', **results,
                fixed_prefix=scheme['prefix_text'], aliases=aliases,
                original_prompt_tokens=len(prompt_ids), fixed_prefix_tokens=len(scheme['prefix_ids']),
                closed=bool(closed), mode=mode, branch_order=branch_order,
                repetition_penalty=float(repetition_penalty),
                processed_distribution='Only HF RepetitionPenaltyLogitsProcessor; no other processors',
                arithmetic_dtype='torch.float32', model_dtype=str(next(model.parameters()).dtype),
                counts=counts, node_scores=node_scores, cache_events=cache_events,
                attention_audit=attention_audit, elapsed_seconds=time.perf_counter()-started,
                interpretation='Conditional first-item prefix probe; not free-list inclusion probability')

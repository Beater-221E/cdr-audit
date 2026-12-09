#!/usr/bin/env python3
"""CPU structural tests or explicit opt-in local-Qwen GPU numerical audit.

No target-label files are read. Existing frozen prompts are never modified.
GPU use must be coordinated with the parent experiment before --model is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from personal_rec.choice_probe import (build_choice_scheme, score_choices,
                                       validate_prompt_boundary)


def comparison(a, b):
    import math
    result = {}
    for group in ('raw', 'processed', 'closed_raw', 'closed_processed'):
        if group not in a or group not in b:
            continue
        x, y = a[group], b[group]
        aliases = list(x['probabilities'])
        result[group] = dict(
            max_log_joint_difference=max(abs(x['log_joint'][i]-y['log_joint'][i]) for i in aliases),
            max_probability_difference=max(abs(x['probabilities'][i]-y['probabilities'][i]) for i in aliases),
            probability_l1=sum(abs(x['probabilities'][i]-y['probabilities'][i]) for i in aliases),
            kl_a_b=sum(x['probabilities'][i] * (x['log_probabilities'][i]-y['log_probabilities'][i])
                       for i in aliases),
            mass_difference=abs(x['mass']-y['mass']))
    result['max_scored_raw_logit_difference'] = max(
        abs(v-b['node_scores'][node]['raw']['logits'][token])
        for node, scores in a['node_scores'].items() if node in b['node_scores']
        for token, v in scores['raw']['logits'].items())
    return result


def assert_small(diff, tolerance):
    for name in ('raw', 'processed', 'closed_raw', 'closed_processed'):
        if name in diff and diff[name]['max_log_joint_difference'] > tolerance:
            raise AssertionError(f'{name} log-joint difference exceeds {tolerance}: {diff}')


def test_case(model, ids, scheme, *, positions, layers, heads, closed, tolerance,
              include_effect=True):
    import math
    opts = dict(token_positions=positions, layers=layers, heads=heads,
                force_bias=True, repetition_penalty=1.05, closed=closed,
                audit_probabilities=True)
    baseline = score_choices(model, ids, scheme, delta=0., **opts)
    independent = score_choices(model, ids, scheme, delta=0., mode='independent', **opts)
    reverse = score_choices(model, ids, scheme, delta=0., branch_order=list('543210'), **opts)
    repeat = score_choices(model, ids, scheme, delta=0., **opts)
    differences = dict(cached_vs_independent=comparison(baseline, independent),
                       branch_order_reverse=comparison(baseline, reverse),
                       zero_sham_repeat=comparison(baseline, repeat))
    # Cache restoration and repeatability must hold even when full-prefill vs
    # cached kernels differ. Do not hide those differences behind a loose bound.
    assert_small(differences['branch_order_reverse'], min(tolerance, 1e-5))
    assert_small(differences['zero_sham_repeat'], min(tolerance, 1e-5))
    if tolerance <= 1e-4:
        assert_small(differences['cached_vs_independent'], tolerance)
    effect = None
    if include_effect:
        effect_options = dict(opts, closed=False)
        effect = score_choices(model, ids, scheme, delta=math.log(2), **effect_options)
        effect_reference = score_choices(model, ids, scheme, delta=math.log(2),
                                          mode='independent', **effect_options)
        differences['steered_cached_vs_independent'] = comparison(effect, effect_reference)
        if tolerance <= 1e-4:
            assert_small(differences['steered_cached_vs_independent'], tolerance)
        differences['steered_vs_matching_sham'] = comparison(effect, baseline)
    return dict(input_tokens=len(ids), selected_positions=positions, layers=layers,
                heads=heads, closed=closed, differences=differences,
                baseline=baseline, effect=effect,
                physical_forward_calls=sum(x['counts']['model_forward_calls'] for x in
                    ([baseline, independent, reverse, repeat] +
                     ([effect, effect_reference] if include_effect else []))),
                numerical_note='Cached-vs-independent differences are measured, not silently removed; only paired identical-path controls calibrate small effects.')


def main():
    import torch
    import transformers
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, help='Opt in to real local Qwen weights and CUDA')
    parser.add_argument('--tasks', type=Path, default=ROOT/'runs/feature_salience_v10/pilot_v1/tasks.json')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/feature_salience_v10/choice_probe_v11_smoke_cpu.json')
    parser.add_argument('--long-only', action='store_true')
    parser.add_argument('--short-only', action='store_true')
    args = parser.parse_args()
    if args.long_only and args.short_only:
        parser.error('Choose at most one of --long-only and --short-only')
    torch.manual_seed(20261109)
    torch.set_num_threads(2)
    report = dict(schema='choice-probe-v11-smoke-v1', labels_read=False,
                  frozen_files_modified=False, torch=torch.__version__,
                  transformers=transformers.__version__, cases={})
    if args.model is None:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=8192,
                            attention_dropout=0., tie_word_embeddings=False)
        config._attn_implementation = 'sdpa'
        model = Qwen2ForCausalLM(config).eval()
        aliases = [f'C{i:02d}' for i in range(1,51)]
        scheme = dict(aliases=aliases, prefix_text='["C', prefix_ids=[3,4],
                      digit_ids={str(i):10+i for i in range(10)}, closing_id=5,
                      alias_suffix_ids={a:[10+int(a[1]),10+int(a[2])] for a in aliases})
        ids = list(range(32))
        report['model'] = 'random tiny Qwen2; synthetic pipeline test only'
        report['cases']['tiny_closed'] = test_case(model, ids, scheme, positions=[4,7,12],
                              layers=[1], heads=[0], closed=True, tolerance=1e-5)
        equal = score_choices(model, ids, scheme, token_positions=[4,7,12],
                              layers=[1], heads=[0], repetition_penalty=1.)
        if equal['raw'] != equal['processed']:
            raise AssertionError('Penalty=1 must preserve raw distribution exactly')
        recorded = report['cases']['tiny_closed']['baseline']['node_scores']['common']
        penalty_errors = []
        prefix = ids + scheme['prefix_ids']
        for token, value in recorded['raw']['logits'].items():
            expected = (value*1.05 if value < 0 else value/1.05) if int(token) in prefix else value
            penalty_errors.append(abs(expected-recorded['processed']['logits'][token]))
        if max(penalty_errors) > 1e-6:
            raise AssertionError('Repetition penalty does not match the expected transform')
        report['penalty_transform_max_error'] = max(penalty_errors)
        report['penalty_one_is_identity'] = True
        report['extra_forward_calls_penalty_one'] = equal['counts']['model_forward_calls']
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('Real-model smoke requires explicit available CUDA')
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        scheme = build_choice_scheme(tokenizer)
        model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                    dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        report.update(model=str(args.model), gpu=torch.cuda.get_device_name(0),
                      scheme=scheme, generation_config=model.generation_config.to_dict())
        layer = model.config.num_hidden_layers-1
        if not args.long_only:
            prompt = tokenizer.apply_chat_template([
                {'role':'system','content':'Return a JSON array containing exactly ten distinct candidate aliases.'},
                {'role':'user','content':'Rank candidates C01 through C50. Return only the JSON array.'}],
                tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            report['short_boundary'] = validate_prompt_boundary(tokenizer, prompt, ids, scheme)
            report['cases']['short_closed'] = test_case(model, ids, scheme,
                positions=[8,9], layers=[layer], heads=[0], closed=True, tolerance=.5)
        if not args.short_only:
            tasks = json.loads(args.tasks.read_text())
            task = next(t for t in tasks if t['method']=='native_plain')
            report['tasks_sha256'] = hashlib.sha256(args.tasks.read_bytes()).hexdigest()
            report['long_request_id'] = task['request_id']
            report['long_boundary'] = validate_prompt_boundary(tokenizer, task['prompt'],
                                                                task['input_ids'], scheme)
            report['cases']['long_open'] = test_case(model, task['input_ids'], scheme,
                positions=task['token_positions'], layers=[layer], heads=[0],
                closed=False, tolerance=.5)
        report['peak_cuda_memory_allocated'] = torch.cuda.max_memory_allocated()
    report['status'] = 'completed_structural_tests; inspect recorded numerical_differences'
    report['source_sha256'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT/'personal_rec/choice_probe.py', Path(__file__))}
    report['total_physical_forward_calls'] = sum(v['physical_forward_calls'] for v in report['cases'].values()) + report.get('extra_forward_calls_penalty_one', 0)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(args.output),'cases':{
        k: {'input_tokens':v['input_tokens'],'differences':v['differences'],
            'physical_forward_calls':v['physical_forward_calls']}
        for k,v in report['cases'].items()}},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()

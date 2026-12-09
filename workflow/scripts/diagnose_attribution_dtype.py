#!/usr/bin/env python3
"""One-request numerical diagnostic; no study result metrics are computed."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:2')
    parser.add_argument('--model-path', default='data/models/Qwen2.5-7B-Instruct')
    parser.add_argument('--output', default='reports/attribution_v1/dtype_diagnostic.json')
    parser.add_argument('--request-index', type=int, default=0)
    parser.add_argument('--method', default='cf_minmax_none')
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from personal_rec.constrained import UniqueRankingGrammar
    cases = json.loads(Path('runs/attribution_v1/prepared/cases.json').read_text())
    case = next(c for c in cases if c['request_index'] == args.request_index and c['method'] == args.method)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    prompt = tok.apply_chat_template(case['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encoded = tok(prompt, return_tensors='pt', add_special_tokens=False)
    encoded = {k: v.to(args.device) for k, v in encoded.items()}
    n = encoded['input_ids'].shape[1]
    report = {'purpose': 'numerical diagnostic; first development request only; no relevance metrics',
              'request_id': case['request_id'], 'method': case['method'], 'device': args.device,
              'model_path': args.model_path, 'input_tokens': n, 'dtypes': {}}
    def stats(tensor):
        x = tensor.detach()
        finite = torch.isfinite(x)
        values = x[finite]
        return {'shape': list(x.shape), 'dtype': str(x.dtype), 'all_finite': bool(finite.all().item()),
                'nan_count': int(torch.isnan(x).sum().item()), 'inf_count': int(torch.isinf(x).sum().item()),
                'finite_min': float(values.min().item()) if values.numel() else None,
                'finite_max': float(values.max().item()) if values.numel() else None}
    for name, dtype in [('float16', torch.float16), ('bfloat16', torch.bfloat16)]:
        set_seed(2026)
        torch.backends.cuda.matmul.allow_tf32 = False
        started = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
                  torch_dtype=dtype, attn_implementation='eager').to(args.device).eval()
        with torch.inference_mode():
            output = model(**encoded, use_cache=False)
        result = {'first_step_logits': stats(output.logits[:, -1, :]),
                  'elapsed_load_and_forward_seconds': time.perf_counter()-started}
        del output
        if not result['first_step_logits']['all_finite']:
            layer_stats = []; handles = []
            def hook(label):
                def collect(module, inputs, outputs):
                    value = outputs[0] if isinstance(outputs, tuple) else outputs
                    layer_stats.append({'module': label, **stats(value)})
                return collect
            for label, module in model.named_modules():
                if label == 'model.embed_tokens' or label.endswith('.self_attn') or label.endswith('.mlp'):
                    handles.append(module.register_forward_hook(hook(label)))
            with torch.inference_mode():
                output = model(**encoded, use_cache=False)
            for handle in handles:
                handle.remove()
            result['layer_stats'] = layer_stats
            result['first_nonfinite_module'] = next((x for x in layer_stats if not x['all_finite']), None)
            del output
        else:
            grammar = UniqueRankingGrammar(tok, case['allowed_aliases'], 10)
            result['generation_logits'] = []
            def record_logits(module, inputs, outputs):
                result['generation_logits'].append(stats(outputs[:, -1, :]))
            handle = model.lm_head.register_forward_hook(record_logits)
            callback = grammar.prefix_allowed_tokens_fn(n)
            def record_prefix(batch_id, input_ids):
                try:
                    return callback(batch_id, input_ids)
                except ValueError:
                    ids = input_ids[n:].tolist()
                    result['failed_prefix'] = {'ids': ids, 'text': tok.decode(ids, skip_special_tokens=False)}
                    raise
            try:
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=grammar.max_new_tokens,
                              do_sample=False, num_beams=1, eos_token_id=grammar.eos_token_id,
                              pad_token_id=tok.pad_token_id, use_cache=True, repetition_penalty=1.,
                              prefix_allowed_tokens_fn=record_prefix)
                ids = output[0, n:].tolist()
                result['grammar_generation'] = {'valid_aliases': grammar.validate(ids),
                                               'output_tokens': len(ids), 'text': tok.decode(ids, skip_special_tokens=True)}
                del output
            except ValueError as exc:
                result['generation_error'] = str(exc)
            handle.remove()
        report['dtypes'][name] = result
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({'dtype': name, 'first_step_logits': result['first_step_logits'],
                          'first_nonfinite_module': result.get('first_nonfinite_module'),
                          'grammar_generation': result.get('grammar_generation')}, indent=2), flush=True)
        del model
        gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    main()

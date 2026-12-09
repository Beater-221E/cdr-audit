#!/usr/bin/env python3
"""Token-only checks for the frozen secondary reader; no outcome access."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.vendor'))
from transformers import AutoTokenizer
from personal_rec.constrained import UniqueRankingGrammar
from personal_rec.run import digest
model = ROOT.parent / 'driving-modality-interference/data/checkpoints/lmdrive/vicuna-7b-v1.5-16k'
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
template = ROOT / 'configs/verification_v5/vicuna_single_turn.jinja'
tokenizer.chat_template = template.read_text()
cases = json.loads((ROOT / 'runs/verification_v5/llm/prepared/cases.json').read_text())
selected = [case for case in cases if case['method'].startswith('v5_AB_')]
assert len(selected) == 3200
counts = defaultdict(dict)
limits = []
for case in selected:
    prompt = tokenizer.apply_chat_template(case['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    n = len(tokenizer.encode(prompt, add_special_tokens=False))
    grammar = UniqueRankingGrammar(tokenizer, case['allowed_aliases'], 10)
    counts[case['request_id']][case['method']] = n
    limits.append(n + grammar.max_new_tokens)
result = {'cases': len(selected), 'users': len({case['user_id'] for case in selected}),
          'cases_sha256': digest(cases), 'template_sha256': hashlib.sha256(template.read_bytes()).hexdigest(),
          'minimum_input_tokens': min(min(values.values()) for values in counts.values()),
          'maximum_input_tokens': max(max(values.values()) for values in counts.values()),
          'maximum_input_plus_output_allowance': max(limits), 'budget': 2400,
          'budget_violations': sum(n > 2400 for n in limits),
          'token_count_changed_by_permutation': sum(len(set(values.values())) != 1 for values in counts.values()),
          'model_loaded': False, 'outcomes_read': False}
assert len(counts) == 800 and all(len(values) == 4 for values in counts.values())
assert result['budget_violations'] == 0
assert result['token_count_changed_by_permutation'] == 0
out = ROOT / 'runs/verification_v5/smoke/vicuna_preflight.json'
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)

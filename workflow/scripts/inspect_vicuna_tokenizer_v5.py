#!/usr/bin/env python3
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.vendor'))
from transformers import AutoTokenizer
model = ROOT.parent / 'driving-modality-interference/data/checkpoints/lmdrive/vicuna-7b-v1.5-16k'
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
prompt = 'Rank candidates. USER: Return 10 IDs. ASSISTANT:'
values = {'expected': tokenizer.encode(prompt, add_special_tokens=True),
          'no_space': tokenizer.encode(tokenizer.bos_token + prompt, add_special_tokens=False),
          'space': tokenizer.encode(tokenizer.bos_token + ' ' + prompt, add_special_tokens=False)}
print(json.dumps({'class': type(tokenizer).__name__, 'ids': values,
                  'pieces': {key: tokenizer.convert_ids_to_tokens(value) for key, value in values.items()}}))

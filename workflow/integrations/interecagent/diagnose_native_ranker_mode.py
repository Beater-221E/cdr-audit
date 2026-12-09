"""Real-checkpoint inference mode diagnostic; no recommendation quality metrics."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import torch
from unirec.utils.general import load_model_freely
torch.set_num_threads(4)
torch.manual_seed(2024)
root = Path(__file__).resolve().parents[2]
model, _ = load_model_freely(str(root / 'third_party/artifacts/interecagent/resources/beauty_product/SASRec-SASRec.pth'), 'cpu')
inp = {'item_seq': torch.tensor([[1, 2]]), 'item_seq_len': torch.tensor([2], dtype=torch.int), 'item_id': torch.tensor(list(range(6, 26)))}
with torch.no_grad():
    training = model.training
    a, b = np.asarray(model.predict(inp)), np.asarray(model.predict(inp))
    model.eval()
    c, d = np.asarray(model.predict(inp)), np.asarray(model.predict(inp))
report = {'native_training': training, 'native_repeat_max_abs_diff': float(np.max(np.abs(a-b))), 'eval_repeat_max_abs_diff': float(np.max(np.abs(c-d))), 'native_scores': [a.tolist(), b.tolist()], 'eval_scores': [c.tolist(), d.tolist()], 'synthetic_history_ids': [1, 2], 'candidate_ids': list(range(6, 26)), 'quality_metrics': None}
out = root / 'reports/interecagent_reproduction/six_tool_validation_v1_ranker_mode.json'
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report), flush=True)

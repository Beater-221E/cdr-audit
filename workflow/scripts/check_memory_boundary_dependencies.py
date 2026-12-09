#!/usr/bin/env python3
"""Offline dependency check for the frozen memory-boundary reproduction."""
import argparse,hashlib,importlib,importlib.metadata,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.vendor'))
LOCK=ROOT/'configs/memory_boundary_v6_dependencies.json'
FILES=[
'runs/verification_v5/prepared/manifest.json','runs/verification_v5/prepared/requests.json',
'runs/verification_v5/prepared/train_events.json','runs/verification_v5/prepared/catalog.json',
'runs/verification_v5/prepared/heldout_users.json','runs/verification_v5/backend/DONE',
'runs/verification_v5/backend/cf.npz','runs/verification_v5/backend/checkpoint.pt',
'runs/verification_v5/backend/popularity.npy','runs/verification_v5/llm/prepared/content.npz',
'../llm4rec-bias-Integrated/src/llm4rec/cf/sasrec.py','personal_rec/cf.py','personal_rec/run.py','personal_rec/metrics.py']
for domain in ('Industrial_and_Scientific','Office_Products'):
    FILES.extend('../llm4rec-bias-Integrated/data/processed/amazon23/'+domain+'/'+name for name in ('interactions.jsonl','item_meta.json'))
PACKAGES={'numpy':'numpy','scipy':'scipy','scikit-learn':'sklearn','torch':'torch','transformers':'transformers','tokenizers':'tokenizers','matplotlib':'matplotlib'}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true',help='Create the initial lock once; refuses a changed existing lock.');a=p.parse_args()
    files=list(FILES)
    tokenizer=ROOT/'data/models/Qwen2.5-7B-Instruct'
    for name in ('tokenizer_config.json','tokenizer.json','special_tokens_map.json','vocab.json','merges.txt','added_tokens.json'):
        if (tokenizer/name).is_file():files.append('data/models/Qwen2.5-7B-Instruct/'+name)
    required=files+['configs/memory_boundary_v6_protocol.json','scripts/prepare_memory_boundary.py',
      'scripts/score_memory_boundary.py','scripts/prepare_memory_boundary_text.py','scripts/run_memory_boundary_api.py',
      'scripts/report_memory_boundary.py','reports/memory_boundary_v6/backend_analysis.py']
    missing=[name for name in required if not (ROOT/name).is_file()]
    if missing:raise FileNotFoundError('Required experiment dependencies missing: '+repr(missing))
    versions={name:importlib.metadata.version(name) for name in PACKAGES}
    for module in PACKAGES.values():importlib.import_module(module)
    sys.path.insert(0,str(ROOT/'../llm4rec-bias-Integrated/src'))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(tokenizer),local_files_only=True)
    assert tok.chat_template and tok.encode('Check reference evidence length.',add_special_tokens=False)
    current=dict(schema='memory-boundary-v6-dependencies-1',files={name:sha(ROOT/name) for name in files},package_versions=versions,
                 reference_tokenizer='Qwen2.5-7B-Instruct; selection length reference only',
                 sasrec='Existing sibling implementation and checkpoint; no fitting',
                 python=f'{sys.version_info.major}.{sys.version_info.minor}')
    if a.freeze:
        if LOCK.exists():assert json.loads(LOCK.read_text())==current,'Existing dependency lock differs; do not silently replace frozen inputs'
        else:LOCK.write_text(json.dumps(current,indent=2)+'\n')
    else:
        expected=json.loads(LOCK.read_text())
        mismatch=[name for name,h in expected['files'].items() if current['files'].get(name)!=h]
        if expected['package_versions']!=versions:mismatch.append('Python package versions')
        if expected['python']!=current['python']:mismatch.append('Python major/minor')
        if set(expected['files'])!=set(current['files']):mismatch.append('Tokenizer/dependency file set')
        assert not mismatch,'Frozen dependency mismatch: '+repr(mismatch)
    print(json.dumps(dict(status='passed',locked_files=len(files),package_versions=versions,tokenizer_loaded_locally=True,
                          sasrec_imported=True,model_weights_loaded=False,gpu_inference=False,network_calls=0,
                          dependency_lock=str(LOCK),protocol_sha256=sha(ROOT/'configs/memory_boundary_v6_protocol.json')),indent=2))
if __name__=='__main__':main()


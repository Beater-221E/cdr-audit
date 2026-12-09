#!/usr/bin/env python3
"""Independent CPU tokenizer check of 20 label-blind length-control cases."""
import hashlib,json,random,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from personal_rec.run import digest
def read(p):return json.loads((ROOT/p).read_text())
def main():
 from transformers import AutoTokenizer
 prepared=Path('runs/discovery_v3/length_control/prepared');cases=read(prepared/'cases.json');manifest=read(prepared/'manifest.json')
 aligned={(c['request_id'],c['method']):c for c in read('runs/discovery_v3/llm/prepared/reused_cases.json')}
 assert len(cases)==256 and digest(cases)==manifest['cases_sha256']
 sample=random.Random(2026110608).sample(cases,20);checks=0;records=[]
 tokenizers={name:AutoTokenizer.from_pretrained(str(ROOT/'data/models'/name),local_files_only=True) for name in ['Qwen2.5-3B-Instruct','Qwen2.5-7B-Instruct']}
 for c in sample:
  a=aligned[c['request_id'],c['aligned_method']]
  for key in ['visible_ids','visible_scores','allowed_aliases','alias_to_item','target_id']:
   assert c[key]==a[key],key;checks+=1
  assert c['messages'][0]==a['messages'][0] and c['memory_text']==a['memory_text']=='';checks+=1
  pre,new=c['messages'][1]['content'].split('\nCandidates:\n',1);oldpre,old=a['messages'][1]['content'].split('\nCandidates:\n',1)
  assert pre==oldpre;checks+=1
  newlines,oldlines=new.splitlines(),old.splitlines();assert len(newlines)==len(oldlines)==20;checks+=1
  lengths={}
  for name,tok in tokenizers.items():
   count=lambda s:len(tok.encode(s,add_special_tokens=False))
   p=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True);op=tok.apply_chat_template(a['messages'],tokenize=False,add_generation_prompt=True)
   assert count(p)==count(op)==c['prepared_input_tokens']==a['prepared_input_tokens'];checks+=1
   assert count(new)==c['candidate_payload_tokens'];checks+=1
   for j,(newline,oldline) in enumerate(zip(newlines,oldlines)):
    nh=newline.split(' | ',2);oh=oldline.split(' | ',2)
    assert nh[:2]==oh[:2];checks+=1
    assert nh[2].split()==['unknown']*c['filler_repetitions'][j];checks+=1
    end='\n' if j<19 else ''
    assert count(newline+end)==count(oldline+end);checks+=1
   lengths[name]={'aligned_input':count(op),'padded_input':count(p),'candidate_payload':count(new)}
  records.append({'request_id':c['request_id'],'method':c['method'],'input_tokens':lengths})
 report={'status':'passed','random_seed':2026110608,'sampled_cases':20,'total_prepared_cases':256,'assertions':checks,'sample_pair_counts':dict(Counter(c['method'] for c in sample)),'tokenizers':list(tokenizers),'records':records,'manifest_sha256':hashlib.sha256((ROOT/prepared/'manifest.json').read_bytes()).hexdigest(),'scope':'No outcome files or model inference used. Padding consists exclusively of repetitions of unknown; aliases/scores/order remain unchanged. Repetition count preserves original per-item token length, which can itself act as a metadata-related cue. This is a token-length control, not a guarantee of semantically neutral or information-free text.'}
 out=ROOT/'reports/discovery_v3/semantic/length_control_independent_audit.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

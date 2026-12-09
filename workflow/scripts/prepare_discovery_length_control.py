#!/usr/bin/env python3
"""Freeze a synthetic post-scan token-matched metadata control; no model inference."""
import argparse, hashlib, json, sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from personal_rec.run import digest
FILLER=" unknown"
def read(p):return json.loads(Path(p).read_text())
def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser()
    p.add_argument("--source",default="runs/discovery_v3/llm/prepared")
    p.add_argument("--output",default="runs/discovery_v3/length_control/prepared")
    a=p.parse_args();source=Path(a.source);out=Path(a.output)
    if (out/"manifest.json").exists():raise FileExistsError("Refusing to overwrite frozen preparation")
    tok=AutoTokenizer.from_pretrained(ROOT/"data/models/Qwen2.5-3B-Instruct",local_files_only=True)
    tok7=AutoTokenizer.from_pretrained(ROOT/"data/models/Qwen2.5-7B-Instruct",local_files_only=True)
    count=lambda s:len(tok.encode(s,add_special_tokens=False))
    assert tok.encode(FILLER,add_special_tokens=False)==tok7.encode(FILLER,add_special_tokens=False)
    assert len(tok.encode(FILLER,add_special_tokens=False))==1
    old=[c for c in read(source/"reused_cases.json") if c["method"].startswith("d2_") and c["metadata_mode"]=="aligned"]
    assert len(old)==256
    cases=[];records=[]
    for base in old:
        c=deepcopy(base);pair=c["order_source"]+c["score_source"]
        c.update(method=f"d2_{pair}_padded",experiment="D2Length",metadata_mode="padded",
                 synthetic_diagnostic=True,filler=FILLER)
        for key in ("reuse_run","reuse_method","metadata_item_mapping"):
            c.pop(key,None)
        prefix,payload=base["messages"][1]["content"].split("\nCandidates:\n",1)
        lines=payload.splitlines();newlines=[];record=[]
        assert len(lines)==20
        for j,line in enumerate(lines):
            alias,score,description=line.split(" | ",2)
            head=alias+" | "+score+" |"
            terminator="\n" if j<len(lines)-1 else ""
            original_description_tokens=count(" "+description)
            target=count(line+terminator)
            repeats=original_description_tokens
            for _ in range(8):
                neutral=head+FILLER*repeats
                actual=count(neutral+terminator)
                if actual==target:break
                repeats+=target-actual
                assert repeats>0
            assert actual==target
            assert count(FILLER*repeats)==repeats
            newlines.append(neutral)
            record.append({"position":j,"original_description_with_leading_space_tokens":original_description_tokens,
                           "neutral_description_tokens":repeats,"repeat_adjustment":repeats-original_description_tokens,
                           "original_row_with_original_terminator_tokens":target,
                           "neutral_row_with_original_terminator_tokens":actual})
        c["messages"][1]["content"]=prefix+"\nCandidates:\n"+"\n".join(newlines)
        prompt=tok.apply_chat_template(c["messages"],tokenize=False,add_generation_prompt=True)
        oldprompt=tok.apply_chat_template(base["messages"],tokenize=False,add_generation_prompt=True)
        assert count(prompt)==count(oldprompt)==base["prepared_input_tokens"]
        prompt7=tok7.apply_chat_template(c["messages"],tokenize=False,add_generation_prompt=True)
        assert prompt7==prompt
        assert len(tok7.encode(prompt7,add_special_tokens=False))==count(prompt)
        assert c["messages"][0]==base["messages"][0] and c["memory_text"]==""
        for key in ("visible_ids","allowed_aliases","alias_to_item","visible_scores","target_id"):
            assert c[key]==base[key]
        c.update(prepared_input_tokens=count(prompt),candidate_payload_tokens=count("\n".join(newlines)),
                 prompt_messages_sha256=digest(c["messages"]),aligned_method=base["method"],
                 aligned_prompt_messages_sha256=base["prompt_messages_sha256"],
                 filler_repetitions=[r["neutral_description_tokens"] for r in record])
        cases.append(c)
        records.append({"request_id":c["request_id"],"method":c["method"],"aligned_input_tokens":count(oldprompt),
                        "padded_input_tokens":count(prompt),"rows":record})
    assert Counter(c["method"] for c in cases)==Counter({f"d2_{p}_padded":64 for p in ("AA","AB","BA","BB")})
    protocol={
        "status":"Synthetic diagnostic specified after observing D1/D2 main and metadata-interaction results; not independent confirmation.",
        "filler":FILLER,"filler_token_id":tok.encode(FILLER,add_special_tokens=False)[0],
        "fixed":"Same candidates, aliases, numeric scores, display order, system prompt, request and no personal memory.",
        "matching":"Each candidate row including its original newline terminator has exactly the original token count. Complete serialized chat input is exactly matched for both readers.",
        "boundary_caveat":"Bare description token counts can differ by one because the original closing bracket merges with a newline whereas unknown does not. The recorded per-row adjustment corrects this BPE boundary effect; bare descriptions are not falsely described as exactly matched.",
        "remaining_confound":"The filler itself is new synthetic text, and per-item token lengths are preserved. This controls total length, not every effect of placeholder meaning, position or language.",
        "tests":"For each reader/metric: four padded-minus-aligned, four padded-minus-omitted, padded crossed-minus-matched, and its difference from aligned and omitted. One post-scan Holm family of 44 across both readers and both metrics."
    }
    manifest={"protocol":"discovery-v3-length-control","cases":len(cases),"cases_sha256":digest(cases),
              "source":str(source),"source_reused_cases_sha256":digest(read(source/"reused_cases.json")),
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "logical_cases_per_reader":256,"logical_total":512,"filler":FILLER,
              "row_adjustment_counts":dict(Counter(str(r["repeat_adjustment"]) for rec in records for r in rec["rows"])),
              "all_complete_input_counts_exact":True,"both_reader_tokenizers_checked":True}
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [("cases",cases),("matching_audit",records),("protocol",protocol),("manifest",manifest)]:
        (out/(name+".json")).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()

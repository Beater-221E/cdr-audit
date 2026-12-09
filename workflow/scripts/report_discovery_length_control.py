#!/usr/bin/env python3
"""Audited single-filler, exact-input-length post-scan control."""
import argparse, csv, hashlib, html, json, os, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"scripts"));sys.path.insert(0,str(ROOT/".vendor"))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".mplconfig"))
import numpy as np
from report_attribution import boot,holm,html_table
from personal_rec.run import digest
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar
READERS=("qwen3b","qwen7b")
PAIRS=("AA","AB","BA","BB")
METRICS=("ndcg_at_10","recall_at_10")
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def csvwrite(p,rows):
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ident(m):return {k:v for k,v in m.items() if k!="device"}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",default="runs/discovery_v3/length_control")
    p.add_argument("--baseline-report",default="reports/discovery_v3/llm")
    p.add_argument("--output",default="reports/discovery_v3/length_control")
    p.add_argument("--bootstrap-replicates",type=int,default=4000)
    a=p.parse_args();run=Path(a.run_dir);prepared=run/"prepared";out=Path(a.output);old=Path(a.baseline_report)
    required=[run/reader/f"shard_{shard}"/name for reader in READERS for shard in range(2)
              for name in ("DONE.json","results.json","config.json","calls.jsonl")]
    missing=[str(x) for x in required if not x.exists()]
    if missing:raise RuntimeError("Refusing partial outcomes: "+str(missing))
    from transformers import AutoTokenizer
    cases=read(prepared/"cases.json");manifest=read(prepared/"manifest.json");protocol=read(prepared/"protocol.json")
    assert len(cases)==256 and digest(cases)==manifest["cases_sha256"]
    case_index={(c["request_id"],c["method"]):c for c in cases};assert len(case_index)==256
    old_audit=read(old/"audit.json");assert old_audit["complete"]
    baseline=[r for r in read(old/"logical_results.json") if r["reader"] in READERS and r["method"].startswith("d2_")]
    assert len(baseline)==1536
    old_lookup={(r["reader"],r["request_id"],r["method"]):r for r in baseline}
    old_cases={(c["request_id"],c["method"]):c for c in read(Path(manifest["source"])/"reused_cases.json")}
    rows=[];costs={};files=[]
    for reader in READERS:
        tok=AutoTokenizer.from_pretrained(ROOT/"data/models"/("Qwen2.5-3B-Instruct" if reader=="qwen3b" else "Qwen2.5-7B-Instruct"),local_files_only=True)
        physical={};found=set()
        for shard in range(2):
            path=run/reader/f"shard_{shard}"
            cfg=read(path/"config.json");done=read(path/"DONE.json");data=read(path/"results.json")
            assert cfg["cases_sha256"]==manifest["cases_sha256"]
            assert ident(cfg["model"])==old_audit["model_identities"][reader]
            assert cfg["model"]["dtype"]=="torch.bfloat16"
            assert len(data)==done["rows"]==128 and done["users"]==32
            assert done["actual_calls"]==sum(not r["cache_hit"] for r in data)
            ledger={}
            for line in (path/"calls.jsonl").read_text().splitlines():
                if not line:continue
                call=json.loads(line);cid=call["call_id"]
                if cid in ledger:assert ledger[cid]==call
                ledger[cid]=call
            for cid,call in ledger.items():
                physical[shard,cid]=call
                assert call["model_identity"]==cfg["model"]
            for result in data:
                key=result["request_id"],result["method"];assert key not in found;found.add(key)
                c=case_index[key];base=old_cases[c["request_id"],c["aligned_method"]]
                for field in ("visible_ids","allowed_aliases","alias_to_item","visible_scores","target_id","user_id"):
                    assert result[field]==c[field]==base[field]
                assert result["reader"]==reader and result["status"]=="ok"
                call=read(path/"call_cache"/(result["call_id"]+".json"))
                assert call==ledger[result["call_id"]]
                prompt=tok.apply_chat_template(c["messages"],tokenize=False,add_generation_prompt=True)
                assert call["prompt"]==prompt
                assert call["call_id"]==digest([prompt,sorted(c["allowed_aliases"]),cfg["model"],call["grammar_version"]])
                assert len(tok.encode(prompt,add_special_tokens=False))==result["input_tokens"]==call["input_tokens"]==c["prepared_input_tokens"]
                assert result["input_tokens"]==old_lookup[reader,c["request_id"],c["aligned_method"]]["input_tokens"]
                assert len(call["output_token_ids"])==result["output_tokens"]==call["output_tokens"]
                assert call["token_source"]=="tokenizer_actual"
                grammar=UniqueRankingGrammar(tok,c["allowed_aliases"],10);grammar.validate(call["output_token_ids"])
                assert grammar.version==call["grammar_version"]==result["grammar_version"]
                aliases=json.loads(call["text"]);assert aliases==result["output_aliases"]
                assert [c["alias_to_item"][alias] for alias in aliases]==result["ranking"]
                for metric,value in ranking_metrics(result["ranking"],c["target_id"],10).items():
                    assert abs(result[metric]-value)<1e-12
                assert result["total_tokens"]==result["input_tokens"]+result["output_tokens"]<=result["budget"]
                rows.append(result)
            files.append({"path":str(path),"results_sha256":hashlib.sha256((path/"results.json").read_bytes()).hexdigest(),
                          "ledger_sha256":hashlib.sha256((path/"calls.jsonl").read_bytes()).hexdigest(),
                          "physical_calls":len(ledger),"cache_hits":sum(r["cache_hit"] for r in data)})
        assert found==set(case_index)
        costs[reader]={"new_logical_rows":256,"new_physical_calls":len(physical),
                       "input_tokens":sum(c["input_tokens"] for c in physical.values()),
                       "output_tokens":sum(c["output_tokens"] for c in physical.values()),
                       "policy":"Deduplicate calls.jsonl within each shard; old baselines excluded."}
    assert len(rows)==512 and Counter((r["reader"],r["method"]) for r in rows)==Counter({(reader,f"d2_{pair}_padded"):64 for reader in READERS for pair in PAIRS})
    allrows=rows+baseline
    lookup={(r["reader"],r["request_id"],r["method"]):r for r in allrows}
    assert len(lookup)==len(allrows)==2048
    ids=sorted({r["request_id"] for r in rows});assert len(ids)==64
    summary=[]
    for reader in READERS:
        for pair in PAIRS:
            for mode in ("aligned","omitted","permuted","padded"):
                method=f"d2_{pair}_{mode}";part=[lookup[reader,rid,method] for rid in ids]
                s={"reader":reader,"source_pair":pair,"metadata_mode":mode,"method":method,"users":64}
                for metric in METRICS:
                    b=boot([r[metric] for r in part],a.bootstrap_replicates,f"length-summary:{reader}:{method}:{metric}")
                    s[metric]=b["mean"];s[metric+"_ci_low"]=b["ci_low"];s[metric+"_ci_high"]=b["ci_high"]
                for k in ("input_tokens","output_tokens","total_tokens"):
                    s[k]=float(np.mean([r[k] for r in part]))
                summary.append(s)
    contrasts=[]
    for reader in READERS:
        definitions=[]
        for pair in PAIRS:
            for ref in ("aligned","omitted"):
                definitions.append((f"{pair}_padded_minus_{ref}",{f"d2_{pair}_padded":1,f"d2_{pair}_{ref}":-1}))
        crossed={f"d2_{pair}_padded":(.5 if pair in ("AB","BA") else -.5) for pair in PAIRS}
        definitions.append(("padded_crossed_minus_matched",crossed))
        for ref in ("aligned","omitted"):
            terms=dict(crossed)
            terms.update({f"d2_{pair}_{ref}":(-.5 if pair in ("AB","BA") else .5) for pair in PAIRS})
            definitions.append((f"crossed_minus_matched_padded_minus_{ref}",terms))
        for name,terms in definitions:
            for metric in METRICS:
                c={"reader":reader,"contrast":name,"metric":metric,"terms":terms,
                   "family":"post_scan_single_filler_length_control_44","family_size":44}
                values=[sum(w*lookup[reader,rid,m][metric] for m,w in terms.items()) for rid in ids]
                c.update(boot(values,a.bootstrap_replicates,json.dumps(c,sort_keys=True),True));contrasts.append(c)
    assert len(contrasts)==44;holm(contrasts)
    audit={"complete":True,"status":"Post-scan synthetic length diagnostic on the same inspected64, not independent confirmation.",
           "new_logical_rows":512,"reused_baseline_rows":1536,"new_physical_calls":sum(v["new_physical_calls"] for v in costs.values()),
           "new_input_tokens":sum(v["input_tokens"] for v in costs.values()),"new_output_tokens":sum(v["output_tokens"] for v in costs.values()),
           "new_writer_calls":0,"whole_chat_tokens_exact_per_request":True,"both_reader_tokenizers_verified":True,
           "cases_sha256":manifest["cases_sha256"],"source_main_audit_sha256":hashlib.sha256((old/"audit.json").read_bytes()).hexdigest(),
           "source_main_results_sha256":hashlib.sha256((old/"logical_results.json").read_bytes()).hexdigest(),
           "report_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"files":files,
           "row_adjustment_counts":manifest["row_adjustment_counts"],"limits":protocol}
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"summary.json",summary);csvwrite(out/"summary.csv",summary);dump(out/"contrasts.json",contrasts)
    dump(out/"costs.json",costs);dump(out/"audit.json",audit)
    dump(out/"logical_results.json",[{k:r[k] for k in ("reader","request_id","method","ranking","ndcg_at_10","recall_at_10","input_tokens","output_tokens","total_tokens")} for r in allrows])
    render(out,summary,contrasts,audit,a)
    print(json.dumps({"audit":{k:audit[k] for k in ("complete","new_physical_calls","new_input_tokens","new_output_tokens","row_adjustment_counts")},
                      "means":[{k:s[k] for k in ("reader","source_pair","metadata_mode","ndcg_at_10","recall_at_10","input_tokens")} for s in summary if s["metadata_mode"]=="padded"],
                      "interactions":[c for c in contrasts if "crossed_minus_matched" in c["contrast"]]},ensure_ascii=False,indent=2))

def render(out,summary,contrasts,audit,args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,7),sharex=True,sharey=True)
    for ax,reader in zip(axes,READERS):
        cs=[c for c in contrasts if c["reader"]==reader and c["metric"]=="ndcg_at_10"]
        for j,c in enumerate(cs):
            ax.errorbar(c["mean"],j,xerr=[[max(0,c["mean"]-c["ci_low"])],[max(0,c["ci_high"]-c["mean"])]],fmt="o",capsize=3,color="#087e8b")
        ax.set_yticks(range(len(cs)),[c["contrast"] for c in cs]);ax.axvline(0,color="gray",ls="--")
        ax.set_title(reader);ax.set_xlabel("Paired sampled NDCG@10 change");ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis();fig.suptitle("Synthetic fixed-filler length control: post-scan 64-user diagnostic");fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(out/("effects."+ext),bbox_inches="tight",dpi=210)
    plt.close(fig)
    body='<html lang="zh-CN"><meta charset="utf-8"><title>候选文本长度控制</title><style>body{max-width:1250px;margin:35px auto;padding:20px;font:15px/1.6 system-ui}table{border-collapse:collapse;font-size:12px}th,td{padding:7px;border-bottom:1px solid #ddd}.scroll{overflow:auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>候选文本长度控制：事后合成诊断</h1>'
    body+='<p>固定单一占位token“ unknown”，不尝试多个版本选优。保留候选身份、数值分数、显示顺序、换行、请求和system prompt。每条候选在真实提示中的行贡献及完整chat输入token数均与aligned逐请求精确相等；原描述末尾与换行的BPE合并使裸描述token数通常需少1个，逐行差值记录在matching_audit.json，不能声称裸描述也精确相等。</p>'
    body+='<p>512条新逻辑结果，实际调用'+str(audit["new_physical_calls"])+'次；无新writer。该实验在看过前序结果后提出，仍用已观察64人。一个新Holm家族包括两reader×两指标×11比较，共44项，不改变旧124项或前序8项家族。所有CI是用户配对bootstrap边际95%区间，未作同时覆盖校正。</p>'
    body+=html_table(summary,[(k,k) for k in ("reader","source_pair","metadata_mode","ndcg_at_10","recall_at_10","input_tokens","output_tokens")])
    cs=[dict(c,interval=f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}]") for c in contrasts]
    body+='<img src="effects.png" alt="Length-control paired effects">'+html_table(cs,[(k,k) for k in ("reader","contrast","metric","mean","interval","p_holm")])
    body+='<p>padded−omitted比较在没有真实候选描述时增加占位上下文的影响；padded−aligned固定总token，比较真实描述与合成占位。占位本身也可能影响行为，且保留每个item原描述长度。该对照不能替代permuted条件关于正确语义对齐的证据，也不能识别LLM内部计算。</p><pre>'
    body+=html.escape(f"python scripts/prepare_discovery_length_control.py\nbash scripts/launch_discovery_v3.sh {args.run_dir}\npython scripts/report_discovery_length_control.py --run-dir {args.run_dir} --baseline-report {args.baseline_report} --output {args.output}")
    body+='</pre><p><a href="summary.csv">结果CSV</a> · <a href="contrasts.json">44项比较</a> · <a href="audit.json">审计</a> · <a href="costs.json">成本</a></p></html>'
    (out/"results.html").write_text(body)
if __name__=="__main__":main()

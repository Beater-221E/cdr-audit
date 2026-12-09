#!/usr/bin/env python3
"""Exploratory paired analysis; no inference, labels only used after generation."""
import argparse
import collections
import hashlib
import html
import json
import math
from pathlib import Path
import random
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("no_text", "recent_history_titles")
METHODS = ("CF_direct",) + ARMS
METRICS = ("ndcg_at_10", "recall_at_10")
TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")


def quality(sequence, target):
    rank = next((i + 1 for i, x in enumerate(sequence[:10]) if x == target), None)
    return dict(ndcg_at_10=1 / math.log2(rank + 1) if rank else 0.0,
                recall_at_10=float(rank is not None))


def decompose(c, a0, at):
    d = dict(text_delta=at-a0, below_CF=min(at,c)-min(a0,c),
             above_CF=max(at-c,0)-max(a0-c,0))
    assert math.isclose(d["text_delta"], d["below_CF"]+d["above_CF"], abs_tol=1e-12)
    return d


def estimate(values, draws):
    if not values:
        return dict(n=0, mean=None, ci95=None)
    boot = sorted(sum(values[i] for i in draw)/len(draw) for draw in draws)
    def q(p):
        pos=(len(boot)-1)*p
        a,b=math.floor(pos),math.ceil(pos)
        return boot[a]+(boot[b]-boot[a])*(pos-a)
    return dict(n=len(values), mean=statistics.mean(values), ci95=[q(.025),q(.975)],
                positive=sum(x>1e-12 for x in values),
                negative=sum(x< -1e-12 for x in values),
                zero=sum(abs(x)<=1e-12 for x in values),
                positive_mean_contribution=sum(max(x,0) for x in values)/len(values),
                negative_mean_contribution=sum(min(x,0) for x in values)/len(values))


def valid_usage(v):
    return (isinstance(v,dict) and all(type(v.get(k)) is int and v[k]>=0 for k in TOKENS)
            and v["total_tokens"]==v["prompt_tokens"]+v["completion_tokens"])


def ledger_costs(events, ledger, run_id, cases):
    calls, terminal, errors = {}, set(), set()
    for e in events:
        if e.get("run_id") != run_id:
            continue
        cid=e.get("client_call_id")
        if e.get("event")=="llm_client_start":
            assert cid and cid not in calls
            assert e["request_id"] in cases
            calls[cid]=(e["request_id"],e.get("stage"))
        elif e.get("event") in ("llm_client_end","llm_client_error"):
            terminal.add(cid)
            if e["event"]=="llm_client_error":
                errors.add(cid)
    physical, delivery = collections.defaultdict(list), []
    seen, orphans, ignored = set(), [], 0
    for row in ledger:
        if row.get("client_run_id")!=run_id:
            ignored+=1
            continue
        if row.get("record_type")=="delivery":
            delivery.append(row)
            continue
        assert row.get("record_type")=="physical_completion", "Unknown ledger schema"
        pid,cid=row.get("request_id"),row.get("client_call_id")
        assert pid and pid not in seen, "Duplicate physical completion"
        seen.add(pid)
        if cid not in calls:
            orphans.append({k:row.get(k) for k in ("request_id","client_call_id","usage")})
        else:
            physical[cid].append(row)
    result={}
    for case in sorted(cases):
        ids=[cid for cid,(c,_) in calls.items() if c==case]
        rows=[r for cid in ids for r in physical[cid]]
        known=[r for r in rows if valid_usage(r.get("usage"))]
        missing=[cid for cid in ids if not physical[cid]]
        pending=[cid for cid in ids if cid not in terminal]
        unknown=len(rows)-len(known)
        complete=not (missing or pending or unknown or orphans)
        totals={k:sum(r["usage"][k] for r in known) for k in TOKENS}
        stages={}
        for stage in sorted({str(calls[cid][1]) for cid in ids}):
            sr=[r for cid in ids if str(calls[cid][1])==stage
                for r in physical[cid] if valid_usage(r.get("usage"))]
            stages[stage]={k:sum(r["usage"][k] for r in sr) for k in TOKENS}
        result[case]=dict(usage_complete=complete, exact_usage=totals if complete else None,
            known_usage_lower_bound=totals, logical_calls=len(ids), physical_requests=len(rows),
            physical_retries=sum(max(len(physical[cid])-1,0) for cid in ids),
            physical_errors=sum(r.get("status")!="ok" for r in rows),
            unknown_usage_physical_requests=unknown, missing_physical_calls=missing,
            nonterminal_client_calls=pending, client_error_calls=sum(cid in errors for cid in ids),
            delivery_failures=sum(r.get("client_call_id") in ids for r in delivery),
            known_usage_by_stage=stages)
    audit=dict(run_id=run_id, matched_logical_calls=len(calls), matched_physical_requests=len(seen),
               delivery_records_not_added_to_tokens=len(delivery),
               ignored_other_run_or_probe_records=ignored, unattributed_physical_records=orphans,
               authority="server physical_completion usage, including generated stop/EOS tokens",
               unknown_policy="Exact totals null if incomplete; known sums are lower bounds, not zero imputations.")
    return result,audit


def posthoc_aliases(row):
    """Separate post hoc format audit; never extract arbitrary prose aliases."""
    if row["rank"]["aliases"] and not row["rank"].get("format_errors"):
        return list(row["rank"]["aliases"]), "original_parser"
    text=row["response"].strip()
    fence=re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\n?```",text,flags=re.I)
    body=fence.group(1).strip() if fence else text
    if re.fullmatch(r"\[\s*C\d{2,3}(?:\s*,\s*C\d{2,3})*\s*\]",body):
        return re.findall(r"C\d{2,3}",body), "posthoc_whole_unquoted_alias_array"
    aliases=[]
    for line in text.splitlines():
        match=re.match(r"^\s*\[(C\d{2,3})\](?:\s|$)",line)
        if match:
            aliases.append(match.group(1))
        elif re.search(r"\bC\d{2,3}\b",line):
            return [], "rejected_ambiguous_alias_in_nonlist_prose"
    return (aliases,"posthoc_ten_line_leading_bracket_aliases") if len(aliases)==10 else ([],"not_recovered")


def inspect(row, req, state, target):
    aliases=row["rank"]["aliases"]
    assert all(a is None or isinstance(a,str) for a in aliases)
    reverse={v:k for k,v in req["candidate_aliases"].items()}
    cf=state["full"]["ranking"]
    exposed,bad_maps=set(),[]
    for i,call in enumerate(row["map_calls"]):
        ids,names=call["item_ids"],call["aliases"]
        exposed.update(names)
        if (len(ids)>10 or ids!=cf[:len(ids)] or
            names!=[req["candidate_aliases"][item] for item in ids]):
            bad_maps.append(i)
    for call in row["rank_tool_calls"]:
        assert call["ranking"]==cf
        assert call["raw_scores"]==[state["full"]["raw_scores"][i] for i in cf]
    list_valid=(len(aliases)==10 and len(set(aliases))==10 and
                all(a in reverse and a in exposed for a in aliases) and
                not row["rank"].get("format_errors"))
    names=[x["tool"] for x in row["native_tracker"]]
    r,m="1. Fixed Behavior Ranking Tool","Candidate Map Tool"
    rank_first=r in names and m in names and names.index(r)<names.index(m)
    top={req["candidate_aliases"][i] for i in cf[:10]}
    outside=exposed-top
    valid=bool(not row.get("error") and list_valid and rank_first and not bad_maps and not outside)
    assert valid==row["valid_protocol_and_list"]
    assert rank_first==row["rank_before_map"]
    assert bool(bad_maps)==row["map_sequence_violation"]
    assert sorted(outside)==row["exposure_outside_cf_top10"]
    assert len(exposed)==row["exposed_unique_count"]
    raw=quality([reverse.get(a) for a in aliases],target)
    strict={k:v if valid else 0.0 for k,v in raw.items()}
    if valid:
        assert set(aliases)==top
        assert raw["recall_at_10"]==quality(cf,target)["recall_at_10"]
    for k in METRICS:
        assert math.isclose(raw[k],row["quality"][k],abs_tol=1e-12)
    recent=[e["item_id"] for _,e in sorted(enumerate(req["history"]),
            key=lambda z:(float(z[1]["timestamp"]),z[0]))[-10:]]
    assert row["memory_history_ids"]==([] if row["arm"]=="no_text" else recent)
    assert row["memory_scope"]=="target_domain_only"
    assert row["arm"]!="no_text" or row["text_memory"]==""
    recovered,rule=posthoc_aliases(row)
    protocol_ok=bool(not row.get("error") and rank_first and not bad_maps and not outside)
    recovered_valid=bool(protocol_ok and len(recovered)==10 and len(set(recovered))==10
                         and all(a in reverse and a in exposed for a in recovered))
    recovered_ids=[reverse.get(a) for a in recovered]
    recovered_q=quality(recovered_ids,target) if recovered_valid else {k:0.0 for k in METRICS}
    if valid:
        failure="none"
    elif row.get("error"):
        failure="runtime_or_transport_exception"
    elif not rank_first or not row["rank_tool_calls"] or not row["map_calls"]:
        failure="planner_or_tool_execution"
    elif bad_maps or outside:
        failure="tool_protocol_or_exposure"
    else:
        failure="reader_serialization_or_list_format"
    return dict(raw=raw,strict=strict,valid=int(valid),list_valid=int(list_valid),
        exposed_unique=len(exposed),returned_unique_at10=len({a for a in aliases[:10] if a in reverse}),
        map_sequence_violation=bool(bad_maps),exposure_outside_CF_top10=sorted(outside),
        target_exposed=req["candidate_aliases"][target] in exposed,
        client_success_usage_diagnostic=row.get("usage"),failure_attribution=failure,
        invalid_response_verbatim=row["response"] if not valid else None,
        original_parser_order_equals_CF_top10=aliases==[req["candidate_aliases"][i] for i in cf[:10]],
        posthoc_serialization_audit=dict(rule=rule,aliases=recovered,item_ids=recovered_ids,
            exactly10_unique_legal_exposed=recovered_valid,protocol_without_format_ok=protocol_ok,
            order_equals_CF_top10=recovered_valid and recovered_ids==cf[:10],quality=recovered_q,
            recovered_originally_invalid=bool(recovered_valid and not valid)))

def summarize(users, repeats, seed):
    n=len(users)
    if not n:
        return dict(n_users=0,methods={},paired={})
    rng=random.Random(seed)
    draws=[[rng.randrange(n) for _ in range(n)] for _ in range(repeats)]
    est=lambda x:estimate(x,draws)
    out=dict(n_users=n,methods={},paired={},
             subgroup_note="Descriptive reused users; small-n intervals may be discrete or degenerate.")
    for method in METHODS:
        cells=[u["methods"][method] for u in users]
        ms={"quality":{policy:{k:est([c[policy][k] for c in cells]) for k in METRICS}
                       for policy in ("strict","raw")}}
        for key in ("valid","list_valid","exposed_unique","returned_unique_at10"):
            ms[key]=est([c[key] for c in cells])
        costs=[c["cost"] for c in cells]
        complete=all(c["usage_complete"] for c in costs)
        ms["tokens"]=dict(complete=complete,users_with_unknown_cost=sum(not c["usage_complete"] for c in costs))
        for k in TOKENS:
            e=est([c["known_usage_lower_bound"][k] for c in costs])
            ms["tokens"][k]=e if complete else None
            ms["tokens"]["known_"+k+"_lower_bound"]=e
        ms["cost_events"]={k:sum(c.get(k,0) for c in costs) for k in
            ("physical_requests","physical_retries","physical_errors","unknown_usage_physical_requests","delivery_failures")}
        out["methods"][method]=ms
    for policy in ("strict","raw"):
        p=dict(decomposition={},contrasts={},recall_transitions={})
        for metric in METRICS:
            ts=[tuple(u["methods"][m][policy][metric] for m in METHODS) for u in users]
            parts=[decompose(*t) for t in ts]
            p["decomposition"][metric]={k:est([v[k] for v in parts]) for k in parts[0]}
            for name,i,j in (("text_minus_no_text",2,1),("text_minus_CF",2,0),("no_text_minus_CF",1,0)):
                p["contrasts"].setdefault(name,{})[metric]=est([t[i]-t[j] for t in ts])
        for c in (0,1):
            for a0 in (0,1):
                for at in (0,1):
                    key=f"CF{c}_no_text{a0}_text{at}"
                    p["recall_transitions"][key]=sum(
                        tuple(int(u["methods"][m][policy]["recall_at_10"]) for m in METHODS)==(c,a0,at)
                        for u in users)
        assert sum(p["recall_transitions"].values())==n
        out["paired"][policy]=p
    complete=all(u["methods"][m]["cost"]["usage_complete"] for u in users for m in ARMS)
    out["paired"]["text_minus_no_text_tokens"]={"complete":complete,**{
        k:est([u["methods"][ARMS[1]]["cost"]["known_usage_lower_bound"][k]-
               u["methods"][ARMS[0]]["cost"]["known_usage_lower_bound"][k] for u in users])
          if complete else None for k in TOKENS}}
    out["posthoc_serialization_audit"]={"by_arm":{},"paired_text_minus_no_text":{}}
    for arm in ARMS:
        cells=[u["methods"][arm] for u in users]
        semantic=[c["posthoc_serialization_audit"] for c in cells]
        out["posthoc_serialization_audit"]["by_arm"][arm]={
            "n":n,"valid_explicit_sequences":sum(x["exactly10_unique_legal_exposed"] for x in semantic),
            "recovered_originally_invalid":sum(x["recovered_originally_invalid"] for x in semantic),
            "order_equals_CF_top10":sum(x["order_equals_CF_top10"] for x in semantic),
            "originally_valid_order_equals_CF":sum(c["valid"] and c["original_parser_order_equals_CF_top10"] for c in cells),
            "failure_attribution":dict(collections.Counter(c["failure_attribution"] for c in cells)),
            "quality":{k:est([x["quality"][k] for x in semantic]) for k in METRICS}}
    for k in METRICS:
        out["posthoc_serialization_audit"]["paired_text_minus_no_text"][k]=est([
            u["methods"][ARMS[1]]["posthoc_serialization_audit"]["quality"][k]-
            u["methods"][ARMS[0]]["posthoc_serialization_audit"]["quality"][k] for u in users])
    return out


def render(report):
    esc=html.escape
    def fmt(v):
        return "unknown" if v is None else f'{v["mean"]:.4f} [{v["ci95"][0]:.4f}, {v["ci95"][1]:.4f}]'
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'><title>Exploratory fixed-candidate pilot</title>",
        "<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:8px;text-align:left}pre{white-space:pre-wrap}</style>",
        "<h1>Exploratory fixed-candidate Agent pilot</h1>",
        "<p>Reused users; no significance or independent-confirmation claim. Brackets are paired user-bootstrap percentile 95% intervals. Primary quality assigns invalid outputs zero. Raw metrics retain actual positions without repair.</p>"]
    audit=report["groups"]["all"]["posthoc_serialization_audit"]
    matched=sum(v["order_equals_CF_top10"] for v in audit["by_arm"].values())
    total=sum(v["n"] for v in audit["by_arm"].values())
    parts.append(f"<p><strong>Separate post hoc format audit: {matched}/{total} outputs express exactly the CF top10 order.</strong> This audit recognizes only explicit alias sequences; it does not change frozen strict/raw scores. When all orders agree, a strict-score difference is format acceptance, not observed preference-ranking loss.</p>")
    parts.append("<p>"+esc(report["posthoc_serialization_audit"]["reader_adapter_limitation"])+"</p>")
    parts.append("<details><summary>Post hoc format-normalized metrics and failure attribution</summary><pre>"+esc(json.dumps(audit,indent=2))+"</pre></details>")
    for name,g in report["groups"].items():
        parts.append(f'<h2>{esc(name)} (n={g["n_users"]})</h2>')
        if not g["n_users"]:
            continue
        parts.append("<table><tr><th>Method</th><th>Strict NDCG10</th><th>Strict Recall10</th><th>Post hoc NDCG10</th><th>Post hoc Recall10</th><th>Valid rate</th><th>Input tokens/request</th><th>Output tokens/request</th><th>LLM exposure</th></tr>")
        for m,r in g["methods"].items():
            semantic=r["quality"]["strict"] if m=="CF_direct" else g["posthoc_serialization_audit"]["by_arm"][m]["quality"]
            cells=[m,fmt(r["quality"]["strict"]["ndcg_at_10"]),fmt(r["quality"]["strict"]["recall_at_10"]),
                fmt(semantic["ndcg_at_10"]),fmt(semantic["recall_at_10"]),fmt(r["valid"]),fmt(r["tokens"]["prompt_tokens"]),
                fmt(r["tokens"]["completion_tokens"]),fmt(r["exposed_unique"])]
            parts.append("<tr>"+"".join("<td>"+esc(x)+"</td>" for x in cells)+"</tr>")
        parts.append("</table>")
        d=g["paired"]["strict"]["decomposition"]["ndcg_at_10"]
        parts.append("<p>Text minus no-text NDCG: "+esc(fmt(d["text_delta"]))+
            "; change below CF: "+esc(fmt(d["below_CF"]))+"; change above CF: "+
            esc(fmt(d["above_CF"]))+". Signed components add per user; negative effects are retained.</p>")
    parts.append("<h2>Original format-failure responses</h2>")
    for user in report["per_user"]:
        for arm in ARMS:
            text=user["methods"][arm]["invalid_response_verbatim"]
            if text is not None:
                parts.append("<details><summary>"+esc(user["request_id"]+" / "+arm)+"</summary><pre>"+esc(text)+"</pre></details>")
    parts.extend(["<h2>Limits</h2><p>"+esc(report["recall_ceiling"]["explanation"])+"</p>",
        "<p>"+esc(report["memory_and_latency_scope"])+"</p>",
        "<p>Server physical ledger is the cost authority. Retries count; delivery records are not additional generation. Unknown usage is not zero. Other runs, probes and native-smoke calls are excluded.</p>",
        "<h2>Cost audit</h2><pre>"+esc(json.dumps(report["server_cost_audit"],indent=2))+"</pre>",
        "<h2>Recall transitions (strict)</h2><pre>"+
        esc(json.dumps(report["groups"]["all"]["paired"]["strict"]["recall_transitions"],indent=2))+"</pre>",
        "<p>All signed contrasts, raw/strict metrics, subgroups and per-user records are in results.json.</p></html>"])
    return "\n".join(parts)


def self_test():
    empty=dict(aliases=[],format_errors=["unrecognized"])
    assert posthoc_aliases(dict(rank=empty,response="```json\n[C02, C01]\n```"))[0]==["C02","C01"]
    assert posthoc_aliases(dict(rank=empty,response="I mention C01 in prose, not a list."))[0]==[]
    lines="\n".join(f"[C{i:02d}] item" for i in range(1,11))
    assert posthoc_aliases(dict(rank=empty,response="Explanation\n"+lines))[0]==[f"C{i:02d}" for i in range(1,11)]
    assert quality([None,"t"],"t")["ndcg_at_10"]==1/math.log2(3)
    for vals in ((.5,.2,.7),(.5,.7,.2),(0,0,1),(1,0,1),(1,1,0)):
        decompose(*vals)
    events=[dict(run_id="r",request_id="u:no_text",event="llm_client_start",client_call_id="c",stage="reader"),
            dict(run_id="r",request_id="u:no_text",event="llm_client_end",client_call_id="c")]
    usage=dict(prompt_tokens=10,completion_tokens=3,total_tokens=13)
    ledger=[dict(record_type="physical_completion",client_run_id="r",client_call_id="c",
                 request_id=str(i),usage=usage,status="ok") for i in range(2)]
    ledger += [dict(record_type="delivery",client_run_id="r",client_call_id="c"),
               dict(record_type="physical_completion",client_run_id="other",usage=usage)]
    cost,audit=ledger_costs(events,ledger,"r",{"u:no_text"})
    assert cost["u:no_text"]["exact_usage"]["total_tokens"]==26
    assert cost["u:no_text"]["physical_retries"]==1 and audit["ignored_other_run_or_probe_records"]==1
    ledger[0]["usage"]=None
    cost,_=ledger_costs(events,ledger,"r",{"u:no_text"})
    assert cost["u:no_text"]["exact_usage"] is None
    assert cost["u:no_text"]["unknown_usage_physical_requests"]==1
    assert cost["u:no_text"]["known_usage_lower_bound"]["total_tokens"]==13
    print(json.dumps(dict(self_test="passed",synthetic_formula_and_ledger_checks_only=True)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=ROOT/"reports/interecagent_reproduction/fixed_candidate_pilot_v1")
    p.add_argument("--fixture-dir",type=Path,default=ROOT/"runs/interecagent_reproduction/real_pilot_v1")
    p.add_argument("--server-ledger",type=Path,default=ROOT/"runs/interecagent_reproduction/local_server/requests.jsonl")
    p.add_argument("--output",type=Path,default=ROOT/"reports/interecagent_reproduction/pilot_analysis_v1")
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--seed",type=int,default=20261110)
    p.add_argument("--require-complete",action="store_true",help="Complete pairing is always required.")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.bootstrap<5000:
        p.error("At least5000 user bootstrap replicates required")
    provenance={}
    def load(path,lines=False):
        blob=path.read_bytes()
        provenance[str(path.resolve())]=hashlib.sha256(blob).hexdigest()
        return [json.loads(x) for x in blob.splitlines() if x.strip()] if lines else json.loads(blob)
    run=load(args.run_dir/"manifest.json")
    result=load(args.run_dir/"result.json")
    outputs=load(args.run_dir/"requests.json")
    events=load(args.run_dir/"events.jsonl",True)
    ledger=load(args.server_ledger,True)
    requests=load(args.fixture_dir/"requests.json")
    labels=load(args.fixture_dir/"labels.json")
    states=load(args.fixture_dir/"tool_states.json")
    fixture=load(args.fixture_dir/"manifest.json")
    assert result["status"]=="completed","No completed batch; no partial/preflight analysis"
    assert set(run["request_ids"])==set(fixture["selection"]["selected_request_ids"])
    assert len(run["request_ids"])==16
    for key,file in (("requests","requests.json"),("tool_states","tool_states.json")):
        assert run["input_hashes"][key]==provenance[str((args.fixture_dir/file).resolve())]
    assert result["labels_sha256"]==provenance[str((args.fixture_dir/"labels.json").resolve())]
    by_id={x["request_id"]:x for x in requests}
    assert len({by_id[rid]["user_id"] for rid in run["request_ids"]})==16
    cells={}
    for row in outputs:
        key=(row["request_id"],row["arm"])
        assert key not in cells and key[0] in by_id and key[1] in ARMS
        cells[key]=row
    expected={(rid,arm) for rid in run["request_ids"] for arm in ARMS}
    assert set(cells)==expected and result["case_count"]==32,"Need16 fully paired users"
    run_ids={e["run_id"] for e in events}
    assert len(run_ids)==1,"Ambiguous client run ID"
    run_id=next(iter(run_ids))
    if run.get("run_id"):
        assert run["run_id"]==run_id
    costs,audit=ledger_costs(events,ledger,run_id,{rid+":"+arm for rid,arm in expected})
    users=[]
    for rid in run["request_ids"]:
        req,state,target=by_id[rid],states[rid],labels[rid]["target_id"]
        assert cells[(rid,ARMS[0])]["query"]==cells[(rid,ARMS[1])]["query"]
        c=quality(state["full"]["ranking"],target)
        zero={k:0 for k in TOKENS}
        methods={"CF_direct":dict(raw=c,strict=c,valid=1,list_valid=1,exposed_unique=0,
            returned_unique_at10=10,cost=dict(usage_complete=True,exact_usage=zero,known_usage_lower_bound=zero))}
        for arm in ARMS:
            row=cells[(rid,arm)]
            cell=inspect(row,req,state,target)
            cell["cost"]=costs[rid+":"+arm]
            assert cell["cost"]["logical_calls"]==row["client_api_invocations"]
            methods[arm]=cell
        u=dict(request_id=rid,user_id=req["user_id"],domain=req["domain"],
               history_length=len(req["history"]),methods=methods,decomposition={})
        for policy in ("strict","raw"):
            u["decomposition"][policy]={k:decompose(*(methods[m][policy][k] for m in METHODS)) for k in METRICS}
        users.append(u)
    subsets={"all":users,"history<=5":[u for u in users if u["history_length"]<=5],
             "history6-20":[u for u in users if 6<=u["history_length"]<=20],
             "history>20":[u for u in users if u["history_length"]>20]}
    groups={name:summarize(values,args.bootstrap,args.seed+i) for i,(name,values) in enumerate(subsets.items())}
    valid_count=sum(u["methods"][m]["valid"] for u in users for m in ARMS)
    report=dict(schema="interecagent_fixed_candidate_paired_analysis_v1",
        status="completed_exploratory_analysis",exploratory=True,reused_users=True,
        no_significance_claim=True,run_id=run_id,
        bootstrap=dict(unit="user; same resampled indices for paired methods and components",
            replicates=args.bootstrap,seed=args.seed,interval="percentile95; no significance declarations"),
        primary_policy="Protocol-invalid outputs receive zero NDCG/Recall. Raw actual-position metrics are diagnostics without compaction, repair or CF filling.",
        decomposition_definition="Delta=AT-A0; below=min(AT,C)-min(A0,C); above=max(AT-C,0)-max(A0-C,0). Identity verified per user/policy/metric. Components may be negative. Accounting decomposition is not causal proof of the text mechanism.",
        memory_and_latency_scope="Text is a deterministic list of up to10 latest target-domain titles, not an LLM summary. Source-domain history is unused. Memory build/update use0 LLM tokens; serialization enters actual query tokens. SVD scores are cached, so no CF online latency or end-to-end speedup claim is supported.",
        memory_costs=dict(build_llm_tokens=0,update_llm_tokens=0,method="deterministic title serialization"),
        recall_ceiling=dict(valid_request_arm_count=valid_count,valid_equality_violations=0,
            explanation="Every protocol-valid map exposes a CF-top10 prefix; a valid final list has10 unique exposed aliases. Its set therefore equals CF top10, so valid-run Recall@10 equals direct CF Recall@10. Text may reorder NDCG or improve strict Recall by preventing invalid runs. This setup cannot demonstrate retrieval beyond CF top10; raw invalid outputs are separate diagnostics."),
        server_cost_audit=audit,groups=groups,per_user=users,input_sha256=provenance,
        posthoc_serialization_audit=dict(post_hoc=True,unchanged_primary_parser_and_outputs=True,
            rules="Original parser explicit sequence; otherwise whole bracket string containing only Cdd aliases/commas/whitespace (optional entire JSON fence), or exactly10 line-leading [Cdd] title entries. Prose mentions are never harvested. No filling, reranking or model calls. Require10 unique legal exposed aliases and valid tool protocol.",
            reader_adapter_limitation="The upstream final module is a conversational explanation/response generator, not an explicit reranker. Its system prompt asks for explanations and its user prompt asks for a flexible response, while this adapter requests JSON-only aliases. This instruction conflict is an adaptation limitation. Extra history may encourage explanation, but one example cannot establish that causal mechanism; serialization errors are not evidence of weaker preference ranking.",
            source=dict(path=str(ROOT/"third_party/RecAI/InteRecAgent/llm4crs/agent_plan_first_openai.py"),system_instruction_line=546,user_instruction_line=554,reader_call_line=560)),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_limit="16 old development users and sampled50 candidates; not independent confirmation, full-catalog recall, official Beauty reproduction, or a token-budget frontier.")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    (args.output/"report.html").write_text(render(report))
    print(json.dumps(dict(status=report["status"],output=str(args.output),paired_users=16,
                          run_id=run_id,bootstrap=args.bootstrap)))


if __name__=="__main__":
    main()




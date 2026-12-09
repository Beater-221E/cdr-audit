#!/usr/bin/env python3
"""Independent stdlib validation; reads retained data and writes only v2 VALIDATION.json."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames, f"Missing CSV header: {path}"
        return reader.fieldnames, list(reader)


def number(x):
    if x is None or str(x) in {"", "NA", "null", "None", "nan"}:
        return None
    value = float(x)
    assert math.isfinite(value) and value == int(value), repr(x)
    return int(value)


def flag(x):
    if x in (True, 1, "1", "True", "true"):
        return True
    if x in (False, 0, "0", "False", "false"):
        return False
    raise ValueError(f"Invalid boolean: {x!r}")


def field(row, *keys):
    for key in keys:
        if key in row:
            return row[key]
    raise KeyError(keys)


def bucket(rank):
    assert rank is not None and 1 <= rank <= 50, rank
    return "1-5" if rank <= 5 else "6-10" if rank <= 10 else "11-20" if rank <= 20 else "21-50"


def norm_bucket(x):
    x = str(x).replace("–", "-").replace("—", "-").replace("_", "-")
    assert x in {"1-5", "6-10", "11-20", "21-50"}, x
    return x


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root.resolve()
    out = root / "reports/memory_mechanism_v2"
    checks, errors, metrics = [], [], {}
    raw, prepared, taxonomy, samples = {}, {}, {}, {}

    def check(name, condition, detail=None):
        item = dict(name=name, passed=bool(condition), detail=detail)
        checks.append(item)
        if not condition:
            errors.append(item)

    def section(name, fn):
        try:
            fn()
        except Exception as e:
            check(name + "_exception", False, f"{type(e).__name__}: {e}")

    def read_raw():
        episodes = json.loads((root / "runs/cross_domain_memory_use_v1/prepared/confirmation.json").read_text())
        assert isinstance(episodes, list)
        check("prepared_count", len(episodes) == 840, len(episodes))
        for e in episodes:
            uid = str(e["user_id"])
            assert uid not in prepared, uid
            cs = e["candidates"]
            assert len(cs) == 50 and len({str(c["alias"]) for c in cs}) == 50
            if e.get("target_alias") is not None:
                target = [c for c in cs if str(c["alias"]) == str(e["target_alias"])]
            else:
                target_id = field(e, "target_item", "target_item_id")
                if isinstance(target_id, dict):
                    target_id = field(target_id, "item_id", "parent_asin", "asin")
                target = [c for c in cs if str(field(c, "item_id", "parent_asin", "asin")) == str(target_id)]
            assert len(target) == 1, uid
            c = target[0]
            evidence = field(e, "source_evidence", "source_facts")
            assert isinstance(evidence, list), uid
            rank = number(c["cf_rank"])
            prepared[uid] = dict(target_alias=str(c["alias"]), target_cf_rank=rank,
                target_cf_bucket=bucket(rank), source_count=len(evidence),
                target_domain=str(e["target_domain"]), aliases={str(v["alias"]) for v in cs}, source_chars=len(e['source_text']))
            raw[uid] = {}
        folder = root / "runs/cross_domain_memory_use_v1/reader/confirmation/readers"
        for arm in ("LF", "LM"):
            paths = sorted(folder.glob(f"*__{arm}.json"))
            check(arm + "_raw_count", len(paths) == 840, len(paths))
            seen = set()
            for path in paths:
                r = json.loads(path.read_text())
                uid = str(r["user_id"])
                assert uid in prepared and uid not in seen, uid
                seen.add(uid)
                ranking = [str(field(v, "alias", "item_alias")) if isinstance(v, dict) else str(v) for v in r["ranking"]]
                assert len(ranking) == 10 and len(set(ranking)) == 10
                assert set(ranking) <= prepared[uid]["aliases"]
                alias = prepared[uid]["target_alias"]
                rank = ranking.index(alias) + 1 if alias in ranking else None
                raw[uid][arm + "_target_rank"] = rank
                raw[uid][arm + "_ndcg"] = 1 / math.log2(rank + 1) if rank is not None else 0.0
            check(arm + "_raw_coverage", seen == set(prepared))
        groups, primaries, flags = collections.Counter(), collections.Counter(), collections.Counter()
        equal = 0
        for uid, r in raw.items():
            lf, lm = r["LF_target_rank"], r["LM_target_rank"]
            group = "lost" if lf is not None and lm is None else "gained" if lm is not None and lf is None else "unchanged"
            r["case_group"] = group
            groups[group] += 1
            equal += abs(r["LM_ndcg"] - r["LF_ndcg"]) < 1e-12
            r["strong_hit_override"] = group == "lost" and lf <= 5
            r["boundary_swap"] = group == "lost" and lf >= 6
            r["rescue_failure"] = group == "lost" and prepared[uid]["target_cf_rank"] > 10
            r["primary_path"] = "rescue_failure" if r["rescue_failure"] else "strong_CF_supported" if r["strong_hit_override"] else "boundary_CF_supported" if r["boundary_swap"] else "other"
            if group == "lost":
                primaries[r["primary_path"]] += 1
                for k in ("strong_hit_override", "boundary_swap", "rescue_failure"):
                    flags[k] += r[k]
        check("raw_transitions", groups == {"lost":24,"gained":8,"unchanged":808}, dict(groups))
        check("raw_ndcg_unchanged", equal == 750, equal)
        check("raw_exclusive_paths", primaries == {"strong_CF_supported":7,"boundary_CF_supported":8,"rescue_failure":9}, dict(primaries))
        check("raw_overlap_flags", flags == {"strong_hit_override":7,"boundary_swap":17,"rescue_failure":9}, dict(flags))
        metrics.update(raw_users=len(raw), raw_rankings=2*len(raw), hit_transitions=dict(groups),
            ndcg_unchanged=equal, exclusive_paths=dict(primaries), overlapping_flags=dict(flags),
            LF_ndcg=sum(r["LF_ndcg"] for r in raw.values())/len(raw),
            LM_ndcg=sum(r["LM_ndcg"] for r in raw.values())/len(raw),
            LM_minus_LF_ndcg=sum(r["LM_ndcg"]-r["LF_ndcg"] for r in raw.values())/len(raw))
    section("raw", read_raw)

    def read_taxonomy():
        fields, rows = csv_rows(out / "loss_path_taxonomy.csv")
        check("taxonomy_count", len(rows) == 56, len(rows))
        check("taxonomy_unique", len({r["user_id"] for r in rows}) == len(rows))
        check("taxonomy_groups", collections.Counter(r["case_group"] for r in rows) == {"lost":24,"gained":8,"unchanged":24})
        check("taxonomy_selections", collections.Counter(r["selection_group"] for r in rows) == {"all_lost":24,"all_gained":8,"matched_unchanged":24})
        labels_key = next(k for k in ("path_labels","paths","path_flags","path") if k in fields)
        bad = []
        for r in rows:
            uid = r["user_id"]
            taxonomy[uid] = r
            original, p = raw[uid], prepared[uid]
            if r["case_group"] != original["case_group"]:
                bad.append((uid,"group"))
            wanted = {"lost":"all_lost","gained":"all_gained","unchanged":"matched_unchanged"}[r["case_group"]]
            if r["selection_group"] != wanted:
                bad.append((uid,"selection"))
            for arm in ("LF","LM"):
                if number(field(r, arm+"_target_rank", arm+"_rank")) != original[arm+"_target_rank"]:
                    bad.append((uid,arm+"_rank"))
            if r["case_group"] == "unchanged" and abs(original["LM_ndcg"]-original["LF_ndcg"]) >= 1e-12:
                bad.append((uid,"control_changed_ndcg"))
            keys = ("strong_hit_override","boundary_swap","rescue_failure")
            for k in keys:
                if flag(r[k]) != original[k]:
                    bad.append((uid,k))
            labels = json.loads(r[labels_key])
            expected_labels = {k for k in keys if original[k]} or {'other'}
            if not isinstance(labels,list) or len(labels) != len(set(labels)) or set(labels) != expected_labels:
                bad.append((uid,"labels"))
            if r["primary_path"] != original["primary_path"]:
                bad.append((uid,"primary_path"))
            for k in ("target_cf_rank","source_count"):
                if number(r[k]) != p[k]:
                    bad.append((uid,k))
            for k in ("target_alias","target_domain"):
                if r[k] != p[k]:
                    bad.append((uid,k))
        check("taxonomy_independent_raw_agreement", not bad, {"count":len(bad),"first":bad[:20]})
        for group in ("lost","gained"):
            check("all_"+group+"_included", {u for u,r in raw.items() if r["case_group"]==group} == {u for u,r in taxonomy.items() if r["case_group"]==group})
        metrics["taxonomy_agreement"] = dict(rows=len(rows), mismatches=len(bad), type="algorithmic_not_human")
    section("taxonomy", read_taxonomy)

    def read_matches():
        _, rows = csv_rows(out / "matching_pairs.csv")
        lost = {r["lost_user_id"] for r in rows}
        controls = {r["control_user_id"] for r in rows}
        check("matching_no_replacement", len(rows)==24 and len(lost)==24 and len(controls)==24)
        check("matching_all_lost", lost=={u for u,r in raw.items() if r["case_group"]=="lost"})
        check("matching_all_controls", controls=={u for u,r in taxonomy.items() if r["selection_group"]=="matched_unchanged"})
        bad=[]
        for r in rows:
            a,b=prepared[r["lost_user_id"]],prepared[r["control_user_id"]]
            if not a["target_domain"]==b["target_domain"]==r["domain"]:
                bad.append((r["lost_user_id"],"domain"))
            if not a["target_cf_bucket"]==b["target_cf_bucket"]==norm_bucket(r["cf_bucket"]):
                bad.append((r["lost_user_id"],"bucket"))
            for prefix,p in (("lost",a),("control",b)):
                if number(r[prefix+"_cf_rank"])!=p["target_cf_rank"] or number(r[prefix+"_source_count"])!=p["source_count"]:
                    bad.append((r["lost_user_id"],prefix+"_values"))
            x=raw[r["control_user_id"]]
            if abs(x["LM_ndcg"]-x["LF_ndcg"])>=1e-12:
                bad.append((r["lost_user_id"],"control_eligibility"))
        check("matching_raw_fields", not bad, {"count":len(bad),"first":bad[:20]})
    section("matching", read_matches)

    def read_samples():
        _,rows=csv_rows(out/"sample_manifest.csv")
        check("main_count_unique", len(rows)==320 and len({r["user_id"] for r in rows})==320)
        population=collections.Counter((p["target_domain"],p["target_cf_bucket"]) for p in prepared.values())
        cells,pilots,formats=collections.Counter(),collections.Counter(),collections.Counter()
        bad=[]
        for r in rows:
            uid=r["user_id"]; p=prepared[uid]; samples[uid]=r
            cell=(r["target_domain"],norm_bucket(r["target_cf_bucket"])); cells[cell]+=1
            if cell!=(p["target_domain"],p["target_cf_bucket"]) or number(r["target_cf_rank"])!=p["target_cf_rank"] or number(r["source_count"])!=p["source_count"]:
                bad.append((uid,"pretreatment"))
            if number(r["cell_population"])!=population[cell] or abs(float(r["design_weight"])-population[cell]/40)>1e-8:
                bad.append((uid,"population_or_weight"))
            if not re.fullmatch("[0-9a-fA-F]{64}",r["selection_hash"]):
                bad.append((uid,"hash_format"))
            pilot,fmt=flag(r["is_pilot"]),flag(r["is_format_control"])
            if pilot: pilots[cell]+=1
            if fmt:
                formats[cell]+=1
                if not pilot: bad.append((uid,"format_not_pilot"))
        check("sample_raw_agreement",not bad,{"count":len(bad),"first":bad[:20]})
        check("main_cell_balance",set(cells)==set(population) and len(cells)==8 and set(cells.values())=={40},{str(k):v for k,v in cells.items()})
        check("pilot_cell_balance",set(pilots)==set(population) and len(pilots)==8 and set(pilots.values())=={12},{str(k):v for k,v in pilots.items()})
        check("format_cell_balance",set(formats)==set(population) and len(formats)==8 and set(formats.values())<={7,8} and sum(formats.values())==60,{str(k):v for k,v in formats.items()})
        domains,buckets=collections.Counter(),collections.Counter()
        for (d,b),n in formats.items(): domains[d]+=n; buckets[b]+=n
        check("format_domain_balance",len(domains)==2 and set(domains.values())=={30},dict(domains))
        check("format_bucket_balance",len(buckets)==4 and set(buckets.values())=={15},dict(buckets))
        _,tech=csv_rows(out/"technical_sample_manifest.csv")
        ids={r["user_id"] for r in tech}
        check("technical_unique_four",len(tech)==4 and len(ids)==4)
        check("technical_disjoint",not ids.intersection(samples))
        check("technical_known_users",ids<=set(prepared))
        def select_hash(stage, uid):
            return hashlib.sha256(('memory_mechanism_v2_20261115|' + stage + '|' + uid).encode()).hexdigest()
        expected_main, expected_pilot, expected_format = set(), set(), set()
        for di, domain in enumerate(sorted({p['target_domain'] for p in prepared.values()})):
            for bi, cb in enumerate(['1-5', '6-10', '11-20', '21-50']):
                eligible = [u for u,p in prepared.items() if (p['target_domain'], p['target_cf_bucket']) == (domain, cb)]
                chosen = sorted(eligible, key=lambda u: select_hash('main', u))[:40]
                pilot = sorted(chosen, key=lambda u: select_hash('pilot', u))[:12]
                fmt = sorted(pilot, key=lambda u: select_hash('format', u))[:(8 if (di+bi)%2 == 0 else 7)]
                expected_main.update(chosen); expected_pilot.update(pilot); expected_format.update(fmt)
        check('exact_hash_main_selection', set(samples) == expected_main and all(r['selection_hash'] == select_hash('main',u) for u,r in samples.items()))
        check('exact_hash_pilot_selection', {u for u,r in samples.items() if flag(r['is_pilot'])} == expected_pilot)
        check('exact_hash_format_selection', {u for u,r in samples.items() if flag(r['is_format_control'])} == expected_format)
        rest = sorted(set(prepared) - expected_main, key=lambda u: (prepared[u]['source_chars'],select_hash('technical',u)))
        expected_tech = set()
        for q in range(4):
            part = rest[q*len(rest)//4:(q+1)*len(rest)//4]
            expected_tech.add(part[len(part)//2])
        check('exact_technical_length_selection', ids == expected_tech)
        metrics["samples"]=dict(main=len(rows),pilot=sum(pilots.values()),format=sum(formats.values()),technical=len(tech),nested_not_independent=True)
    section("samples",read_samples)

    def read_status():
        for name in ("pilot_top20_results.csv","perturbation_response_results.csv"):
            fields,rows=csv_rows(out/name)
            check(name+"_header_only",bool(fields) and not rows,dict(columns=len(fields),rows=len(rows)))
        status=json.loads((out/"STATUS.json").read_text())
        check("zero_calls",status.get("model_calls")==0,status.get("model_calls"))
        check("not_authorized_status",status.get("status")=="OFFLINE_COMPLETE_NEW_CALLS_NOT_AUTHORIZED",status.get("status"))
        metrics["status"]=status
    section("status",read_status)

    def read_manifest():
        manifest=json.loads((out/"input_manifest.json").read_text())
        assert isinstance(manifest,dict) and manifest
        bad=[]
        for name,expected in manifest.items():
            assert isinstance(expected,str) and re.fullmatch("[0-9a-fA-F]{64}",expected),name
            path=Path(name)
            if not path.is_absolute(): path=root/path
            if not path.is_file(): bad.append((name,"missing"))
            elif digest(path).lower()!=expected.lower(): bad.append((name,"hash_mismatch"))
        check("input_hashes_unchanged",not bad,dict(files=len(manifest),mismatches=len(bad),first=bad[:20]))
        metrics["input_files_hashed"]=len(manifest)
    section("manifest",read_manifest)
    result=dict(passed=not errors,status="PASS" if not errors else "FAIL",validator="independent_stdlib_raw_rankings",model_calls=0,
        human_inter_annotator_agreement="NOT_MEASURED",checks=checks,errors=errors,metrics=metrics,
        notes=["Agreement is deterministic algorithm-versus-retained-ranking agreement, not human review.",
               "Matching checks eligibility, exact domain/bucket balance and no replacement; global optimality is not claimed.",
               "Absent top-10 targets retain missing ranks; no rank 11/50 imputation is performed."])
    out.mkdir(parents=True,exist_ok=True)
    (out/"VALIDATION.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(status=result["status"],checks=len(checks),failed=len(errors),output=str(out/"VALIDATION.json"))))
    return 0 if not errors else 1


if __name__=="__main__":
    sys.exit(main())

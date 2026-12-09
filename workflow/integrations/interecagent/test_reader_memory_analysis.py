"""Synthetic bookkeeping tests only; no recommendation evidence or model calls."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_reader_memory_dev as analysis
from reader_memory_client_ledger import audit_client_ledger, checked_usage


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def add_call(shard, call_id, phase="query", request_id="r"):
    usage = dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    record = dict(client_call_id=call_id, phase=phase, request_id=request_id, payload_sha256="payload", base_url="http://localhost")
    write(shard / "calls" / (call_id + ".started.json"), record)
    write(shard / "calls" / (call_id + ".result.json"), dict(record, status="ok", usage=usage))
    return dict(client_call_id=call_id, usage=usage, request_id=request_id)


class LedgerTests(unittest.TestCase):
    def test_orphan_success_counted_and_repeated_reference_not_extra_call(self):
        with tempfile.TemporaryDirectory() as directory:
            shard=Path(directory);query=add_call(shard,"q");summary=add_call(shard,"s","memory_construction")
            add_call(shard,"orphan")
            result=audit_client_ledger([shard],[query],[summary,summary])
            self.assertTrue(result["complete"])
            self.assertEqual(result["successful_calls"],3)
            self.assertEqual(result["all_successful_usage"]["total_tokens"],21)
            self.assertEqual(result["orphan_successful_usage"]["total_tokens"],7)
            self.assertEqual(result["consumed_summary_calls"],1)
            self.assertFalse(result["server_execution_reconciled"])

    def test_unknown_usage_rejected(self):
        for value in (None,{},dict(prompt_tokens=True,completion_tokens=2,total_tokens=3),dict(prompt_tokens=2,completion_tokens=2,total_tokens=3)):
            with self.assertRaises(ValueError):checked_usage(value,"test")

    def test_unresolved_call_and_mismatched_consumed_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            shard=Path(directory);query=add_call(shard,"q")
            write(shard/"calls"/"pending.started.json",dict(client_call_id="pending"))
            query["usage"]=dict(prompt_tokens=7,completion_tokens=2,total_tokens=9)
            result=audit_client_ledger([shard],[query],[])
            self.assertFalse(result["complete"])
            self.assertEqual(result["unknown_cost_call_ids"],["pending"])
            self.assertTrue(any("differs" in error for error in result["errors"]))

    def test_cross_request_call_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            shard=Path(directory);query=add_call(shard,"q")
            query["request_id"]="another-user"
            self.assertFalse(audit_client_ledger([shard],[query],[])["complete"])


class AnalyzerSmokeTest(unittest.TestCase):
    def test_four_user_contract_invalid_fallback_and_orphan_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);fixture=root/"fixture";run=root/"run"
            requests=[];states={};labels={};checks=[]
            items=["item%02d" % i for i in range(50)]
            aliases={item:"C%02d" % (i+1) for i,item in enumerate(items)};cf=list(aliases.values())
            for i in range(4):
                rid="r%d" % i
                request=dict(request_id=rid,user_id="u%d" % i,domain="A" if i<2 else "B",history=[{},{}],candidate_aliases=aliases,history_facts_sha256="facts",history_sha256="history",candidate_pool_sha256="pool")
                requests.append(request);states[rid]={"full":{"ranking":items}};labels[rid]={"target_id":items[0]}
                checks.append(dict(request_id=rid,history_n=2,history_oov_ids=["old"] if i==0 else [],passed=True))
            selected=[request["request_id"] for request in requests]
            for name,value in (("requests",requests),("tool_states",states),("labels",labels),("selection",dict(smoke_request_ids=selected,selected_request_ids=selected)),("manifest",{})):
                write(fixture/(name+".json"),value)
            cf_audit=dict(status="passed",checks=checks)
            for name in ("requests","tool_states"):cf_audit[name+"_sha256"]=hashlib.sha256((fixture/(name+".json")).read_bytes()).hexdigest()
            write(root/"cf_audit.json",cf_audit)
            for index in range(3):
                cfg=dict(shard_index=index,num_shards=3,arms=list(analysis.ARMS),orders=list(analysis.ORDERS),fixture_inputs={},model="synthetic-test-only",temperature=0,seed=0,reader_max_tokens=10,summary_max_tokens=10,http_retries=0,format_retries=0,source_hashes={})
                write(run/("shard%d" % index)/"manifest.json",dict(configuration=cfg))
            for i,request in enumerate(requests):
                rid=request["request_id"];shard=run/("shard%d" % (i%3))
                summary=add_call(shard,"summary-"+rid,"memory_construction",rid)
                summary.update(history_facts_sha256="facts",summary_cache_key="cache-"+rid,actual_mode="LS",parse={"valid":True})
                write(shard/"summaries"/(rid+".json"),summary)
                for order in analysis.ORDERS:
                    for arm in analysis.ARMS:
                        call_id=rid+"-"+order+"-"+arm;row=add_call(shard,call_id,request_id=rid)
                        valid=not(i==0 and order=="cf" and arm=="LS")
                        row.update(schema="controlled_reader_result_v1",user_id=request["user_id"],domain=request["domain"],order=order,arm=arm,parse={"valid":valid},history_sha256="history",history_facts_sha256="facts",candidate_pool_sha256="pool",cf_ranking_aliases=cf,exposed_candidate_aliases=cf,planner_llm_calls=0,format_retry_count=0,history_length=2,tool_payload_sha256="same",strict_ranking_aliases=cf[:10] if valid else [],deployed_ranking_aliases=cf[:10],fallback_reason=None if valid else "invalid",summary_call_id=summary["client_call_id"] if arm=="LS" else None,summary_cache_key=summary["summary_cache_key"] if arm=="LS" else None,memory_actual_mode=arm)
                        write(shard/"results"/(call_id+".json"),row)
            add_call(run/"shard0","orphan-success")
            output=root/"analysis.json"
            argv=["analysis","--fixture",str(fixture),"--run-root",str(run),"--mode","smoke","--cf-audit",str(root/"cf_audit.json"),"--output",str(output)]
            with patch("sys.argv",argv),contextlib.redirect_stdout(io.StringIO()):analysis.main()
            report=json.loads(output.read_text())
            self.assertEqual(report["reader_rows"],24)
            self.assertEqual(report["costs"]["client_recorded_total_tokens"],29*7)
            self.assertEqual(report["costs"]["orphan_successful_usage"]["total_tokens"],7)
            self.assertNotIn("physical_total_tokens",report["costs"])
            self.assertEqual(report["arm_quality_reliability_costs"]["LS"]["strict"]["recall_at_10"],7/8)
            self.assertEqual(report["arm_quality_reliability_costs"]["LS"]["deployed_cf_fallback"]["recall_at_10"],1)
            self.assertEqual(report["statistics"]["strict"]["paired_contrasts"]["LS-L0"]["recall_at_10"]["n_users"],4)
            self.assertEqual(report["cf_history_oov_audit"]["selected_oov_history_events"],1)
            self.assertTrue(output.with_suffix(".html").exists())
            self.assertTrue(output.with_suffix(".REPRODUCE.txt").exists())


if __name__=="__main__":unittest.main()

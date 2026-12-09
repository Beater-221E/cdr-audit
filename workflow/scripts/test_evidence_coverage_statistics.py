#!/usr/bin/env python3
"""Synthetic analysis tests only: no API or recommendation outcome evidence."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import plan_evidence_coverage_power as power
import report_evidence_coverage as report


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


class SyntheticStudy:
    def __init__(self):
        self.checkpoint='synthetic-checkpoint';self.protocol='synthetic-protocol'
        self.requests=[];self.rows=[];self.terminals={};self.attempts=[];self.scores={}
        for i in range(4):
            ids=[f'item-{i}-{j:02}' for j in range(50)]
            q=dict(id=f'q{i}',user_id=f'u{i}',target_domain='A' if i<2 else 'B',target_id=ids[0],
                   candidates=ids,history=[{},{}],phase='confirmation',cohort_split='v7_confirmation')
            self.requests.append(q);self.scores[q['id']]={}
            for state in ('full','masked'):
                order=ids if state=='full' else ids[1:]+ids[:1]
                self.scores[q['id']][state]=dict(ranking=order,raw_scores={v:float(50-j) for j,v in enumerate(order)})
            writer=self.call(q,'B_summary',writer=True)
            for j,method in enumerate(power.METHODS):
                row=self.row(q,method,(ids[j:]+ids[:j])[:10])
                if method.endswith('_summary'):
                    row.update(writer_valid=True,writer_call_id=writer['call_id'],writer_input_tokens=11,
                               writer_output_tokens=3,writer_reasoning_tokens=0)
                self.rows.append(row)

    def call(self,q,method,writer=False):
        ident=dict(phase='confirmation',request_id=q['id'],user_id=q['user_id'],domain=q['target_domain'],
                   stage='writer' if writer else 'reader',method=method,replicate_id=0,
                   checkpoint_sha256=self.checkpoint,protocol_sha256=self.protocol,
                   config_sha256='synthetic-config',request_sha256=digest(q))
        call_id=digest(ident)
        call=dict(call_id=call_id,identity=ident,**{k:ident[k] for k in ('phase','request_id','user_id','domain','stage','method','replicate_id')},
                  request_sha256=digest([method,'canonical']),payload_sha256=digest([method,'canonical']),
                  wire_payload_sha256=digest([method,'wire']),response_path='synthetic-response.json',
                  input_tokens=11 if writer else 101,output_tokens=3 if writer else 17,reasoning_tokens=0,
                  api_model_returned='synthetic-model',system_fingerprint='synthetic-fingerprint',finish_reason='stop',
                  status='ok',attempts=1,usage_complete=True)
        self.terminals[call_id]=call;self.attempts.append(dict(call,attempt=1,usage_known=True))
        return call

    def row(self,q,method,ranking):
        call=self.call(q,method)
        return dict(request_id=q['id'],user_id=q['user_id'],domain=q['target_domain'],target_id=q['target_id'],
            phase='confirmation',checkpoint_sha256=self.checkpoint,protocol_sha256=self.protocol,
            config_sha256='synthetic-config',request_sha256=digest(q),method=method,replicate_id=0,
            valid=True,reader_call_executed=True,ranking=ranking,call_id=call['call_id'],
            canonical_payload_sha256=call['request_sha256'],payload_sha256=call['wire_payload_sha256'],
            api_model_returned=call['api_model_returned'],system_fingerprint=call['system_fingerprint'],
            finish_reason='stop',input_tokens=101,output_tokens=17,reasoning_tokens=0,writer_valid=None,
            writer_input_tokens=0,writer_output_tokens=0,writer_reasoning_tokens=0)

    def index(self):
        index,_=power.validate_predictions(self.requests,self.rows,'confirmation',self.checkpoint,self.terminals,self.protocol)
        report.add_direct(self.requests,index,self.scores)
        return index


class StatisticsTests(unittest.TestCase):
    def test_centered_studentized_bootstrap(self):
        x=np.array([0.,2.,8.,10.]);domains=['A','A','B','B']
        b=report.bootstrap(x,domains,report.P_REPLICATES,np.random.default_rng(4),True)
        self.assertAlmostEqual(b['mean'][0],5.)
        self.assertAlmostEqual(b['se'][0],np.sqrt(.5))
        # Exact centered tail is 1/8; uncentered bootstrap gives near 1/2.
        self.assertGreater(b['p'][0],.10);self.assertLess(b['p'][0],.15)
        ci=report.bootstrap(x,domains,report.CI_REPLICATES,np.random.default_rng(5))
        self.assertTrue(np.allclose(ci['ci'][0],[4.,6.]))
        self.assertEqual(report.P_REPLICATES,100000);self.assertEqual(report.CI_REPLICATES,20000)

    def test_holm_and_decomposition(self):
        self.assertEqual(report.holm([.04,.01]),[.04,.02])
        r=report.contribution([.5,-.25,.25,0],[True,False,False,True])
        self.assertEqual(r['mean_delta'],.125)
        self.assertEqual(r['positive_contribution_full_denominator'],.1875)
        self.assertEqual(r['common_valid']['contribution_full_denominator'],.125)
        self.assertEqual(r['failure_or_fallback']['contribution_full_denominator'],0.)


class LedgerTests(unittest.TestCase):
    def test_complete_and_missing_users(self):
        s=SyntheticStudy()
        self.assertEqual(len(s.index()),32)
        with self.assertRaises(ValueError):
            power.validate_predictions(s.requests,s.rows[:-1],'confirmation',s.checkpoint,s.terminals)

    def test_transport_failure_only_with_terminal_proof(self):
        s=SyntheticStudy();row=s.rows[0]
        row.update(valid=False,ranking=s.scores[row['request_id']]['full']['ranking'][:10],input_tokens=None,
            output_tokens=None,reasoning_tokens=None,api_model_returned=None,system_fingerprint=None,finish_reason=None)
        with self.assertRaises(ValueError):s.index()
        call=s.terminals[row['call_id']]
        call.update(status='api_error',response_path=None,input_tokens=None,output_tokens=None,reasoning_tokens=None,
            api_model_returned=None,system_fingerprint=None,finish_reason=None)
        self.assertEqual(len(s.index()),32)
        call['status']='ok'
        with self.assertRaises(ValueError):s.index()

    def test_failed_writer_reuses_none(self):
        s=SyntheticStudy();summary=s.rows[2];none=s.rows[0]
        writer=s.terminals[summary['writer_call_id']];writer.update(status='empty_content')
        for j,state in ((2,'full'),(5,'masked')):
            summary=s.rows[j];none=s.rows[j-2]
            fields={k:v for k,v in summary.items() if k.startswith('writer_')}
            summary.clear();summary.update(copy.deepcopy(none));summary.update(fields)
            summary.update(method=state+'_summary',valid=False,writer_valid=False,reader_call_executed=False,
                fallback_source_method=state+'_none',fallback_policy='unavailable_summary_uses_own_state_cached_none')
        index=s.index();cost=report.method_summary(s.requests,index,'full_summary')
        self.assertEqual(cost['first_use_build_plus_query_tokens'],132.)
        self.assertEqual(cost['unavailable_writers'],1)
        summary['ranking']=s.requests[0]['candidates'][1:11]
        with self.assertRaises(ValueError):s.index()

    def test_missing_donors_keep_all_noise_users(self):
        s=SyntheticStudy();index=s.index();provenance=[];rows=[]
        for i,q in enumerate(s.requests):
            provenance.append(dict(request_id=q['id'],user_id=q['user_id'],domain=q['target_domain'],donor={'available':i==0},full_direct_ndcg=1.,masked_direct_ndcg=0.,noisy_direct_ndcg=1.,noise_raw_scores=s.scores[q['id']]['full']['raw_scores']))
            for method in ('full_donor','masked_donor','noisy_full_none','noisy_full_facts'):
                if method.endswith('_donor') and i!=0:continue
                rows.append(s.row(q,method,q['candidates'][:10]))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'aux.json';p.write_text(json.dumps(provenance))
            with patch.object(report,'CI_REPLICATES',50):
                r=report.auxiliary_report(p,rows,s.requests,index,s.checkpoint,s.terminals)
                self.assertEqual(r['users'],4);self.assertEqual(r['donor_available'],1)
                self.assertEqual(r['expected_reader_cells'],10)
                c={r['id']:r for r in r['contrasts']}
                self.assertEqual(c['noisy_facts_increment']['users'],4)
                self.assertEqual(c['masked_facts_minus_donor']['users'],1)
                with self.assertRaises(ValueError):report.auxiliary_report(p,rows[:-1],s.requests,index,s.checkpoint,s.terminals)

    def test_offline_report_end_to_end(self):
        s=SyntheticStudy()
        with tempfile.TemporaryDirectory(prefix='v7_synthetic_statistics_') as temp:
            d=Path(temp)
            checkpoint=d/'checkpoint.npz';checkpoint.write_bytes(b'SYNTHETIC NOT A MODEL')
            protocol=d/'protocol.json';protocol.write_text('{"synthetic_test_only":true}')
            s.checkpoint=power.sha256(checkpoint);s.protocol=power.sha256(protocol)
            for row in s.rows:row.update(checkpoint_sha256=s.checkpoint,protocol_sha256=s.protocol)
            for call in s.terminals.values():call['identity'].update(checkpoint_sha256=s.checkpoint,protocol_sha256=s.protocol)
            for name,value in [('requests',s.requests),('predictions',s.rows),('scores',s.scores),('terminals',list(s.terminals.values())),('attempts',s.attempts)]:
                (d/(name+'.json')).write_text(json.dumps(value))
            plan=dict(status='confirmation_size_and_users_frozen_from_variance_only',confirmation_requests=power.file_record(d/'requests.json'),sources={'protocol':power.file_record(protocol)},checkpoint_sha256=s.checkpoint,selected_n=4,domain_allocation={'A':2,'B':2},precision_limited=True,analysis_code_frozen_before_confirmation={Path(m.__file__).name:power.file_record(m.__file__) for m in (power,report)})
            (d/'plan.json').write_text(json.dumps(plan))
            args=['report_evidence_coverage.py']
            for key,name in [('requests','requests.json'),('predictions','predictions.json'),('scores','scores.json'),('plan','plan.json'),('checkpoint','checkpoint.npz'),('protocol','protocol.json'),('calls','attempts.json'),('call-results','terminals.json'),('output','output')]:
                args.extend(['--'+key,str(d/name)])
            with patch.object(sys,'argv',args),patch.object(report,'CI_REPLICATES',80),patch.object(report,'P_REPLICATES',120):report.main()
            result=json.loads((d/'output/results.json').read_text())
            self.assertEqual(result['users'],4)
            self.assertEqual(len(result['method_summary']),8)
            self.assertEqual(result['physical_confirmation_cost']['physical_attempts'],28)


if __name__=='__main__':
    print('SYNTHETIC CODE TESTS ONLY; no API calls or research evidence',flush=True)
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Synthetic fixtures test inference integrity; they are not research evidence."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_evidence_complement_api as runner
import report_evidence_complement as report


def fixture():
    ids=[f'item{i:02d}' for i in range(50)]
    case=dict(request_id='fixture',user_id='user',domain='domain',request='Recommend.',
        candidate_ids=ids,aliases={item:f'C{i+1:02d}' for i,item in enumerate(ids)},
        candidate_text={item:'Title '+item for item in ids},candidate_pool_sha256=runner.digest(ids),
        history=[dict(item_id='oldA'),dict(item_id='oldB')],natural_oov_eligible=False,
        memories={name:dict(text=text,reference_tokens=len(text)) for name,text in [('MA','A fact'),('MB','B fact')]},
        scores={state:dict(raw=list(range(50)),display=list(range(50))) for state in ('full','TA','TB')})
    case['scores']['TB']=dict(raw=list(reversed(range(50))),display=list(reversed(range(50))))
    return case


def call_for(case,material,text,status='ok'):
    ctx={'x':1}
    ident=runner.task(dict(ctx,checkpoint_sha256='checkpoint'),'development',case,material['messages'],'reader')['identity']
    # The validator checks the frozen config hash; fixture context is explicit.
    ident['config_sha256']=runner.digest(ctx)
    request={'messages':material['messages']}
    return dict(call_id='call',identity=ident,request=request,request_sha256=runner.digest(request),
        text=text,status=status,finish_reason='stop' if status=='ok' else None,
        input_tokens=10 if status=='ok' else None,output_tokens=4 if status=='ok' else None,
        reasoning_tokens=0 if status=='ok' else None,usage_complete=status=='ok',unknown_cost_attempts=int(status!='ok'),
        api_model_returned='model',system_fingerprint='fingerprint',response_path='response.json' if status=='ok' else None,
        hit_output_cap=False)


class CharacterTokenizer:
    def encode(self,text,add_special_tokens=False):return list(text)
    def decode(self,ids,skip_special_tokens=True):return ''.join(ids)


class FakeClient:
    """Disk-backed fake transport exercises the real bounded scheduler/cache export."""
    def __init__(self,output,fail_writer=None):
        self.output=Path(output);self.stop=threading.Event();self.network_calls=0
        self.lock=threading.Lock();self.fail_writer=fail_writer
    def payload(self,messages,cap):
        return dict(model='fixture-model',messages=messages,temperature=0.,max_tokens=cap,stream=False,
            chat_template_kwargs={'enable_thinking':False})
    def cached_call(self,identity,messages,cap):
        payload=self.payload(messages,cap)
        call_id=runner.digest([identity,payload])
        folder=self.output/'call_cache'/call_id
        if (folder/'call.json').exists():return runner.read(folder/'call.json')
        with self.lock:self.network_calls+=1
        folder.mkdir(parents=True,exist_ok=True)
        runner.write(folder/'request.json',dict(identity=identity,request=payload,request_sha256=runner.digest(payload)))
        failed=identity['stage']=='writer' and identity['request_id']==self.fail_writer
        text=('Likes practical supplies.' if identity['stage']=='writer' else json.dumps([f'C{i:02d}' for i in range(1,11)])) if not failed else ''
        call=dict(call_id=call_id,identity=identity,request=payload,request_sha256=runner.digest(payload),text=text,
            status='api_error' if failed else 'ok',finish_reason=None if failed else 'stop',
            input_tokens=None if failed else 10,output_tokens=None if failed else 4,
            reasoning_tokens=None if failed else 0,usage_complete=not failed,unknown_cost_attempts=int(failed),
            api_model_returned='fixture-model',system_fingerprint='fixture',hit_output_cap=False,
            response_path=None if failed else str(folder/'response.json'))
        usage=None if failed else {'prompt_tokens':10,'completion_tokens':4,'completion_tokens_details':{'reasoning_tokens':0}}
        runner.write(folder/'attempt_01.json',dict(status='transport_error' if failed else 'response_saved',
            started_unix=time.time(),usage=usage,cost_unknown=failed))
        runner.write(folder/'call.json',call)
        return call


def fake_assets(cases):
    result={}
    for case in cases:
        memories={}
        for name in ('recent','relevance','mmr','coverage_relevance','oov','warm'):
            text='Same selected fact.'
            memories[name]=dict(text=text,text_sha256=hashlib.sha256(text.encode()).hexdigest(),reference_tokens=4,item_ids=['oldA'])
        result[case['request_id']]=dict(request_id=case['request_id'],candidate_ids=case['candidate_ids'],memories=memories,direct_rankings={})
    return result


class InferenceIntegrityTests(unittest.TestCase):
    def test_same_fact_state_crossover_changes_only_scores(self):
        case=fixture()
        left=runner.make_case(case,{},'TA_MA')
        right=runner.make_case(case,{},'TB_MA')
        self.assertEqual(left['memory_sha256'],right['memory_sha256'])
        self.assertEqual(left['candidate_pool_sha256'],right['candidate_pool_sha256'])
        self.assertNotEqual(left['candidate_payload_sha256'],right['candidate_payload_sha256'])
        self.assertEqual(left['messages'][0],right['messages'][0])
        self.assertIn('A fact',left['messages'][1]['content'])
        self.assertNotIn('B fact',left['messages'][1]['content'])

    def test_target_fields_cannot_enter_reader_or_cache_identity(self):
        case=fixture()
        before=runner.make_case(case,{},'TA_MA')
        case['target_id']='SECRET_HELDOUT_TARGET'
        case['target_rank']=1
        after=runner.make_case(case,{},'TA_MA')
        self.assertEqual(before,after)
        task=runner.task(dict(checkpoint_sha256='checkpoint'),'development',case,after['messages'],'reader')
        self.assertNotIn('SECRET_HELDOUT_TARGET',json.dumps(task))

    def test_same_payload_deduplicates_but_state_phase_user_do_not(self):
        case=fixture();ctx=dict(checkpoint_sha256='checkpoint')
        case['memories']['MB']=copy.deepcopy(case['memories']['MA'])
        a=runner.task(ctx,'development',case,runner.make_case(case,{},'TA_MA')['messages'],'reader')
        b=runner.task(ctx,'development',case,runner.make_case(case,{},'TA_MB')['messages'],'reader')
        self.assertEqual(a['key'],b['key'])
        c=runner.task(ctx,'confirmation',case,b['messages'],'reader')
        self.assertNotEqual(a['key'],c['key'])
        other=copy.deepcopy(case);other['user_id']='other'
        d=runner.task(ctx,'development',other,b['messages'],'reader')
        self.assertNotEqual(a['key'],d['key'])

    def test_invalid_parser_uses_own_state_not_other_cf(self):
        case=fixture();material=runner.make_case(case,{},'TB_MA')
        call=call_for(case,material,'Here are the best items: [C01,C02,C03,C04,C05,C06,C07,C08,C09,C10]')
        row=runner.prediction(material,call,{'x':1},'development')
        self.assertFalse(row['valid'])
        self.assertEqual(row['ranking'],runner.raw_rank(case,'TB')[:10])
        self.assertNotEqual(row['ranking'],runner.raw_rank(case,'TA')[:10])
        report.validate_prediction(row,case,call,'development',runner.digest({'x':1}))

    def test_success_and_tampered_cost_or_ranking(self):
        case=fixture();material=runner.make_case(case,{},'TA_MA')
        call=call_for(case,material,json.dumps([f'C{i:02d}' for i in range(1,11)]))
        row=runner.prediction(material,call,{'x':1},'development')
        report.validate_prediction(row,case,call,'development',runner.digest({'x':1}))
        altered=copy.deepcopy(row);altered['input_tokens']=0
        with self.assertRaisesRegex(ValueError,'token accounting'):
            report.validate_prediction(altered,case,call,'development',runner.digest({'x':1}))
        altered=copy.deepcopy(row);altered['ranking']=list(reversed(row['ranking']))
        with self.assertRaisesRegex(ValueError,'Ranking/validity'):
            report.validate_prediction(altered,case,call,'development',runner.digest({'x':1}))

    def test_unknown_transport_cost_remains_unknown(self):
        case=fixture();material=runner.make_case(case,{},'TA_none')
        call=call_for(case,material,'',status='api_error')
        row=runner.prediction(material,call,{'x':1},'development')
        report.validate_prediction(row,case,call,'development',runner.digest({'x':1}))
        cost=report.costs([row])
        self.assertIsNone(cost['mean_all_if_complete_input_tokens'])
        self.assertIsNone(cost['mean_when_known_input_tokens'])
        self.assertEqual(cost['unknown_input_tokens_rows'],1)
        self.assertEqual(cost['unknown_attempts'],1)

    def test_summary_cap_preserves_raw_and_full_provider_cost(self):
        case=fixture();material=runner.make_case(case,{},'TA_none')
        call=call_for(case,material,'x'*300)
        source={'text_sha256':'source'}
        memory=runner.summary_row(case,source,call,CharacterTokenizer())
        self.assertEqual(len(memory['text']),192)
        self.assertEqual(len(memory['raw_text']),300)
        self.assertTrue(memory['reference_budget_clipped'])
        self.assertEqual(memory['output_tokens'],4)

    def test_success_after_unknown_retry_is_not_complete_cost(self):
        case=fixture();material=runner.make_case(case,{},'TA_none')
        call=call_for(case,material,json.dumps([f'C{i:02d}' for i in range(1,11)]))
        call['unknown_cost_attempts']=1
        row=runner.prediction(material,call,{'x':1},'development')
        cost=report.costs([row])
        self.assertEqual(cost['mean_when_known_input_tokens'],10)
        self.assertIsNone(cost['mean_all_if_complete_input_tokens'])
        self.assertEqual(cost['unknown_attempt_input_tokens_rows'],1)

    def test_natural_subset_schedule_never_artificially_adds_users(self):
        case=fixture()
        self.assertEqual(len(runner.methods_for(case,'all')),11)
        self.assertEqual(runner.methods_for(case,'natural'),[])
        case['natural_oov_eligible']=True
        self.assertEqual(len(runner.methods_for(case,'all')),15)

    def test_crossover_contrast_and_positive_gain_are_distinct(self):
        case=fixture()
        values={'TA_none':.1,'TA_MA':.1,'TA_MB':.4,'TB_none':.1,'TB_MA':.3,'TB_MB':.2}
        index={(case['request_id'],method):{'ndcg_at_10':value} for method,value in values.items()}
        C={'TA_MB':.5,'TA_MA':-.5,'TB_MA':.5,'TB_MB':-.5}
        G={'TA_MB':.5,'TA_none':-.5,'TB_MA':.5,'TB_none':-.5}
        self.assertAlmostEqual(report.contrast([case],index,C)[0],.2)
        self.assertAlmostEqual(report.contrast([case],index,G)[0],.25)
        index[case['request_id'],'TA_none']['ndcg_at_10']=.8
        index[case['request_id'],'TB_none']['ndcg_at_10']=.8
        self.assertGreater(report.contrast([case],index,C)[0],0)
        self.assertLess(report.contrast([case],index,G)[0],0)

    def test_complete_scheduler_export_resume_and_summary_fallback(self):
        cases=[fixture(),fixture()]
        cases[1].update(request_id='fixture2',user_id='user2',domain='domain2',natural_oov_eligible=True)
        assets=fake_assets(cases)
        ctx=dict(checkpoint_sha256='checkpoint')
        specs=[(case,method) for case in cases for method in runner.methods_for(case,'all')]
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);pdir=out/'development';pdir.mkdir()
            args=SimpleNamespace(command='preflight',suite='all',phase='development',output=str(out),
                tokenizer=str(runner.ROOT/'data/models/Qwen2.5-7B-Instruct'))
            client=FakeClient(out)
            runner.execute(args,client,ctx,cases,assets,specs,pdir)
            first=client.network_calls
            self.assertLess(first,len(specs)+len(cases),'Identical logical payloads must deduplicate')
            args.command='run'
            runner.execute(args,client,ctx,cases,assets,specs,pdir)
            self.assertEqual(client.network_calls,first,'Preflight success must never be re-requested')
            calls,attempts=runner.v7.export_physical(out)
            self.assertEqual(len(calls),first)
            self.assertEqual(len(attempts),first)
            rows=report.load_jsonl(pdir/'predictions.jsonl')
            self.assertEqual(len(rows),len(specs))
            self.assertTrue(all(row['valid'] for row in rows))
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);pdir=out/'development';pdir.mkdir()
            args.output=str(out);args.command='run'
            client=FakeClient(out,fail_writer='fixture2')
            with self.assertRaisesRegex(ValueError,'validity gate failed'):
                runner.execute(args,client,ctx,cases,assets,specs,pdir)
            rows=report.load_jsonl(pdir/'predictions.jsonl')
            lookup={(row['request_id'],row['method']):row for row in rows}
            fallback=lookup['fixture2','TA_coverage_summary']
            none=lookup['fixture2','TA_none']
            self.assertFalse(fallback['valid'])
            self.assertFalse(fallback['reader_call_executed'])
            self.assertEqual(fallback['call_id'],none['call_id'])
            self.assertEqual(fallback['ranking'],none['ranking'])
            self.assertEqual(fallback['writer_unknown_cost_attempts'],1)

    def test_complete_synthetic_report_retains_common_valid_ci(self):
        """Exercise physical linkage, deterministic summaries, statistics and files."""
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prepared=root/'prepared';prepared.mkdir()
            assets_dir=root/'assets';assets_dir.mkdir();api=root/'api';api.mkdir()
            pdir=api/'confirmation';pdir.mkdir()
            cases=[]
            for i in range(4):
                case=fixture();case.update(request_id=f'fixture{i}',user_id=f'user{i}',domain=f'domain{i%2}',natural_oov_eligible=True)
                cases.append(case)
            assets=fake_assets(cases)
            for case in cases:
                assets[case['request_id']]['direct_rankings']={'content_full':case['candidate_ids'],'cf_content_full':case['candidate_ids']}
            asset_path=assets_dir/'confirmation_reserve.json';runner.write(asset_path,list(assets.values()))
            runner.write(assets_dir/'DONE.json',{'output_sha256':{asset_path.name:runner.sha(asset_path)}})
            runner.write(prepared/'confirmation_reserve.json',cases)
            runner.write(prepared/'labels.json',{case['request_id']:{'target_id':case['candidate_ids'][0]} for case in cases})
            runner.write(prepared/'manifest.json',{'synthetic_fixture':True})
            runner.write(prepared/'DONE.json',{'output_sha256':{name:runner.sha(prepared/name) for name in ('confirmation_reserve.json','labels.json','manifest.json')}})
            overlay=runner.read(runner.ROOT/'configs/evidence_complement_v8_inference_v1.json')
            overlay['statistics']['pvalue_bootstraps']=100
            overlay['statistics']['confidence_bootstraps']=100
            overlay_path=root/'test_overlay.json';runner.write(overlay_path,overlay)
            config=dict(checkpoint_sha256='fixture',overlay_sha256=runner.sha(overlay_path),code_sha256={},
                reference_tokenizer_sha256={},provider_identity={'model':'fixture-model','system_fingerprint':'fixture'},model='fixture-model',
                prepared_done_sha256=runner.sha(prepared/'DONE.json'),prepared_manifest_sha256=runner.sha(prepared/'manifest.json'))
            runner.write(api/'config.json',config);runner.write(api/'provider_identity.json',config['provider_identity'])
            runner.write(pdir/'inputs_all.json',dict(assets_sha256=runner.sha(asset_path),config_sha256=runner.digest(config)))
            args=SimpleNamespace(command='run',suite='all',phase='confirmation',output=str(api),
                tokenizer=str(runner.ROOT/'data/models/Qwen2.5-7B-Instruct'))
            specs=[(case,method) for case in cases for method in runner.methods_for(case,'all')]
            runner.execute(args,FakeClient(api),config,cases,assets,specs,pdir)
            runner.v7.export_physical(api)
            freeze_path=root/'freeze.json'
            runner.write(freeze_path,dict(request_ids=[case['request_id'] for case in cases],api_config_sha256=runner.digest(config),
                prepared_reserve_sha256=runner.sha(prepared/'confirmation_reserve.json'),frozen_utc='2000-01-01T00:00:00+00:00'))
            report_args=SimpleNamespace(prepared=str(prepared),api=str(api),overlay=str(overlay_path),assets=str(asset_path),
                confirmation_freeze=str(freeze_path),output=str(root/'report'))
            report.report(report_args)
            results=runner.read(root/'report/results.json')
            self.assertEqual(results['status'],'complete_valid')
            self.assertEqual(len(results['contrasts']),14)
            for contrast in results['contrasts']:
                self.assertIn('ci95',contrast['common_valid_sensitivity'])
                self.assertIn('contribution_full_denominator',contrast['common_valid'])
            self.assertTrue((root/'report/index.html').is_file())
            self.assertEqual(results['physical_cost']['phases']['confirmation']['unknown_cost_attempts'],0)
            runner.write(prepared/'labels.json',{case['request_id']:{'target_id':case['candidate_ids'][1]} for case in cases})
            changed=runner.read(prepared/'DONE.json');changed['output_sha256']['labels.json']=runner.sha(prepared/'labels.json')
            runner.write(prepared/'DONE.json',changed)
            with self.assertRaisesRegex(ValueError,'Prepared data/labels differ'):
                report.validated_data(report_args,'confirmation',True)


if __name__=='__main__':unittest.main()

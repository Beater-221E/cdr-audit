"""Summarize completed same-model replica and capacity checks; no API calls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'reports/interecagent_reproduction'
SPECS = [('old', 'user-1928703', 1, 18090, 'local_server'),
         ('gpu2_0', 'user-1928703', 0, 18092, 'local_server_7b_gpu2_0_v2'),
         ('gpu4_0', 'user-1929223', 0, 18093, 'local_server_7b_gpu4_0_v2')]


if __name__ == '__main__':
    replicas = []
    for label, pod, gpu, port, folder in SPECS:
        preflight = json.loads((BASE/('local_pool_7b_'+label+'_preflight_v2.json')).read_text())
        capacity = json.loads((BASE/('local_pool_7b_'+label+'_capacity_v2.json')).read_text())
        assert preflight['status'] == 'passed' and capacity['status'] == 'passed'
        assert capacity['usage']['prompt_tokens'] == 16384 and capacity['usage']['completion_tokens'] == 512
        replicas.append({'pod': pod, 'gpu': gpu, 'port': port, 'pod_local_base_url': 'http://127.0.0.1:%d/v1' % port,
                         'server_dir': 'runs/interecagent_reproduction/'+folder,
                         'server_ledger': 'runs/interecagent_reproduction/'+folder+'/requests.jsonl',
                         'manifest': preflight['manifest'], 'preflight': preflight,
                         'capacity': capacity})
    fields = ['model', 'reference_manifest_sha256', 'server_source_sha256', 'chat_template_sha256', 'runtime', 'sampling', 'seed', 'stop', 'token_accounting']
    checks = {field: all(r['manifest'][field] == replicas[0]['manifest'][field] for r in replicas) for field in fields}
    for arm in ['greedy', 'stop', 'sampled_temperature_one']:
        checks[arm+'_content_and_usage_equal'] = all(
            r['preflight'][arm]['choices'][0]['message']['content'] == replicas[0]['preflight'][arm]['choices'][0]['message']['content'] and r['preflight'][arm]['usage'] == replicas[0]['preflight'][arm]['usage'] for r in replicas)
    assert all(checks.values()), checks
    assert replicas[0]['manifest']['model'] == 'Qwen2.5-7B-Instruct'
    report = {'status': 'three_same_model_replicas_ready_with_16384_plus_512_capacity_verified',
              'model': 'Qwen2.5-7B-Instruct', 'replica_count': 3, 'replicas': replicas, 'same_configuration_checks': checks,
              'maximum_verified_prompt_tokens': 16384, 'maximum_verified_generated_tokens': 512,
              'capacity_probe_scope': 'Synthetic long prompts and repeated words, no recommendation metrics; actual prompt and output token counts verified on all three endpoints',
              'reference_policy': 'Same existing 11-file hash reference and file-size checks. No fresh rehash of weights. Launcher excludes personal_rec_download.json because it is non-model download provenance.',
              'model_serving_code_changed': False, 'launcher_change': 'Exclude the non-model download receipt from model asset enumeration only',
              'server_source_sha256_current': hashlib.sha256((ROOT/'integrations/interecagent/serve_local.py').read_bytes()).hexdigest(),
              'startup_events': ['Initial launch stopped before creating GPU processes because non-model metadata was included in the model file set.', 'No low-headroom GPU1 replica was created.', 'Two verified idle task-owned 3B services were stopped via SIGTERM; all original artifacts retained; the GPU3 3B service and unrelated existing services remain untouched.'],
              'recycle_evidence': ['reports/interecagent_reproduction/local_server_3b_gpu2_0_recycle_v2.json', 'reports/interecagent_reproduction/local_server_3b_gpu4_0_recycle_v2.json'],
              'gpu_samples': 'runs/interecagent_reproduction/reader_attribution_7b_pool_monitor_v1/samples.jsonl',
              'scheduling': 'Run two serial workers on pod1928703 using ports18090/18092, and one serial worker on pod1929223 using port18093. Localhost addresses are not interchangeable across pods.',
              'no_mixed_3b_model': True, 'new_or_deleted_pods': 0, 'formal_experiment_calls_in_this_audit': 0}
    assert report['server_source_sha256_current'] == replicas[0]['manifest']['server_source_sha256']
    (BASE/'local_pool_7b_v2_ready.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'replicas':[(r['pod'],r['gpu'],r['port']) for r in replicas],'all_configuration_checks':all(checks.values())}))

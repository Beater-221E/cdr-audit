#!/usr/bin/env python3
"""Synthetic wrapper tests and repeatable zero-network validation of existing local calls."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_evidence_complement_local_epoch2 as epoch
import run_evidence_complement_local as local
import evidence_coverage_recovery_runtime as runtime


def client_args(config):
    return SimpleNamespace(model=config['model'], base_url=config['base_url'], timeout=config['timeout'],
        requests_per_minute=config['requests_per_minute'], http_retries=config['http_retries'], retry_transport_failures=True)


class EpochWrapperTests(unittest.TestCase):
    def test_actual_recovery_client_receives_new_health(self):
        old_health = runtime.RecoveryHealth
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(epoch, 'verify_overlay', return_value={}):
                epoch.install_monitor('synthetic-overlay')
                args = SimpleNamespace(model=local.LOCAL_MODEL, base_url='http://127.0.0.1:18081/v1', timeout=300,
                    requests_per_minute=90, http_retries=3, retry_transport_failures=True)
                with patch('urllib.request.urlopen', side_effect=AssertionError('No network in construction')):
                    client = runtime.RecoveryClient(args, Path(directory), local.LOCAL_SECRET)
                from local_epoch_health import EpochHealth
                self.assertIsInstance(client.health, EpochHealth)
                self.assertEqual(client.health.window.maxlen, 200)
                self.assertIsInstance(client, local.v7.MonitoredClient)
        finally:
            runtime.RecoveryHealth = old_health

    def test_modified_overlay_dependencies_and_policy_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, dependency, overlay = root/'config.json', root/'dependency', root/'overlay.json'
            config.write_text('{"science":"unchanged"}')
            dependency.write_text('fixed')
            value = dict(schema='v8-local-monitoring-epoch2', approved=True, rolling_window=200,
                minimum_valid_in_window=190, minimum_completed_method_fraction=.95,
                api_config=str(config), api_config_digest=local.digest(epoch.read(config)),
                expected_sha256={str(dependency):epoch.sha(dependency)})
            local.write(overlay, value)
            epoch.verify_overlay(overlay)
            dependency.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'dependency changed'):
                epoch.verify_overlay(overlay)
            dependency.write_text('fixed')
            value['rolling_window'] = 20
            local.write(overlay, value)
            with self.assertRaisesRegex(ValueError, 'rule changed'):
                epoch.verify_overlay(overlay)

    def test_report_addition_preserves_statistics_and_refreshes_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local.write(root/'results.json', {'unchanged_statistics': [1,2,3]})
            local.write(root/'DONE.json', {'status':'complete_valid', 'results_sha256':'previous'})
            (root/'index.html').write_text('<html><body>original</body></html>')
            with patch.object(epoch, 'verify_overlay', return_value={'disclosure':'technical only'}), patch.object(epoch, 'sha', side_effect=lambda p:'overlayhash' if str(p)=='overlay' else local.sha(p)):
                epoch.annotate_report(SimpleNamespace(output=str(root)), 'overlay')
            self.assertEqual(epoch.read(root/'results.json')['unchanged_statistics'], [1,2,3])
            self.assertEqual(epoch.read(root/'DONE.json')['results_sha256'], local.sha(root/'results.json'))
            self.assertIn('technical only', (root/'index.html').read_text())


def audit(technical_overlay, output):
    overlay = epoch.verify_overlay(technical_overlay)
    api = Path(overlay['api_config']).parent
    config = epoch.read(api/'config.json')
    folders = sorted(p for p in (api/'call_cache').iterdir() if p.is_dir())
    if len(folders) != 26:
        raise ValueError('Expected exact accepted preflight population of 26 calls')
    snapshots = {str(p):epoch.sha(p) for folder in folders for p in folder.iterdir() if p.is_file()}
    client = local.v7.shared.APIClient(client_args(config), api, local.LOCAL_SECRET)
    count = imported = inputs = outputs = 0
    with patch('urllib.request.urlopen', side_effect=AssertionError('Zero-network cache audit')):
        for folder in folders:
            request, saved = epoch.read(folder/'request.json'), epoch.read(folder/'call.json')
            payload = request['request']
            reused = client.cached_call(request['identity'], payload['messages'], payload['max_tokens'])
            if reused != saved or request['identity']['config_sha256'] != overlay['api_config_digest']:
                raise ValueError('Existing call or scientific identity changed')
            if not reused['usage_complete'] or reused['reasoning_tokens'] != 0 or reused['status'] != 'ok':
                raise ValueError('Cached call usage or status is invalid')
            native = epoch.read(folder/'response.json')
            if native['choices'][0]['message']['content'] != saved['text']:
                raise ValueError('Raw native output mismatch')
            if dict(model=native['model'],system_fingerprint=native['system_fingerprint']) != config['provider_identity']:
                raise ValueError('Native provider identity mismatch')
            usage = local.v7.shared.usage_fields(native)
            if any(saved[k] != usage[k] for k in ('input_tokens','output_tokens','reasoning_tokens','usage_complete')):
                raise ValueError('Native usage mismatch')
            count += 1
            imported += int('physical_origin' in saved)
            inputs += saved['input_tokens']; outputs += saved['output_tokens']
    if any(epoch.sha(path) != value for path,value in snapshots.items()):
        raise ValueError('Cache audit changed existing bytes')
    proof = dict(status='verified', physical_calls=count, imported_original_calls=imported,
        direct_new_preflight_calls=count-imported, new_network_calls=0, unchanged_cache_files=len(snapshots),
        input_tokens=inputs, output_tokens=outputs, provider_identity=config['provider_identity'],
        api_config_digest=overlay['api_config_digest'], technical_overlay_sha256=epoch.sha(technical_overlay),
        source_files_sha256=snapshots, quality_effect_values_observed=False)
    local.write(output, proof)
    print(json.dumps({k:v for k,v in proof.items() if k!='source_files_sha256'}), flush=True)


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='audit':
        audit(sys.argv[2], sys.argv[3])
    else:
        unittest.main()

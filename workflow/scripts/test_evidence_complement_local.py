#!/usr/bin/env python3
"""Local routing, approval and stage-order tests; synthetic, no research evidence."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_evidence_complement_local as local
import run_evidence_complement_local_formal as formal


class LocalRestartTests(unittest.TestCase):
    def test_private_http_only(self):
        self.assertEqual(local.local_endpoint('http://127.0.0.1:18081/v1/'), 'http://127.0.0.1:18081/v1')
        self.assertEqual(local.local_endpoint('http://127.0.0.1:18081/v1'), 'http://127.0.0.1:18081/v1')
        for url in ('https://api.example.com/v1', 'https://api.openai.com/v1',
                    'http://8.8.8.8:80/v1', 'http://127.0.0.1:80/v1?key=x',
                    'http://user:pass@127.0.0.1:80/v1', 'http://127.0.0.1:80/other'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                local.local_endpoint(url)

    def test_manifest_provider_server_must_agree(self):
        identity = dict(model=local.LOCAL_MODEL, system_fingerprint='local-fixed')
        manifest = dict(identity, server_source_sha256='source')
        ready = dict(identity, provider_identity=identity, model_manifest_sha256='manifest', source_sha256='source')
        local.verify_backend(manifest, identity, ready, 'manifest')
        for field in ('model', 'system_fingerprint', 'provider_identity', 'model_manifest_sha256', 'source_sha256'):
            changed = dict(ready, **{field:'wrong'})
            with self.subTest(field=field), self.assertRaises(ValueError):
                local.verify_backend(manifest, identity, changed, 'manifest')

    def test_proxy_bypass_and_redirect_refusal(self):
        with patch.object(local.urllib.request, 'install_opener') as install, \
             patch.object(local.urllib.request, 'build_opener') as build:
            local.configure_local_transport()
            handlers = build.call_args.args
            self.assertEqual(handlers[0].proxies, {})
            self.assertIsInstance(handlers[1], local.NoRedirect)
            install.assert_called_once_with(build.return_value)
        request = local.urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions')
        with self.assertRaises(local.urllib.error.HTTPError):
            local.NoRedirect().redirect_request(request, None, 302, 'redirect', {}, 'https://external.invalid')

    def test_unapproved_or_modified_gate_stops_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, overlay, gate = root/'source.py', root/'overlay.json', root/'gate.json'
            source.write_text('frozen')
            overlay.write_text('{}')
            value = dict(approved=False, backend='local_qwen25_7b', overlay=str(overlay),
                         expected_sha256={str(source):local.base.sha(source)})
            local.base.write(gate, value)
            args = SimpleNamespace(gate=str(gate), overlay=str(overlay))
            with self.assertRaisesRegex(ValueError, 'not approved'):
                local.verify_gate(args)
            value['approved'] = True
            local.base.write(gate, value)
            local.verify_gate(args)
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                local.verify_gate(args)

    def test_existing_hosted_output_rejected_before_read_or_calls(self):
        args = SimpleNamespace(prepared='/unused',output=str(local.ROOT/'runs/evidence_complement_v8/api_v1'))
        with patch.object(local, 'verify_frozen', side_effect=AssertionError('must reject before data')):
            with self.assertRaisesRegex(ValueError, 'new local namespace'):
                local.run(args)

    def test_existing_halt_not_silently_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root/'api';output.mkdir();(output/'HALTED.json').write_text('{}')
            args = SimpleNamespace(prepared='/unused',output=str(output))
            with patch.object(local,'LOCAL_ROOT',root):
                with self.assertRaisesRegex(ValueError,'halt'):
                    local.run(args)

    def test_local_driver_does_not_depend_on_v7_and_freezes_before_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            driver = formal.Driver.__new__(formal.Driver)
            driver.out = Path(directory)
            driver.args = SimpleNamespace(gate='local-gate')
            driver.gate = dict(overlay='local-overlay',prepared='prepared', provider_reference='local-identity',
                model_manifest='local-manifest',development_assets='dev-assets',reserve_assets='reserve-assets')
            commands=[]
            driver.command=lambda stage,args:commands.append((stage,args))
            driver.state=lambda *args,**kwargs:None
            driver.wait_for_v7=lambda: (_ for _ in ()).throw(AssertionError('v7 dependency'))
            with patch.object(formal,'read',return_value={'status':'complete_valid'}), \
                 patch.object(formal,'sha',return_value='hash'):
                driver.run()
            self.assertEqual([name for name,args in commands], ['preflight','development','reserve_freeze','confirmation','report'])
            self.assertIn('run_evidence_complement_local.py',commands[0][1][0])
            self.assertIn('--gate',commands[0][1])
            self.assertIn('--confirmation-freeze',commands[3][1])
            self.assertTrue((Path(directory)/'SCIENTIFIC_DONE.json').exists())

    def test_invalid_report_does_not_mark_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            driver=formal.Driver.__new__(formal.Driver)
            driver.out=Path(directory);driver.args=SimpleNamespace(gate='gate')
            driver.gate=dict(overlay='overlay',prepared='prepared',provider_reference='identity',
                model_manifest='manifest',development_assets='dev',reserve_assets='reserve')
            driver.command=lambda *args:None
            driver.state=lambda *args,**kwargs:None
            with patch.object(formal,'read',return_value={'status':'invalid'}):
                with self.assertRaisesRegex(RuntimeError,'scientific validity'):
                    driver.run()
            self.assertFalse((Path(directory)/'SCIENTIFIC_DONE.json').exists())


if __name__=='__main__':unittest.main()

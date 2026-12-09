#!/usr/bin/env python3
"""Offline tests of the durable v7 wrapper; never makes API or pod calls."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest


parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--wrapper', default='run_evidence_coverage_formal.sh')
options, test_args = parser.parse_known_args()
sys.argv = [sys.argv[0], *test_args]
WRAPPER = Path(options.wrapper)
if not WRAPPER.is_file():
    WRAPPER = Path(__file__).with_name(options.wrapper)
V3 = WRAPPER.stem.endswith('_v3')
SOURCE = WRAPPER.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
TREE = ast.parse(SOURCE)
PRELUDE = []
for node in TREE.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'parser' for t in node.targets):
        break
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef)):
        PRELUDE.append(node)
EMBEDDED = {
    node.targets[0].id: node.value.value for node in ast.walk(TREE)
    if isinstance(node, ast.Assign) and len(node.targets) == 1
    and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)
    and isinstance(node.value.value, str) and node.targets[0].id.endswith('_code')
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExecutionChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='v7-wrapper-test-')
        self.root = Path(self.temporary.name)
        self.base = self.root/'runs/evidence_coverage_v7'
        self.base.mkdir(parents=True)
        self.gate_path = self.base/'gates'/('technical_preflight_v3_approved.json' if V3 else 'technical_preflight_approved.json')
        self.gate_path.parent.mkdir()
        self.ns = {}
        exec(compile(ast.Module(body=PRELUDE, type_ignores=[]), str(WRAPPER), 'exec'), self.ns)
        self.api = self.base/('api_v3' if V3 else 'api')
        self.ns.update(ROOT=self.root, BASE=self.base, API_BASE=self.api, GATE=self.gate_path,
                       OWNS_EXECUTION=True, time=types.SimpleNamespace(sleep=lambda _: time.sleep(.001)))
        self.protocol = self.root/'configs'/('evidence_coverage_v7_protocol_v3.json' if V3 else 'evidence_coverage_v7_protocol.json')
        self.protocol.parent.mkdir()
        self.protocol.write_text('{}')
        self.checkpoint = self.base/'backend/cf.npz'
        self.checkpoint.parent.mkdir()
        self.checkpoint.write_bytes(b'test only')
        required = sorted(next(ast.literal_eval(n.value) for n in ast.walk(TREE)
                         if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'required' for t in n.targets)))
        (self.root/'scripts').mkdir()
        for name in required:
            (self.root/'scripts'/name).write_text('test fixture\n')
        self.code = self.root/'scripts'/required[0]
        self.gate_value = dict(approved=True,
            code_sha256={str(p.relative_to(self.root)): digest(p) for p in (self.root/'scripts').iterdir()},
            input_sha256={str(self.protocol.relative_to(self.root)): digest(self.protocol)},
            protocol_sha256=digest(self.protocol), checkpoint_sha256=digest(self.checkpoint))
        self.gate_path.write_text(json.dumps(self.gate_value))

    def tearDown(self):
        self.temporary.cleanup()

    def run_code(self, key, *args):
        return subprocess.run([sys.executable, '-c', EMBEDDED[key], *map(str, args)],
                              cwd=self.root, capture_output=True, text=True)

    def test_gate_valid_and_code_drift(self):
        self.ns['gate']()
        self.code.write_text('changed')
        with self.assertRaisesRegex(RuntimeError, 'Gate hash drift'):
            self.ns['gate']()

    def test_gate_requires_approval_shared_client_and_no_halt(self):
        self.gate_value['approved'] = False
        self.gate_path.write_text(json.dumps(self.gate_value))
        with self.assertRaisesRegex(RuntimeError, 'not been approved'):
            self.ns['gate']()
        self.gate_value['approved'] = True
        removed = self.gate_value['code_sha256'].pop('scripts/run_memory_boundary_api.py')
        self.gate_path.write_text(json.dumps(self.gate_value))
        with self.assertRaisesRegex(RuntimeError, 'every execution'):
            self.ns['gate']()
        self.gate_value['code_sha256']['scripts/run_memory_boundary_api.py'] = removed
        self.gate_path.write_text(json.dumps(self.gate_value))
        self.api.mkdir()
        (self.api/'HALTED.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'protocol halt'):
            self.ns['gate']()

    def fixture_stage(self):
        source, output = self.root/'source', self.root/'output'
        source.write_text('input')
        command = [sys.executable, '-c', 'from pathlib import Path; p=Path("output"); p.write_text(p.read_text()+"x" if p.exists() else "x")']
        return source, output, command

    def test_completed_stage_resumes_without_running_and_rejects_input_drift(self):
        source, output, command = self.fixture_stage()
        execute = self.ns['execute']
        execute('test', command, inputs=[source], outputs=[output])
        execute('test', command, inputs=[source], outputs=[output])
        self.assertEqual(output.read_text(), 'x')
        source.write_text('drift')
        with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
            execute('test', command, inputs=[source], outputs=[output])

    def test_completed_stage_rejects_output_drift(self):
        source, output, command = self.fixture_stage()
        self.ns['execute']('test', command, inputs=[source], outputs=[output])
        output.write_text('drift')
        with self.assertRaisesRegex(RuntimeError, 'output changed'):
            self.ns['execute']('test', command, inputs=[source], outputs=[output])

    def test_failed_stage_has_no_completion_record_and_outer_handler_marks_halted(self):
        with self.assertRaisesRegex(RuntimeError, 'exited 3'):
            self.ns['execute']('failed', [sys.executable, '-c', 'raise SystemExit(3)'])
        self.assertFalse((self.base/('execution_stages_v3' if V3 else 'execution_stages')/'failed.json').exists())
        main = next(n for n in TREE.body if isinstance(n, ast.Try))
        synthetic = ast.Try(body=ast.parse("raise RuntimeError('offline test failure')").body,
                            handlers=main.handlers, orelse=[], finalbody=[])
        with self.assertRaisesRegex(RuntimeError, 'offline test'):
            exec(compile(ast.fix_missing_locations(ast.Module(body=[synthetic], type_ignores=[])),
                         str(WRAPPER), 'exec'), self.ns)
        status = json.loads((self.base/('execution_status_v3.json' if V3 else 'execution_status.json')).read_text())
        self.assertEqual((status['status'], status['stage']), ('halted', 'failed'))

    def test_development_snapshot_ignores_confirmation_growth_and_rejects_development_growth(self):
        source, frozen = self.root/'ledger.jsonl', self.root/'snapshot.jsonl'
        source.write_text(json.dumps(dict(phase='development', call_id='dev1'))+'\n')
        first = self.run_code('ledger_code', source, frozen)
        self.assertEqual(first.returncode, 0, first.stderr)
        frozen_bytes = frozen.read_bytes()
        with source.open('a') as f:
            f.write(json.dumps(dict(phase='confirmation', call_id='confirm1'))+'\n')
        second = self.run_code('ledger_code', source, frozen)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(frozen_bytes, frozen.read_bytes())
        with source.open('a') as f:
            f.write(json.dumps(dict(phase='development', call_id='dev2'))+'\n')
        third = self.run_code('ledger_code', source, frozen)
        self.assertNotEqual(third.returncode, 0)
        self.assertIn('Frozen development ledger changed', third.stderr)
        self.assertEqual(frozen_bytes, frozen.read_bytes())

    def test_freeze_writes_hashes_and_rejects_cached_confirmation_without_predictions(self):
        api = self.base/'api'
        api.mkdir()
        output, predictions = self.base/'freeze.json', api/'confirmation/predictions.jsonl'
        inputs = json.dumps([str(self.protocol)])
        result = self.run_code('freeze_code', output, predictions, inputs, api)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text())['input_sha256'][str(self.protocol)], digest(self.protocol))
        output.unlink()
        cache = api/'call_cache/abc'
        cache.mkdir(parents=True)
        (cache/'request.json').write_text(json.dumps(dict(identity=dict(phase='confirmation'))))
        result = self.run_code('freeze_code', output, predictions, inputs, api)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('cached requests predate freeze', result.stderr)
        self.assertFalse(output.exists())

    def test_freeze_rejects_confirmation_attempts_without_predictions(self):
        api = self.base/'api'
        api.mkdir()
        (api/'calls.jsonl').write_text(json.dumps(dict(phase='confirmation', call_id='x'))+'\n')
        output = self.base/'freeze.json'
        result = self.run_code('freeze_code', output, api/'confirmation/predictions.jsonl',
                               json.dumps([str(self.protocol)]), api)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ledger entries predate freeze', result.stderr)
        self.assertFalse(output.exists())

    def test_api_commands_use_matching_phase_assets_and_faulthandler_in_v3(self):
        command = self.ns['api']('confirmation', 'confirmation', aux=True)
        version = '_v3' if V3 else ''
        self.assertIn('scripts/run_evidence_coverage_api'+version+'.py', command)
        self.assertEqual(command[command.index('--requests')+1],
                         'runs/evidence_coverage_v7/prepared/confirmation'+version+'/requests.json')
        self.assertEqual(command[command.index('--auxiliary-json')+1],
                         'runs/evidence_coverage_v7/auxiliary'+version+'/jobs.json')
        if V3:
            self.assertEqual(command[:3], ['python', '-X', 'faulthandler'])
            self.assertEqual(command[command.index('--protocol')+1],
                             'configs/evidence_coverage_v7_protocol_v3.json')
            development = self.ns['api']('pilot', 'development')
            self.assertEqual(development[development.index('--text')+1],
                             'runs/evidence_coverage_v7/text/development/text.json')


if __name__ == '__main__':
    unittest.main()

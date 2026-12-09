"""CPU-only wrapper contracts; HTTP and native tool dependencies are stubbed.

The runner and its real no-retry Client execute. A real native-Map preflight is
still required separately; these stubs verify the wrapper's ordering contract.
"""
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import cross_domain_transfer_run as run
from test_cross_domain_transfer_analysis import fixture


def request_fixture():
    row = fixture(1)[0][0]
    row.update(request='Recommend the next target-domain item.', prediction_timestamp=200,
               candidate_metadata={item: {'title': 'Title ' + item, 'categories': 'category', 'brand': 'brand'} for item in row['candidates']})
    row['history_facts'] = [{'fact_id': 'T1', 'item_id': 'old-target', 'timestamp': 100, 'rating': 5,
                             'title': 'Target fact title', 'source': 'ratings', 'domain': 'target'}]
    row['source_history_facts'] = [{'fact_id': 'S1', 'item_id': 'old-source', 'timestamp': 150, 'rating': 2,
                                    'title': 'Source fact title', 'source': 'ratings', 'domain': 'source'}]
    for key in ('history_facts', 'source_history_facts'):
        row[key + '_sha256'] = run.digest(row[key])
    row['candidate_pool_sha256'] = run.digest(row['candidates'])
    row['memories']['combined'] = row['memories']['target'] + '\n\n' + row['memories']['source']
    return row


class FakeCorpus:
    def __init__(self, row):
        self.items = {i + 1: item for i, item in enumerate(row['candidates'])}
        self.ids = {item: i for i, item in self.items.items()}
        self.map_calls = []


class FakeBuffer:
    def __init__(self, corpus, num_limit):
        self.ids = list(range(1, num_limit + 1))

    def get(self):
        return list(self.ids)

    def push(self, name, ids):
        self.ids = list(ids)


class FakeFrozenTool:
    name = 'Fixed Behavior Ranking Tool'

    def __init__(self, corpus, buffer, state):
        self.corpus, self.buffer, self.state, self.calls = corpus, buffer, state['full'], []

    def run(self, inputs):
        self.buffer.push(self.name, [self.corpus.ids[item] for item in self.state['ranking']])
        self.calls.append({'ranking': list(self.state['ranking']),
                           'raw_scores': [self.state['raw_scores'][item] for item in self.state['ranking']]})
        return 'Executed frozen CF.'


class FakeMap:
    def __init__(self, name, description, corpus, buffer, max_rec_num):
        self.name, self.corpus, self.buffer = name, corpus, buffer

    def run(self, inputs):
        return '\n'.join(self.corpus.convert_id_2_info(self.buffer.get(), ['title'])['title'])


class FakeBox:
    def __init__(self, name, description, tools):
        self.tools = {key.split('. ', 1)[-1]: value for key, value in tools.items()}

    def run(self, plan):
        output = []
        for step in json.loads(plan):
            output.append(self.tools[step['tool_name']].run(json.dumps(step['input'])))
        return True, '\n'.join(output)


def fake_dependencies():
    return patch.dict('sys.modules', {
        'run_fixed_candidate_pilot': SimpleNamespace(FixedCorpus=FakeCorpus, FrozenSVDTool=FakeFrozenTool),
        'tool_safety_adapter': SimpleNamespace(make_safe_candidate_buffer_class=lambda cls: cls,
                                               make_safe_toolbox_class=lambda cls: cls)})


def run_fixture(root, row):
    fixture_dir, output_dir = root / 'fixture', root / 'shard0'
    fixture_dir.mkdir(); output_dir.mkdir()
    (fixture_dir / 'requests.jsonl').write_text(json.dumps(row) + '\n')
    for name in ('manifest.json', 'protocol.json'):
        (fixture_dir / name).write_text('{}\n')
    (fixture_dir / 'selection.json').write_text(json.dumps({'smoke_request_ids': [row['request_id']]}))
    args = SimpleNamespace(fixture_dir=fixture_dir, output_dir=output_dir, engine='test-model', base_url='http://127.0.0.1:1/v1',
                           shard_index=0, num_shards=1, request_ids_file=None, preflight_only=False, resume=False, timeout=1)
    config = run.configuration(args, [row])
    lock_path = root / 'EXECUTION_LOCK.json'
    lock_path.write_text(json.dumps({'status': 'PASS', 'fixture_inputs': config['fixture_inputs'], 'source_hashes': config['source_hashes']}))
    (root / 'SMOKE_GATE.json').write_text(json.dumps({'status': 'PASS', 'execution_lock_sha256': run.file_hash(lock_path)}))
    return args


class ProtocolContracts(unittest.TestCase):
    def test_both_domains_require_strict_past_and_unchanged_target_memory(self):
        original = request_fixture()
        run.validate_request(original)
        for key in ('history_facts', 'source_history_facts'):
            changed = copy.deepcopy(original)
            changed[key][0]['timestamp'] = changed['prediction_timestamp']
            changed[key + '_sha256'] = run.digest(changed[key])
            with self.subTest(history=key):
                with self.assertRaisesRegex(ValueError, 'future history'):
                    run.validate_request(changed)
        changed = copy.deepcopy(original)
        changed['memories']['target'] = 'Changed target facts'
        with self.assertRaisesRegex(ValueError, 'target memory changed'):
            run.validate_request(changed)

    def test_labels_and_tool_specific_cf_display_are_rejected(self):
        changed = request_fixture()
        changed['target_item_id'] = changed['candidates'][0]
        with self.assertRaisesRegex(ValueError, 'labels in runner input'):
            run.validate_request(changed)
        changed = request_fixture()
        changed['candidate_orders']['cf'] = changed['tool_states']['cross']['ranking']
        with self.assertRaisesRegex(ValueError, 'shared CF display order mismatch'):
            run.validate_request(changed)

    def test_tool_states_keep_identical_display_but_their_own_scores(self):
        row = request_fixture()
        with fake_dependencies():
            for order in run.ORDERS:
                tools = {name: run.build_tool(row, name, order, (FakeBuffer, FakeBox, FakeMap)) for name in ('target', 'cross')}
                expected = [row['candidate_aliases'][item] for item in row['candidate_orders'][order]]
                for name, tool in tools.items():
                    self.assertEqual([record['id'] for record in tool['records']], expected)
                    self.assertEqual(len(tool['trace']), 3)
                    for item, record in zip(row['candidate_orders'][order], tool['records']):
                        self.assertEqual(record['cf_rank'], row['tool_states'][name]['ranking'].index(item) + 1)
                        self.assertEqual(record['cf_score'], row['tool_states'][name]['raw_scores'][item])
                self.assertNotEqual(tools['target']['records'], tools['cross']['records'])

    def test_missing_or_unbound_gates_fail_before_any_http(self):
        for missing in ('EXECUTION_LOCK.json', 'SMOKE_GATE.json', 'unbound_smoke_gate'):
            with self.subTest(gate=missing), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = run_fixture(root, request_fixture())
                if missing == 'unbound_smoke_gate':
                    (root / 'SMOKE_GATE.json').write_text(json.dumps({'status': 'PASS', 'execution_lock_sha256': 'wrong'}))
                else:
                    (root / missing).unlink()
                with patch('urllib.request.urlopen') as http:
                    with self.assertRaisesRegex(ValueError, 'lock|gate'):
                        run.run_locked(args)
                    http.assert_not_called()

    def test_invalid_output_is_recorded_once_and_resume_reuses_all_calls(self):
        row = request_fixture()
        sent = []

        class Response:
            def __init__(self, value):
                self.value = value
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps(self.value).encode()

        def http_stub(request, timeout):
            if isinstance(request, str):
                self.assertTrue(request.endswith('/models'))
                return Response({'data': [{'id': 'test-model'}]})
            sent.append(json.loads(request.data))
            return Response({'choices': [{'message': {'content': json.dumps({'ranking': ['C01'] * 10})}, 'finish_reason': 'stop'}],
                             'usage': {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = run_fixture(root, row)
            output_dir = args.output_dir
            with fake_dependencies(), patch.object(run, 'load_classes', return_value=(FakeBuffer, FakeBox, FakeMap)), \
                    patch('urllib.request.urlopen', side_effect=http_stub), redirect_stdout(io.StringIO()):
                run.run_locked(args)
                self.assertEqual(len(sent), 8)
                args.resume = True
                run.run_locked(args)
            self.assertEqual(len(sent), 8)
            saved = [json.loads(line) for line in (output_dir / 'results.jsonl').read_text().splitlines()]
            self.assertEqual(len(saved), 8)
            self.assertTrue(all(not result['valid'] and result['ranking'] == [] and result['errors'] == ['duplicate_id'] for result in saved))
            self.assertEqual(len(list((output_dir / 'calls').glob('*.started.json'))), 8)
            for offset in (0, 4):
                memories = [payload['messages'][1]['content'].split('\n\nUser memory:\n', 1)[1].split('\n\nActual recommendation tool output', 1)[0] for payload in sent[offset:offset + 4]]
                self.assertEqual(memories, [row['memories']['target'], row['memories']['combined'], row['memories']['target'], row['memories']['combined']])


if __name__ == '__main__':
    unittest.main()

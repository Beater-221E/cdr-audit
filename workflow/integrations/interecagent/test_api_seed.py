"""CPU-only payload test: real Audit wrapper, fake transport, no model/API."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from native_smoke import Audit
from run_fixed_candidate_pilot import parser

class SeedPayloadTest(unittest.TestCase):
    def test_default_and_explicit_seeds_reach_transport_and_audit(self):
        for seed in (None, 0, 1, 2):
            with self.subTest(seed=seed), TemporaryDirectory() as directory:
                received = []
                response = SimpleNamespace(model_dump=lambda **kw: {'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}})
                def create(**kw):
                    received.append(kw)
                    return response
                resource = SimpleNamespace(create=create)
                llm = SimpleNamespace(openai_client=SimpleNamespace(chat=SimpleNamespace(completions=resource), max_retries=0))
                audit = Audit(Path(directory), 'synthetic-seed-test')
                audit.wrap_client(llm, seed=seed)
                resource.create(model='fake', messages=[], temperature=1, stop=['STOP'])
                sent = received[0]
                self.assertEqual(sent['temperature'], 1)
                self.assertEqual(sent['stop'], ['STOP'])
                self.assertEqual('seed' in sent, seed is not None)
                if seed is not None:
                    self.assertEqual(sent['seed'], seed)
                logged = json.loads((Path(directory) / 'events.jsonl').read_text().splitlines()[0])
                self.assertEqual(logged['parameters'], sent)

    def test_cli_defaults(self):
        self.assertIsNone(parser().parse_args(['--output-dir', '/tmp/not-created']).seed)
        self.assertEqual(parser().parse_args(['--output-dir', '/tmp/not-created', '--seed', '0']).seed, 0)

    def test_invalid_seed_rejected_before_transport(self):
        with TemporaryDirectory() as directory:
            audit = Audit(Path(directory), 'synthetic')
            for value in (-1, 2**32, True, '0'):
                with self.assertRaises(ValueError):
                    audit.wrap_client(None, seed=value)

if __name__ == '__main__':
    unittest.main()

"""Pure CPU server-ledger regression tests; no model loaded or contacted."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from serve_local import complete_and_deliver, split_stop, validate, MODEL


class CompletionLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.generated = 0
        self.deliveries = []
        self.usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
        self.headers = {"X-Experiment-Run": "run1", "X-Experiment-Client-Call": "call1"}

    def tearDown(self):
        self.temp.cleanup()

    def generate_fixture(self, payload):
        self.generated += 1
        return "answer", "stop", self.usage, {"requested": payload, "usage": self.usage}

    def read_rows(self):
        return [json.loads(line) for line in (self.directory / "requests.jsonl").read_text().splitlines()]

    def test_delivery_disconnect_keeps_one_physical_usage_row(self):
        def disconnected(status, body):
            self.deliveries.append((status, body))
            raise BrokenPipeError("fixture client disconnected")
        status, delivered = complete_and_deliver(lambda: {"fixture": True}, self.generate_fixture,
                                                  disconnected, self.directory, "physical1", time.time(), self.headers)
        self.assertEqual((status, delivered), (200, False))
        self.assertEqual(self.generated, 1)
        self.assertEqual(len(self.deliveries), 1)
        rows = self.read_rows()
        physical = [row for row in rows if row["record_type"] == "physical_completion"]
        delivery = [row for row in rows if row["record_type"] == "delivery"]
        self.assertEqual(len(physical), 1)
        self.assertEqual(len(delivery), 1)
        self.assertEqual(physical[0]["status"], "ok")
        self.assertEqual(physical[0]["usage"], self.usage)
        self.assertNotIn("usage", delivery[0])
        for row in rows:
            self.assertEqual(row["request_id"], "physical1")
            self.assertEqual(row["client_run_id"], "run1")
            self.assertEqual(row["client_call_id"], "call1")

    def test_success_has_one_physical_row(self):
        result = complete_and_deliver(lambda: {}, self.generate_fixture,
                                      lambda status, body: self.deliveries.append((status, body)),
                                      self.directory, "physical2", time.time(), self.headers)
        self.assertEqual(result, (200, True))
        self.assertEqual(self.generated, 1)
        self.assertEqual(len(self.read_rows()), 1)
        self.assertEqual(self.deliveries[0][1]["usage"], self.usage)

    def test_bad_input_is_one_unknown_usage_error_without_generation(self):
        def bad_input():
            raise ValueError("fixture invalid JSON")
        result = complete_and_deliver(bad_input, self.generate_fixture,
                                      lambda status, body: self.deliveries.append((status, body)),
                                      self.directory, "physical3", time.time(), self.headers)
        self.assertEqual(result, (400, True))
        self.assertEqual(self.generated, 0)
        rows = self.read_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_type"], "physical_completion")
        self.assertEqual(rows[0]["status"], "error")
        self.assertIsNone(rows[0]["usage"])
        self.assertEqual(rows[0]["client_call_id"], "call1")

    def test_requested_stop_and_temperatures_are_retained(self):
        for temperature in (0, 1):
            payload = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}],
                       "temperature": temperature, "stop": ["Observation:", "observation"], "max_tokens": 512}
            _, cap, effective, stops, _, _ = validate(payload)
            self.assertEqual(cap, 512)
            self.assertEqual(effective, temperature)
            self.assertEqual(stops, payload["stop"])
        self.assertEqual(split_stop("plan\nObservation: tool", ["Observation:"]), ("plan\n", "Observation:"))


if __name__ == "__main__":
    unittest.main()

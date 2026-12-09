"""Offline regression checks for delivery accounting and finish failure gates."""
import json
from pathlib import Path
import tempfile
import unittest

from cross_domain_transfer_recovered_completion_audit import delivery_accounting, unique, validate_recovery
from cross_domain_transfer_recovered_finish import wait_for_attempt


class RecoveryAuditTests(unittest.TestCase):
    def test_delivery_failure_is_preserved(self):
        report = delivery_accounting({"ok", "recovered"}, {"ok"}, "recovered",
                                     [{"row": {"client_call_id": "recovered"}}])
        self.assertEqual(report["historical_delivery_failure_rows"], 1)
        self.assertEqual(report["server_recovered_rows"], 1)
        self.assertFalse(report["original_http_delivery_received_for_recovered_call"])

    def test_missing_or_duplicate_failure_rejected(self):
        for rows in ([], [{"row": {"client_call_id": "r"}}] * 2):
            with self.assertRaises(ValueError):
                delivery_accounting({"r"}, set(), "r", rows)

    def test_existing_http_receipt_cannot_be_recovered_again(self):
        with self.assertRaises(ValueError):
            delivery_accounting({"r"}, {"r"}, "r", [{"row": {"client_call_id": "r"}}])

    def test_physical_duplicates_rejected_not_deduplicated(self):
        with self.assertRaises(ValueError):
            unique([{"id": 1}, {"id": 1}], lambda row: row["id"], "physical generation")

    def test_false_http_provenance_rejected_before_io(self):
        doc = {"schema": "cross_domain_transfer_delivery_recovery_v1", "verification_passed": True,
               "errors": [], "original_http_delivery_received": True}
        with self.assertRaisesRegex(ValueError, "HTTP receipt"):
            validate_recovery(doc, Path("unused"), {}, {}, {})

    def test_timeout_does_not_create_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, "timed out"):
                wait_for_attempt(path, 0, .01)
            self.assertEqual(list(path.iterdir()), [])

    def test_failure_marker_takes_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ("COMPLETE", "FAILED"):
                (path / (name + ".json")).write_text(json.dumps({"status": "PASS"}))
            with self.assertRaisesRegex(ValueError, "FAILED"):
                wait_for_attempt(path, 1, .01)


if __name__ == "__main__":
    unittest.main()

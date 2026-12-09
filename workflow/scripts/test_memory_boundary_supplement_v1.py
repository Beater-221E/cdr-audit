#!/usr/bin/env python3
"""Offline safeguards for the memory-boundary supplement; never calls a model."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import run_memory_boundary_supplement_v1 as supplement
from analyze_memory_boundary_supplement_v1 import paired_bootstrap


def example_row():
    candidates = [
        {
            "alias": f"item_{index:02d}",
            "item_id": f"product_{index:02d}",
            "text": f"候选商品 {index}: literal cf_rank and cf_score text",
            "cf_score": 0.75 - index / 100,
            "cf_rank": index + 1,
        }
        for index in range(50)
    ]
    return {
        "user_id": "offline-test-user",
        "request_id": "offline-test-event",
        "source_domain": "Office_Products",
        "target_domain": "Industrial_and_Scientific",
        "source_text": "原始事实：Acme 标签纸，评分 4，型号 X-17。",
        "candidates": candidates,
        "cf_ranking": [candidate["alias"] for candidate in candidates[:10]],
        "target_item_id": candidates[4]["item_id"],
    }


def normalize_json_messages(payload):
    """Compare JSON meaning while retaining exact decoded evidence strings."""
    result = copy.deepcopy(payload)
    for message in result["messages"]:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            message["content"] = json.loads(content)
        except json.JSONDecodeError:
            pass
    return result


def candidate_document(payload):
    for message in normalize_json_messages(payload)["messages"]:
        content = message.get("content")
        if isinstance(content, dict) and isinstance(content.get("candidates"), list):
            return content
    raise AssertionError("Payload has no JSON candidate document")


class PayloadInterventionTests(unittest.TestCase):
    def setUp(self):
        self.row = example_row()
        # The sentence is intentionally also present in evidence.  Removing it
        # globally would silently change the source input and must fail.
        self.evidence = (
            '品牌：Acme；型号 X-17；literal "cf_score": 0.42\n'
            + supplement.CF_SENTENCE
            + "此处是固定证据中的原文，必须逐字保留。"
        )

    def test_p1_changes_only_model(self):
        before = copy.deepcopy(self.row)
        original = supplement.base.reader_payload(self.row, self.evidence)
        expected = copy.deepcopy(original)
        expected["model"] = "Mistral-7B-Instruct-v0.3"
        actual = supplement.payload_for(
            self.row, self.evidence, "p1_reader_replication", expected["model"],
        )
        self.assertEqual(actual, expected)
        self.assertEqual(self.row, before, "Payload creation mutated prepared data")

    def test_p2_changes_only_cf_fields_and_system_sentence(self):
        before = copy.deepcopy(self.row)
        original = supplement.base.reader_payload(self.row, self.evidence)
        expected = normalize_json_messages(original)
        sentence_seen = False
        for message in expected["messages"]:
            content = message.get("content")
            if message.get("role") == "system" and isinstance(content, str):
                sentence_seen |= supplement.CF_SENTENCE in content
                message["content"] = content.replace(supplement.CF_SENTENCE, "")
            elif isinstance(content, dict) and "candidates" in content:
                for candidate in content["candidates"]:
                    candidate.pop("cf_score")
                    candidate.pop("cf_rank")
        self.assertTrue(sentence_seen, "Test no longer covers the original CF instruction")
        actual = supplement.payload_for(
            self.row, self.evidence, "p2_cf_fields", supplement.base.MODEL,
        )
        self.assertEqual(normalize_json_messages(actual), expected)
        self.assertEqual(self.row, before, "P2 mutated the shared prepared row")

        old_document = candidate_document(original)
        new_document = candidate_document(actual)
        self.assertEqual(
            [candidate["alias"] for candidate in old_document["candidates"]],
            [candidate["alias"] for candidate in new_document["candidates"]],
            "CF candidate order changed",
        )
        for name, value in old_document.items():
            if name == "candidates":
                continue
            self.assertEqual(new_document[name], value)
            if isinstance(value, str):
                self.assertEqual(new_document[name].encode("utf-8"), value.encode("utf-8"))
        for old, new in zip(old_document["candidates"], new_document["candidates"]):
            self.assertNotIn("cf_score", new)
            self.assertNotIn("cf_rank", new)
            self.assertEqual(new, {key: value for key, value in old.items()
                                   if key not in ("cf_score", "cf_rank")})


class LedgerSafetyTests(unittest.TestCase):
    def test_started_request_without_done_refuses_resume(self):
        with tempfile.TemporaryDirectory(prefix="memory-ledger-test-") as directory:
            path = Path(directory) / "ledger.jsonl"
            ledger = supplement.base.Ledger(path, "config-test")
            ledger.append({"event": "START", "call_id": "request-a", "config_hash": "config-test"})
            with self.assertRaisesRegex(RuntimeError, "AMBIGUOUS_REQUESTS"):
                supplement.base.Ledger(path, "config-test")

    def test_completed_request_cannot_start_again(self):
        with tempfile.TemporaryDirectory(prefix="memory-ledger-test-") as directory:
            path = Path(directory) / "ledger.jsonl"
            ledger = supplement.base.Ledger(path, "config-test")
            ledger.append({"event": "START", "call_id": "request-a", "config_hash": "config-test"})
            ledger.append({"event": "DONE", "call_id": "request-a", "config_hash": "config-test"})
            resumed = supplement.base.Ledger(path, "config-test")
            with self.assertRaises(RuntimeError):
                resumed.append({"event": "START", "call_id": "request-a", "config_hash": "config-test"})


class ReaderValidationTests(unittest.TestCase):
    def setUp(self):
        self.row = example_row()
        self.aliases = [candidate["alias"] for candidate in self.row["candidates"][:10]]

    def response(self, raw_output):
        return {
            "response_model": supplement.base.MODEL,
            "usage": {"prompt_tokens": 1, "completion_tokens": 10, "total_tokens": 11},
            "transport_error": None,
            "finish_reason": "stop",
            "raw_output": raw_output,
        }

    def assert_rejected(self, raw_output):
        result = supplement.base.validate_reader(self.response(raw_output), self.row)
        self.assertIs(result["valid"], False)
        self.assertTrue(result["validation_errors"])
        self.assertIs(result["fallback_used"], True)
        self.assertEqual(result["ranking"], self.row["cf_ranking"])

    def test_valid_json_ranking_is_accepted(self):
        result = supplement.base.validate_reader(
            self.response(json.dumps({"ranking": self.aliases})), self.row,
        )
        self.assertIs(result["valid"], True)
        self.assertIs(result["fallback_used"], False)
        self.assertEqual(result["ranking"], self.aliases)

    def test_duplicate_alias_is_rejected(self):
        aliases = self.aliases[:-1] + [self.aliases[0]]
        self.assert_rejected(json.dumps({"ranking": aliases}))

    def test_markdown_wrapper_is_rejected(self):
        self.assert_rejected("```json\n" + json.dumps({"ranking": self.aliases}) + "\n```")

    def test_wrong_ranking_lengths_are_rejected(self):
        for length in (0, 9, 11):
            with self.subTest(length=length):
                aliases = [candidate["alias"] for candidate in self.row["candidates"][:length]]
                self.assert_rejected(json.dumps({"ranking": aliases}))

    def test_unknown_alias_is_rejected(self):
        self.assert_rejected(json.dumps({"ranking": self.aliases[:-1] + ["unknown-alias"]}))


class BootstrapTests(unittest.TestCase):
    def test_zero_paired_differences_have_zero_estimates_and_intervals(self):
        # Unequal component sizes and domain shares exercise the weighted
        # denominator as well as the trivial zero-value property.
        components = ["a", "a", "b", "b", "b", "c", "c", "d", "d", "d", "e", "e"]
        domains = ["domain-a"] * 5 + ["domain-b"] * 7
        result = paired_bootstrap(
            np.zeros((12, 2), dtype=float), components, domains,
            ["main", "interaction"], replicates=500, seed=20261111,
        )
        self.assertEqual(set(result), {"main", "interaction"})
        for comparison in result.values():
            self.assertEqual(comparison["estimate"], 0.0)
            self.assertEqual(comparison["ci95"], [0.0, 0.0])
            self.assertEqual(comparison["ci97_5"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

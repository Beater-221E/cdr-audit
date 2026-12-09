#!/usr/bin/env python3
"""CPU-only boundary tests for the ending-token audit adapter."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

SPEC = importlib.util.spec_from_file_location("encoder_audit", Path(__file__).with_name("run_memory_revision_encoder.py"))
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class AdapterBoundaryTests(unittest.TestCase):
    def test_suffix_equal_to_padding_stays_attended(self):
        ids, mask = AUDIT.pad_batch([[7, 8, AUDIT.END_ID], [9, AUDIT.END_ID]], AUDIT.END_ID)
        self.assertEqual(ids[1].tolist(), [AUDIT.END_ID, 9, AUDIT.END_ID])
        self.assertEqual(mask[1].tolist(), [0, 1, 1])

    def test_384_content_boundary_and_weight_excludes_suffix(self):
        content = list(range(385))
        chunks = [content[i:i + AUDIT.CHUNK] for i in range(0, len(content), AUDIT.CHUNK)]
        self.assertEqual([len(ch) for ch in chunks], [384, 1])
        self.assertEqual([len(ch + [AUDIT.END_ID]) for ch in chunks], [385, 2])
        left, right = np.array([1., 0.]), np.array([0., 1.])
        actual = AUDIT.combine([left, right], [384, 1])
        expected = np.array([384., 1.]); expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)

    def test_rrf_endpoints_ties_and_ndcg_boundary(self):
        row = {"target_item_id": "b", "candidates": [
            {"item_id": "a", "alias": "X", "cf_rank": 1},
            {"item_id": "b", "alias": "Y", "cf_rank": 2},
            {"item_id": "c", "alias": "Z", "cf_rank": 3}]}
        score = {"X": 0., "Y": 1., "Z": 1.}
        self.assertEqual(AUDIT.rank(row, score, 0), ["X", "Y", "Z"])
        self.assertEqual(AUDIT.rank(row, score, 1), ["Y", "Z", "X"])
        self.assertEqual(AUDIT.ndcg(row, ["Y"]), 1.)
        self.assertEqual(AUDIT.ndcg(row, ["X"]), 0.)
        self.assertAlmostEqual(AUDIT.ndcg(row, ["X", "Y"]), 1 / np.log2(3))

    def test_cache_rejects_adapter_identity_mismatch(self):
        vector = np.array([1., 0.], dtype=np.float32)
        doc = {"content_ids_sha256": "ids", "ranges": [[0, 3]]}
        metadata = {"text_sha256": "text", "adapter_identity_sha256": "correct",
                    "content_ids_sha256": "ids", "ranges": [[0, 3]],
                    "vector_sha256": AUDIT.hashlib.sha256(vector.tobytes()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.npz"
            AUDIT.atomic_npz(path, vector=vector, metadata=np.array(json.dumps(metadata)))
            np.testing.assert_equal(AUDIT.load_cache(path, "text", "correct", doc), vector)
            with self.assertRaises(AssertionError):
                AUDIT.load_cache(path, "text", "wrong", doc)

    def test_drift_gate_rejects_opposite_vectors(self):
        result = AUDIT.compare_vectors(np.array([1., 0.]), np.array([-1., 0.]))
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()

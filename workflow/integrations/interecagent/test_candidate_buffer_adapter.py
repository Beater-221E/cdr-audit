"""CPU-only regression tests using the official class and actual Beauty IDs.

Run in the reproduction environment after dependencies/resources are present:
  python integrations/interecagent/test_candidate_buffer_adapter.py
No BaseGallery instance, embedding inference, or LLM request is created.
"""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party/RecAI/InteRecAgent"
RESOURCE = ROOT / "third_party/artifacts/interecagent/resources/beauty_product"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["DOMAIN"] = "beauty_product"

from candidate_buffer_adapter import catalog_item_ids, make_candidate_buffer_class


class TableOnlyGallery:
    def __init__(self, frame):
        self.corups = frame

    def __len__(self):
        return len(self.corups)


class CandidateBufferBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from llm4crs.buffer import CandidateBuffer
        settings = json.loads((RESOURCE / "settings.json").read_text())
        frame = pd.read_feather(RESOURCE / settings["GAME_INFO_FILE"])
        cls.real_gallery = TableOnlyGallery(frame.set_index("id"))
        cls.actual = catalog_item_ids(cls.real_gallery)
        cls.upstream = CandidateBuffer
        cls.patched = make_candidate_buffer_class(CandidateBuffer)
        cls.pd = pd

    def test_real_beauty_tail_is_present_at_init_and_clear(self):
        original = self.upstream(self.real_gallery)
        missing = set(self.actual) - set(original.get())
        self.assertTrue(missing, "Pinned upstream no longer exhibits the audited boundary bug")
        self.assertIn(max(self.actual), missing)
        fixed = self.patched(self.real_gallery)
        self.assertEqual(fixed.get(), self.actual)
        fixed.push("temporary_filter", self.actual[:3])
        fixed.clear()
        self.assertEqual(fixed.get(), self.actual)
        self.assertNotIn(0, fixed.get())

    def test_sparse_actual_ids_not_row_positions(self):
        gallery = TableOnlyGallery(self.pd.DataFrame({"id": [18, 0, 2, 9]}).set_index("id"))
        fixed = self.patched(gallery)
        self.assertEqual(fixed.get(), [2, 9, 18])
        fixed.clear()
        self.assertEqual(fixed.get(), [2, 9, 18])

    def test_num_limit_and_clear_state_keep_upstream_semantics(self):
        fixed = self.patched(self.real_gallery, num_limit=2)
        self.assertEqual(len(fixed), len(self.actual))
        fixed.track("trace", "in", "out")
        fixed.push("filter", self.actual[:5])
        self.assertEqual(fixed.get(), self.actual[:2])
        self.assertEqual(fixed.plans, [("filter", 5)])
        fixed.init_memory = self.actual[:1]
        fixed.failed_plans.append(([], 1))
        fixed.similarity = [1.0]
        fixed.clear()
        self.assertEqual(fixed.get(), self.actual)
        self.assertEqual(fixed.init_memory, [])
        self.assertEqual(fixed.plans, [])
        self.assertEqual(fixed.failed_plans, [])
        self.assertIsNone(fixed.similarity)
        self.assertEqual(len(fixed.tracker), 1)
        fixed.clear_tracks()
        self.assertEqual(fixed.tracker, [])

    def test_ambiguous_or_duplicate_ids_fail(self):
        for frame in [self.pd.DataFrame({"title": ["a"]}),
                      self.pd.DataFrame({"id": [1, 1]}),
                      self.pd.DataFrame({"id": [1.5]})]:
            with self.subTest(columns=list(frame.columns)):
                with self.assertRaises(ValueError):
                    catalog_item_ids(TableOnlyGallery(frame))


if __name__ == "__main__":
    unittest.main()

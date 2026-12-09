"""Observed plan naming regression, using the real ToolBox; no model calls."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
os.environ["DOMAIN"] = "beauty_product"
sys.path.insert(0, str(ROOT / "third_party/RecAI/InteRecAgent"))
from llm4crs.agent_plan_first_openai import ToolBox
from run_fixed_candidate_pilot import MAP_TOOL_NAME, fixed_prompt


class SpyTool:
    def __init__(self, name):
        self.name, self.desc, self.calls = name, "CPU dispatch test fixture", []

    def run(self, inputs):
        self.calls.append(inputs)
        return "fixture result"


class ActualToolBoxNameTests(unittest.TestCase):
    def test_observed_plan_uses_exact_advertised_registry_names(self):
        ranker = SpyTool("1. Fixed Behavior Ranking Tool")
        mapper = SpyTool(MAP_TOOL_NAME)
        box = ToolBox("ToolExecutor", "fixture", {tool.name: tool for tool in (ranker, mapper)})
        self.assertEqual(list(box.tools), ["Fixed Behavior Ranking Tool", "Candidate Map Tool"])
        prompt = fixed_prompt(SimpleNamespace(toolbox=box), [ranker, mapper])
        self.assertIn("Fixed Behavior Ranking Tool: CPU dispatch test fixture", prompt)
        self.assertIn("Candidate Map Tool: CPU dispatch test fixture", prompt)
        self.assertNotIn("1. Fixed Behavior Ranking Tool", prompt)
        self.assertNotIn("2. Candidate Map Tool", prompt)
        # Exact plan observed in smoke_v1, used only as a CPU dispatch fixture.
        observed = [{"tool_name": "Fixed Behavior Ranking Tool", "input": {}},
                    {"tool_name": "Candidate Map Tool", "input": 10}]
        success, output = box.run(json.dumps(observed))
        self.assertTrue(success)
        self.assertEqual(ranker.calls, ["{}"])
        self.assertEqual(mapper.calls, ["10"])
        self.assertEqual(output, "fixture result")


if __name__ == "__main__":
    unittest.main()

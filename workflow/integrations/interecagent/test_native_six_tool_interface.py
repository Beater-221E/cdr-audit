"""CPU-only checks of the wire-format adapter. No Agent or LLM is simulated."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from native_six_tool_interface import RAW_ARRAY_EXAMPLE, RAW_ARRAY_TOOLBOX_DESC, apply_prompt_adapter, restore_prompt_adapter


class InterfaceContract(unittest.TestCase):
    def test_example_is_array_after_one_decode(self):
        example = RAW_ARRAY_TOOLBOX_DESC.splitlines()[-1]
        value = json.loads(example)
        self.assertEqual(value, RAW_ARRAY_EXAMPLE)
        self.assertIsInstance(value, list)
        self.assertEqual(set(value[0]), {"tool_name", "input"})

    def test_double_encoding_reproduces_contract_mismatch(self):
        quoted = json.dumps(json.dumps(RAW_ARRAY_EXAMPLE))
        self.assertIsInstance(json.loads(quoted), str)
        self.assertIsInstance(ast.literal_eval(quoted), str)

    def test_only_description_changes_and_is_restored(self):
        sentinel = object()
        module = SimpleNamespace(TOOLBOX_DESC="old", CRSAgentPlanFirstOpenAI=sentinel, ToolBox=sentinel)
        before = dict(vars(module))
        original = apply_prompt_adapter(module)
        self.assertEqual(original, "old")
        self.assertIs(module.CRSAgentPlanFirstOpenAI, sentinel)
        self.assertIs(module.ToolBox, sentinel)
        self.assertEqual(set(vars(module)), set(before))
        restore_prompt_adapter(module, original)
        self.assertEqual(vars(module), before)

    def test_native_decoding_contract_is_still_present(self):
        path = Path(__file__).resolve().parents[2] / "third_party/RecAI/InteRecAgent/llm4crs/agent_plan_first_openai.py"
        source = path.read_text()
        self.assertIn("plans: list = json.loads(inputs)", source)
        self.assertIn('plans = {t["tool_name"]: t["input"] for t in plans}', source)
        self.assertIn('"ToolExecutor", TOOLBOX_DESC', source)


if __name__ == "__main__":
    unittest.main()

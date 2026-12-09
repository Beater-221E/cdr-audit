"""State/plan guard tests; no catalog embedding, model loading, or API calls."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from tool_safety_adapter import (
    ToolSafetyError, make_safe_candidate_buffer_class,
    make_safe_toolbox_class, make_similarity_guarded_ranker_class,
    similarity_status, validate_tool_plan,
    native_tool_failure_reason,
)


class MinimalBuffer:
    """Only upstream buffer storage semantics, without its heavyweight imports."""
    def __init__(self, num_limit=None):
        self.memory = [1, 2, 3, 4]
        self.similarity = None
        self.num_limit = num_limit
        self.tracker = []

    def get(self):
        return self.memory

    def update(self, tool, candidates):
        self.memory = list(candidates)[:self.num_limit]

    def push(self, tool, candidates):
        self.update(tool, candidates)

    def save_similarity(self, values):
        self.similarity = list(values)[:self.num_limit]

    def init_candidates(self, inputs):
        self.memory = json.loads(inputs)
        return "stored"

    def clear(self):
        self.memory = [1, 2, 3, 4]
        self.similarity = None

    def replan(self, inputs):
        self.memory = []
        return "replan"

    def track(self, *entry):
        self.tracker.append(entry)


class MinimalRanker:
    def __init__(self, buffer):
        self.buffer = buffer
        self.name = "Ranking Tool"
        self.calls = 0

    def run(self, inputs):
        self.calls += 1
        self.last_inputs = inputs
        return "ranked"


def actual_upstream_toolbox():
    """Compile the pinned class itself, excluding unrelated heavyweight imports."""
    path = Path(__file__).resolve().parents[2] / "third_party/RecAI/InteRecAgent/llm4crs/agent_plan_first_openai.py"
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ToolBox")
    module = ast.parse("from __future__ import annotations\n")
    module.body.append(node)
    namespace = {"json": json, "deepcopy": deepcopy, "literal_eval": ast.literal_eval,
                 "logger": SimpleNamespace(debug=lambda *args: None)}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["ToolBox"]


class ToolSafetyTests(unittest.TestCase):
    def setUp(self):
        self.Buffer = make_safe_candidate_buffer_class(MinimalBuffer)
        self.buffer = self.Buffer()

    def test_store_stably_deduplicates_ids(self):
        self.buffer.init_candidates("[4, 2, 4, 1]")
        self.assertEqual(self.buffer.get(), [4, 2, 1])

    def test_hard_exclusion_retains_history_and_sampling_mode(self):
        ranker = make_similarity_guarded_ranker_class(MinimalRanker)(self.buffer)
        ranker.item_corups = SimpleNamespace(
            fuzzy_match=lambda titles, col: titles,
            convert_title_2_info=lambda titles, col_names: {"id": [int(title) for title in titles]})
        ranker.mode = "diversity"
        inputs = '{"schema":"preference","prefer":["2"],"unwanted":["4"]}'
        self.assertEqual(ranker.run(inputs), "ranked")
        self.assertEqual(self.buffer.get(), [1, 3])
        self.assertEqual(ranker.last_inputs, inputs)
        self.assertEqual(ranker.mode, "diversity")
        ranker.run('{"unwanted":["1","3"]}')
        self.assertEqual(self.buffer.get(), [])
        self.assertEqual(ranker.calls, 1, "empty eligible set must not invoke native model")

    def test_model_inference_mode_is_declared_and_applied(self):
        class Model:
            training = True
            def eval(self):
                self.training = False
        class Ranker(MinimalRanker):
            def __init__(self, buffer):
                super().__init__(buffer)
                self.model = Model()
        ranker = make_similarity_guarded_ranker_class(Ranker)(self.buffer)
        self.assertTrue(ranker.native_model_training_before_eval)
        self.assertFalse(ranker.model.training)

    def test_exact_failure_contract_does_not_match_item_text(self):
        tool = SimpleNamespace(name="Filter Tool")
        sentence = "Filter Tool: something went wrong in execution, the tool is broken for current input. The candidates are not modified."
        self.assertEqual(native_tool_failure_reason(tool, "Before Filter Tool: 4 candidates\n" + sentence), sentence)
        for text in ["A product named Error Repair", json.dumps({"description": sentence}),
                     "Here are recommendations: Broken Bottle; Error Repair"]:
            self.assertIsNone(native_tool_failure_reason(tool, text))

    def test_actual_executor_stops_after_sql_failure_return(self):
        calls = []
        sentence = "Filter Tool: something went wrong in execution, the tool is broken for current input. The candidates are not modified."
        def fail(inputs):
            calls.append("filter")
            return "Before Filter Tool: 4 candidates\n" + sentence
        tools = {"1. Filter Tool": SimpleNamespace(name="Filter Tool", run=fail),
                 "Mapping Tool": SimpleNamespace(name="Mapping Tool", run=lambda inputs: calls.append("map") or "mapped"),
                 "2. Look Up Tool": SimpleNamespace(name="Look Up Tool", run=lambda inputs: "lookup")}
        Toolbox = make_safe_toolbox_class(actual_upstream_toolbox())
        toolbox = Toolbox("executor", "description", tools)
        plan = json.dumps([{"tool_name": "Filter Tool", "input": "bad SQL"},
                           {"tool_name": "Mapping Tool", "input": "5"}])
        success, output = toolbox.run(plan)
        self.assertFalse(success)
        self.assertEqual(calls, ["filter"])
        self.assertIn("Filter Tool", output)

    def test_subset_reorder_scores_follow_ids(self):
        self.buffer.save_similarity([.1, .2, .3, .4])
        self.buffer.push("SQL", [4, 2])
        self.assertEqual(self.buffer.similarity, [.4, .2])
        self.buffer.push("Ranking", [2, 4])
        self.assertEqual(self.buffer.similarity, [.2, .4])
        self.assertTrue(similarity_status(self.buffer)[0])

    def test_equal_length_reorder_is_not_assumed_unchanged(self):
        self.buffer.save_similarity([.1, .2, .3, .4])
        self.buffer.push("SQL", [4, 3, 2, 1])
        self.assertEqual(self.buffer.similarity, [.4, .3, .2, .1])

    def test_unscored_and_duplicate_ids_invalidate(self):
        for ids in [[4, 99], [4, 4]]:
            buffer = self.Buffer()
            buffer.save_similarity([.1, .2, .3, .4])
            buffer.push("replacement", ids)
            self.assertIsNone(buffer.similarity)
            self.assertFalse(similarity_status(buffer)[0])

    def test_store_clear_and_replan_invalidate(self):
        for method, args in [("init_candidates", ("[2, 1]",)), ("clear", ()), ("replan", ("retry",))]:
            buffer = self.Buffer()
            buffer.save_similarity([.1, .2, .3, .4])
            getattr(buffer, method)(*args)
            self.assertIsNone(buffer.similarity)
            self.assertIsNone(buffer._similarity_item_ids)

    def test_binding_rejects_nonfinite_and_wrong_length(self):
        for values in [[.1], [.1, .2, float("nan"), .4], [.1, .2, True, .4]]:
            with self.assertRaises(ToolSafetyError):
                self.buffer.save_similarity(values)
            self.assertIsNone(self.buffer.similarity)

    def test_num_limit_binding_matches_actual_buffer(self):
        buffer = self.Buffer(num_limit=2)
        buffer.push("similarity", [4, 3, 2, 1])
        buffer.save_similarity([.4, .3, .2, .1])
        self.assertEqual(buffer.similarity, [.4, .3])
        self.assertTrue(similarity_status(buffer)[0])

    def test_direct_memory_write_detected_even_at_same_length(self):
        self.buffer.save_similarity([.1, .2, .3, .4])
        self.buffer.memory = [4, 3, 2, 1]
        self.assertFalse(similarity_status(self.buffer)[0])

    def test_guard_stops_only_invalid_similarity_and_preserves_buffer(self):
        ranker = make_similarity_guarded_ranker_class(MinimalRanker)(self.buffer)
        before = list(self.buffer.get())
        with self.assertRaises(ToolSafetyError):
            ranker.run('{"schema": "similarity"}')
        self.assertEqual(ranker.calls, 0)
        self.assertEqual(self.buffer.get(), before)
        self.assertEqual(len(self.buffer.tracker), 1)
        self.assertEqual(ranker.run('{"schema": "popularity"}'), "ranked")
        self.buffer.save_similarity([.1, .2, .3, .4])
        self.assertEqual(ranker.run('{"schema": "similarity"}'), "ranked")

    def test_plan_rejects_duplicate_and_nonterminal_map_before_any_execution(self):
        names = ["Ranking Tool", "Mapping Tool", "Look Up Tool"]
        for steps in [["Ranking Tool", "Ranking Tool", "Mapping Tool"],
                      ["Mapping Tool", "Ranking Tool"],
                      ["Mapping Tool", "Mapping Tool"],
                      ["Ranking Tool", "1. Ranking Tool", "Mapping Tool"]]:
            plan = json.dumps([{"tool_name": name, "input": "{}"} for name in steps])
            with self.assertRaises(ToolSafetyError):
                validate_tool_plan(plan, names)
        plan = json.dumps([{"tool_name": "Ranking Tool", "input": {}},
                           {"tool_name": "Mapping Tool", "input": "5"}])
        self.assertEqual(len(validate_tool_plan(plan, names)), 2)

    def test_actual_upstream_executor_stops_after_guard_exception(self):
        calls = []
        ranker = make_similarity_guarded_ranker_class(MinimalRanker)(self.buffer)
        mapper = SimpleNamespace(run=lambda inputs: calls.append("map") or "mapped")
        tools = {"1. Ranking Tool": ranker, "Mapping Tool": mapper,
                 "2. Look Up Tool": SimpleNamespace(run=lambda inputs: "lookup")}
        Toolbox = make_safe_toolbox_class(actual_upstream_toolbox())
        toolbox = Toolbox("executor", "description", tools)
        plan = json.dumps([{"tool_name": "Ranking Tool", "input": {"schema": "similarity"}},
                           {"tool_name": "Mapping Tool", "input": "5"}])
        before = list(self.buffer.get())
        success, output = toolbox.run(plan)
        self.assertFalse(success)
        self.assertEqual(calls, [])
        self.assertEqual(self.buffer.get(), before)
        self.assertIn("Ranking Tool", output)
        duplicate_plan = json.dumps([{"tool_name": "Mapping Tool", "input": "5"}] * 2)
        success, output = toolbox.run(duplicate_plan)
        self.assertFalse(success)
        self.assertIn("refused", output)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()

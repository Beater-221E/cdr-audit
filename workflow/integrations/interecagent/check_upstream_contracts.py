#!/usr/bin/env python3
"""Offline CPU contracts for the real, pinned InteRecAgent implementation.

Synthetic corpus and recording ranker only: this is NOT a model, recommendation
quality, LLM planning, or end-to-end paper reproduction. No vendor source is edited.
"""

import argparse
import contextlib
import datetime
import hashlib
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback
from unittest import mock


PINNED_COMMIT = "0959ecb05b0794748426e73e6efc1b6b35ec433d"
sys.dont_write_bytecode = True


class SyntheticCorpus:
    """Six fictitious titles, with index zero reserved like the upstream corpus."""

    def __init__(self):
        self.titles = ["<PAD>", "Item Alpha", "Item Beta", "Item Gamma",
                       "Item Delta", "Item Epsilon", "Item Zeta"]
        self.map_calls = []

    def __len__(self):
        return len(self.titles)

    def fuzzy_match(self, titles, column):
        assert column == "title"
        assert all(title in self.titles[1:] for title in titles)
        return list(titles)  # Exact synthetic matches; fuzzy retrieval is not tested.

    def convert_title_2_info(self, titles, col_names):
        assert col_names == "id"
        return {"id": [self.titles.index(title) for title in titles]}

    def convert_id_2_info(self, ids, col_names):
        assert col_names == ["title"]
        self.map_calls.append(list(ids))
        return {"title": [self.titles[index] for index in ids]}

    def info(self, query=None):
        return "Synthetic six-item corpus; no external resources."


def read_commit(upstream):
    try:
        return subprocess.check_output(
            ["git", "-C", str(upstream), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.PIPE, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot identify the upstream git commit") from exc


def run_contracts(upstream, report):
    sys.path.insert(0, str(upstream))
    imports = {
        "buffer": importlib.import_module("llm4crs.buffer.base"),
        "mapper": importlib.import_module("llm4crs.mapper.map_tool"),
        "agent": importlib.import_module("llm4crs.agent_plan_first_openai"),
        "profile": importlib.import_module("llm4crs.memory.memory"),
        "utils": importlib.import_module("llm4crs.utils"),
        "prompt": importlib.import_module("llm4crs.prompt"),
    }
    report["upstream"]["imported_modules"] = {}
    for key, module in imports.items():
        source = Path(inspect.getfile(module)).resolve()
        source.relative_to(upstream)  # Reject a different installed llm4crs package.
        report["upstream"]["imported_modules"][key] = {
            "path": str(source),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
    CandidateBuffer = imports["buffer"].CandidateBuffer
    MapTool = imports["mapper"].MapTool
    ToolBox = imports["agent"].ToolBox
    Agent = imports["agent"].CRSAgentPlanFirstOpenAI
    DialogueMemory = imports["agent"].DialogueMemory
    UserProfileMemory = imports["profile"].UserProfileMemory
    FuncToolWrapper = imports["utils"].FuncToolWrapper
    names = {key: value.format(item="item", Item="Item", ITEM="ITEM")
             for key, value in imports["prompt"].TOOL_NAMES.items()}

    class RecordingRanker:
        """Deterministic reverse-ID fixture, NOT a recommendation model."""

        name = names["RankingTool"]
        desc = "Synthetic recording ranker; reverse the candidate ID order."

        def __init__(self, buffer):
            self.buffer = buffer
            self.calls = []

        def run(self, inputs):
            self.calls.append({"input": json.loads(inputs),
                               "candidate_ids": list(self.buffer.get())})
            self.buffer.push(self.name, sorted(self.buffer.get(), reverse=True))
            return "SYNTHETIC_RANK_LOG_NOT_FOR_USER"

    def fixture():
        corpus = SyntheticCorpus()
        buffer = CandidateBuffer(corpus)
        ranker = RecordingRanker(buffer)
        mapper = MapTool(names["MapTool"], "Synthetic mapping check", corpus,
                         buffer, max_rec_num=2, return_cols=["title"])
        store = FuncToolWrapper(buffer.init_candidates, names["BufferStoreTool"],
                                "Store synthetic supplied candidates")
        tools = {"BufferStoreTool": store, "RankingTool": ranker, "MapTool": mapper}
        toolbox = ToolBox("ToolExecutor", "Synthetic contract check",
                          {tool.name: tool for tool in tools.values()})
        return corpus, buffer, ranker, mapper, store, toolbox, tools

    def plan(include_map=True):
        steps = [
            {"tool_name": names["BufferStoreTool"],
             "input": "Item Beta;;Item Epsilon;;Item Gamma"},
            {"tool_name": names["RankingTool"],
             "input": {"schema": "preference", "prefer": ["Item Delta"],
                       "unwanted": ["Item Zeta"]}},
        ]
        if include_map:
            steps.append({"tool_name": names["MapTool"], "input": "1"})
        return json.dumps(steps)

    def buffer_clear():
        _, buffer, _, _, store, _, _ = fixture()
        store.run("Item Beta;;Item Epsilon")
        buffer.push("synthetic", [5, 2])
        buffer.failed_plans.append(([("synthetic", 2)], 2))
        buffer.save_similarity([0.2, 0.8])
        assert buffer.tracker
        buffer.clear()
        assert buffer.get() == list(range(1, 7))
        assert not buffer.init_memory and not buffer.plans and not buffer.failed_plans
        assert buffer.similarity is None
        assert buffer.tracker  # Upstream clear intentionally does not clear traces.
        buffer.clear_tracks()
        assert buffer.tracker == []
        return {"reset_candidate_ids": buffer.get(),
                "tracker_note": "clear preserves tracker; clear_tracks resets it"}

    def buffer_store():
        _, buffer, _, _, store, _, _ = fixture()
        buffer.push("synthetic", [1])
        output = store.run("Item Beta;;Item Epsilon;;Item Gamma")
        assert buffer.get() == [2, 5, 3]
        assert buffer.init_memory == [2, 5, 3]
        assert "3 candidate" in output
        return {"restored_candidate_ids": buffer.get(), "separator": ";;"}

    def map_limit():
        corpus, buffer, _, mapper, _, _, _ = fixture()
        buffer.push("synthetic", [5, 2, 6, 1])
        output = mapper.run("99")
        assert corpus.map_calls == [[5, 2]]
        assert "Item Epsilon; Item Beta" in output
        assert "Item Zeta" not in output and "Item Alpha" not in output
        assert buffer.get() == list(range(1, 7))
        assert buffer.tracker[-1]["tool"] == names["MapTool"]
        return {"mapped_ids": corpus.map_calls[0], "requested": 99, "cap": 2,
                "buffer_reset_after_nonempty_map": True}

    def json_plan():
        corpus, buffer, ranker, _, _, toolbox, _ = fixture()
        success, output = toolbox.run(plan())
        assert success, output
        assert len(ranker.calls) == 1
        assert ranker.calls[0]["candidate_ids"] == [2, 5, 3]
        assert corpus.map_calls == [[5]]
        assert "Item Epsilon" in output
        assert "SYNTHETIC_RANK_LOG_NOT_FOR_USER" not in output
        assert buffer.get() == list(range(1, 7))
        return {"execution": ["buffer_store", "recording_ranker", "map"],
                "rank_input_ids": [2, 5, 3], "mapped_ids": [5]}

    def profile_merge():
        corpus, _, ranker, _, _, toolbox, _ = fixture()
        profile = UserProfileMemory(llm_engine=object())  # get only, never update.
        profile.profile = {"history": {"Item Alpha"}, "like": {"Item Beta"},
                           "unwanted": {"Item Gamma"}}
        before = {key: set(value) for key, value in profile.profile.items()}
        success, output = toolbox.run(plan(include_map=False), user_profile=profile)
        assert success, output
        value = ranker.calls[0]["input"]
        assert set(value["prefer"]) == {"Item Alpha", "Item Beta", "Item Delta"}
        assert set(value["unwanted"]) == {"Item Gamma", "Item Zeta"}
        assert value["schema"] == "preference"
        assert "history" not in value and "like" not in value
        assert profile.profile == before
        assert corpus.map_calls == [[5, 3]]  # Auto-added map asks 5; mapper caps at 2.
        return {"prefer": sorted(value["prefer"]),
                "unwanted": sorted(value["unwanted"]),
                "profile_unchanged": True, "missing_map_automatically_added": True}

    def agent_run_reset():
        corpus, buffer, _, _, store, _, tools = fixture()
        agent = Agent("item", tools, buffer, corpus, bot_type="chat",
                      demo_mode="zero", enable_shorten=False,
                      shorten_strategy="cut", user_profile_update=-1,
                      planning_recording_file=None)
        agent.memory = DialogueMemory(enable_shorten=False,
                                      shortening_strategy="cut", max_dialogue_tokens=0)
        agent.prompt = "Synthetic lifecycle fixture; no LLM initialization."
        observed = []

        def synthetic_executor(prompt, prompt_map):
            observed.append({"ids": list(buffer.get()), "tracker": list(buffer.tracker)})
            assert buffer.get() == list(range(1, 7))
            assert buffer.tracker == []
            assert prompt_map["input"] == "Synthetic request"
            return "Synthetic lifecycle response"

        agent.plan_and_exe = synthetic_executor
        store.run("Item Beta;;Item Epsilon")
        assert buffer.get() == [2, 5] and buffer.tracker
        response = agent.run({"input": "Synthetic request"}, chat_history="")
        assert response == "Synthetic lifecycle response" and len(observed) == 1
        assert agent._k_turn == 1 and len(agent.memory.memory) == 2
        return {"before_run_ids": [2, 5], "executor_observed": observed[0],
                "executor": "synthetic stub; actual planning not exercised"}

    checks = [buffer_clear, buffer_store, map_limit, json_plan, profile_merge, agent_run_reset]
    with mock.patch.object(imports["utils"].OpenAICall, "call", report["_deny_llm"]):
        for check in checks:
            result = {"name": check.__name__}
            try:
                result.update(status="passed", details=check())
            except Exception as exc:
                result.update(status="failed", error_type=type(exc).__name__,
                              error=str(exc), traceback=traceback.format_exc(limit=8))
            report["checks"].append(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "third_party/RecAI/InteRecAgent")
    parser.add_argument("--output", type=Path, required=True, help="Write the CPU contract report here")
    args = parser.parse_args()
    upstream = args.upstream_root.resolve()
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report = {
        "schema": "interecagent-upstream-contracts-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope": "Synthetic CPU interface contracts, not LLM planning or recommendation quality reproduction",
        "synthetic_data": True,
        "excluded": ["LLM calls", "model loading/inference", "resource downloads",
                     "actual CF quality", "text-memory extraction quality"],
        "upstream": {"root": str(upstream), "expected_commit": PINNED_COMMIT},
        "python": {"executable": sys.executable, "version": sys.version},
        "checks": [], "network_attempts": 0, "llm_call_attempts": 0,
    }

    def deny_network(*args, **kwargs):
        report["network_attempts"] += 1
        raise RuntimeError("Network disabled for offline CPU contract checks")

    def deny_llm(*args, **kwargs):
        report["llm_call_attempts"] += 1
        raise RuntimeError("LLM calls disabled for CPU contract checks")

    report["_deny_llm"] = deny_llm
    captured = io.StringIO()
    try:
        report["upstream"]["commit"] = read_commit(upstream)
        if report["upstream"]["commit"] != PINNED_COMMIT:
            raise RuntimeError("Upstream commit differs from the pinned contract-check target")
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured), \
                mock.patch.object(socket.socket, "connect", deny_network), \
                mock.patch.object(socket.socket, "connect_ex", deny_network), \
                mock.patch.object(socket, "create_connection", deny_network):
            run_contracts(upstream, report)
        report["status"] = "passed" if all(
            check["status"] == "passed" for check in report["checks"]
        ) and len(report["checks"]) == 6 and not (
            report["network_attempts"] or report["llm_call_attempts"]
        ) else "failed"
    except ModuleNotFoundError as exc:
        report.update(status="missing_dependencies", missing_module=exc.name,
                      error=str(exc), traceback=traceback.format_exc(limit=8))
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc(limit=8))
    report.pop("_deny_llm", None)
    report["test_count"] = len(report["checks"])
    report["passed_count"] = sum(check["status"] == "passed" for check in report["checks"])
    report["failed_count"] = sum(check["status"] == "failed" for check in report["checks"])
    report["captured_output"] = captured.getvalue()[-12000:]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "test_count": report["test_count"],
                      "passed_count": report["passed_count"], "output": str(args.output.resolve())}))
    return 0 if report["status"] == "passed" else 2 if report["status"] == "missing_dependencies" else 1


if __name__ == "__main__":
    raise SystemExit(main())

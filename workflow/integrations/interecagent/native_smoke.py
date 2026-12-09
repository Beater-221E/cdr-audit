"""Batch smoke for the real upstream InteRecAgent; no canned plans or fake tools.

This is architecture validation, not original-paper metric reproduction.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import uuid

from candidate_buffer_adapter import buffer_boundary_audit, make_candidate_buffer_class

ROOT = Path(__file__).resolve().parents[2]
PINNED_COMMIT = "0959ecb05b0794748426e73e6efc1b6b35ec433d"


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + "\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(checkout):
    git = checkout / ".git"
    if git.is_file():
        git = (checkout / git.read_text().strip().removeprefix("gitdir: ")).resolve()
    text = (git / "HEAD").read_text().strip()
    if not text.startswith("ref: "):
        return text
    ref = text[5:]
    path = git / ref
    if path.exists():
        return path.read_text().strip()
    packed = git / "packed-refs"
    if packed.exists():
        for line in packed.read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    raise RuntimeError("Cannot resolve vendor HEAD")


def load_requests(args):
    count = sum(bool(value) for value in (args.query, args.query_file, args.queries_file))
    if count == 0 and args.preflight_only:
        return []
    if count != 1:
        raise ValueError("Supply exactly one --query, --query-file or --queries-file")
    if args.queries_file:
        if args.chat_history_file:
            raise ValueError("Batch histories belong in each JSONL row")
        rows = [json.loads(line) for line in args.queries_file.read_text().splitlines() if line.strip()]
    else:
        rows = [{"query": args.query_file.read_text() if args.query_file else args.query,
                 "chat_history": args.chat_history_file.read_text() if args.chat_history_file else None}]
    seen = set()
    for index, row in enumerate(rows):
        row["request_id"] = str(row.get("request_id", "request-%04d" % index))
        if row["request_id"] in seen:
            raise ValueError("Duplicate request_id")
        seen.add(row["request_id"])
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError("Every request needs a nonempty query string")
        if row.get("chat_history") is not None and not isinstance(row["chat_history"], str):
            raise ValueError("chat_history must be a string or null")
    if not rows:
        raise ValueError("Empty request batch")
    return rows


class Audit:
    def __init__(self, output, run_id):
        self.output, self.run_id = output, run_id
        self.stage, self.request_id = "initialization", None
        self.sequence = self.tool_calls = self.client_calls = self.client_errors = 0
        self.usage_rows = []

    def emit(self, kind, **payload):
        self.sequence += 1
        row = {"run_id": self.run_id, "request_id": self.request_id, "sequence": self.sequence,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "stage": self.stage, "event": kind, **payload}
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")

    @contextmanager
    def phase(self, name):
        previous, self.stage = self.stage, name
        try:
            yield
        finally:
            self.stage = previous

    def wrap_phase(self, obj, method, label):
        original = getattr(obj, method)

        def traced(*args, **kwargs):
            with self.phase(label):
                return original(*args, **kwargs)
        setattr(obj, method, traced)

    def wrap_tool(self, tool, buffer):
        original = tool.run

        def traced(inputs):
            self.tool_calls += 1
            call_id = "tool-%04d" % self.tool_calls
            with self.phase("tool:" + tool.name):
                self.emit("tool_start", call_id=call_id, tool=tool.name,
                          inputs=inputs, candidate_ids_before=list(buffer.get()))
                started = time.monotonic()
                try:
                    result = original(inputs)
                except Exception as exc:
                    self.emit("tool_error", call_id=call_id, tool=tool.name,
                              error_type=type(exc).__name__, error=str(exc),
                              elapsed_seconds=time.monotonic() - started,
                              candidate_ids_after=list(buffer.get()))
                    raise
                self.emit("tool_end", call_id=call_id, tool=tool.name, output=result,
                          elapsed_seconds=time.monotonic() - started,
                          candidate_ids_after=list(buffer.get()),
                          native_buffer_tracker=list(buffer.tracker))
                return result
        tool.run = traced

    def wrap_client(self, llm, seed=None):
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("seed must be None or an unsigned 32 bit integer")
        if llm is None:
            return
        if not hasattr(llm, "openai_client"):
            raise RuntimeError("Pinned OpenAICall client interface changed")
        resource = llm.openai_client.chat.completions
        original = resource.create

        def traced(*args, **kwargs):
            self.client_calls += 1
            call_id = "%s-client-%04d" % (self.run_id, self.client_calls)
            # Preserve stop/temperature. An explicit experiment seed is optional.
            kwargs = dict(kwargs)
            if seed is not None:
                if "seed" in kwargs and kwargs["seed"] != seed:
                    raise ValueError("Conflicting experiment and client seeds")
                kwargs["seed"] = seed
            headers = dict(kwargs.get("extra_headers") or {})
            headers["X-Experiment-Run"] = self.run_id
            headers["X-Experiment-Client-Call"] = call_id
            kwargs["extra_headers"] = headers
            self.emit("llm_client_start", client_call_id=call_id, parameters=kwargs,
                      sdk_max_retries=getattr(llm.openai_client, "max_retries", None))
            started = time.monotonic()
            try:
                response = original(*args, **kwargs)
            except Exception as exc:
                self.client_errors += 1
                self.emit("llm_client_error", client_call_id=call_id,
                          error_type=type(exc).__name__, error=str(exc),
                          token_usage=None, elapsed_seconds=time.monotonic() - started)
                raise
            raw = response.model_dump(mode="json") if hasattr(response, "model_dump") else json.loads(response.json())
            self.usage_rows.append({"request_id": self.request_id, "usage": raw.get("usage")})
            self.emit("llm_client_end", client_call_id=call_id, response=raw,
                      api_request_id=getattr(response, "_request_id", None),
                      elapsed_seconds=time.monotonic() - started)
            return response
        resource.create = traced

    def usage_summary(self, request_id=None):
        rows = [entry["usage"] for entry in self.usage_rows
                if request_id is None or entry["request_id"] == request_id]
        token_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
        valid = [row for row in rows if isinstance(row, dict)
                 and all(isinstance(row.get(key), int) and row[key] >= 0 for key in token_keys)]
        return {
            "successful_response_usage_sum": {key: sum(row.get(key, 0) or 0 for row in valid)
                                              for key in token_keys},
            "missing_successful_usage_count": len(rows) - len(valid),
            "physical_request_cost_authority": "server ledger; correlate X-Experiment-Client-Call",
            "not_double_counted": "Upstream token totals are diagnostic and not added again.",
            "limitation": "SDK retries or transport-lost responses can consume tokens absent from client totals; unknown usage is not zero.",
        }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor-dir", type=Path, default=ROOT / "third_party/RecAI/InteRecAgent")
    p.add_argument("--resource-dir", type=Path, default=ROOT / "third_party/artifacts/interecagent/resources/beauty_product")
    p.add_argument("--domain", default="beauty_product")
    p.add_argument("--base-url", required=True)
    p.add_argument("--engine", default="Qwen2.5-7B-Instruct")
    p.add_argument("--api-key-env", default="INTERECAGENT_API_KEY")
    p.add_argument("--query")
    p.add_argument("--query-file", type=Path)
    p.add_argument("--queries-file", type=Path)
    p.add_argument("--chat-history-file", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--hf-home", type=Path)
    p.add_argument("--demo-mode", choices=["fixed", "dynamic", "zero"], default="fixed")
    p.add_argument("--demo-file", type=Path)
    p.add_argument("--num-demos", type=int, default=3)
    p.add_argument("--enable-reflection", type=int, choices=[0, 1], default=0)
    p.add_argument("--reflection-limits", type=int, default=3)
    p.add_argument("--max-candidate-num", type=int, default=1000)
    p.add_argument("--similar-ratio", type=float, default=0.05)
    p.add_argument("--rank-num", type=int, default=100)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--require-tool-use", type=int, choices=[0, 1], default=1)
    p.add_argument("--preflight-only", action="store_true")
    return p


def execute(args, audit):
    vendor, resources = args.vendor_dir.resolve(), args.resource_dir.resolve()
    if git_head(vendor.parent) != PINNED_COMMIT:
        raise RuntimeError("Vendor HEAD differs from the audited pinned commit")
    if (vendor / "resources" / args.domain).resolve() != resources:
        raise RuntimeError("Vendor resource link must already resolve to --resource-dir")
    requests = load_requests(args)
    demos = (args.demo_file or vendor / "demonstration/seed_demos_placeholder.jsonl").resolve()
    if args.demo_mode != "zero" and (not demos.is_file() or demos.suffix != ".jsonl"):
        raise ValueError("Use a concrete official demo JSONL file for auditable ordering")
    settings = json.loads((resources / "settings.json").read_text())
    paths = {key: resources / settings[key] for key in
             ("GAME_INFO_FILE", "TABLE_COL_DESC_FILE", "MODEL_CKPT_FILE", "ITEM_SIM_FILE")}
    resource_hashes = {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in paths.items()}
    source_paths = [vendor / "llm4crs/agent_plan_first_openai.py", vendor / "llm4crs/buffer/base.py",
                    vendor / "llm4crs/ranking/reco_model_tool.py", vendor / "llm4crs/utils/open_ai.py",
                    Path(__file__), Path(__file__).with_name("candidate_buffer_adapter.py")]
    manifest = {
        "status": "native_architecture_smoke_not_original_metric_reproduction",
        "run_id": audit.run_id, "vendor_commit": PINNED_COMMIT,
        "arguments": vars(args), "requests": requests, "resource_hashes": resource_hashes,
        "settings_sha256": sha256_file(resources / "settings.json"),
        "source_hashes": {str(path): sha256_file(path) for path in source_paths},
        "demo_sha256": sha256_file(demos) if args.demo_mode != "zero" else None,
        "fixed_settings": {"agent_class": "CRSAgentPlanFirstOpenAI", "bot_type": "chat",
                           "mode": "accuracy", "reply_style": "concise", "enable_shorten": False,
                           "user_profile_update": -1, "enable_summarize": 1,
                           "planner_temperature": 0.0, "reader_temperature": 1.0,
                           "upstream_planner_reader_max_tokens": 512, "upstream_critic_max_tokens": 128,
                           "stop_words": ["Obsersation", "observation", "Observation:", "observation:"]},
        "explicit_differences": ["Local Qwen replaces the paper GPT-4; this is not exact model reproduction.",
                                 "Default fixed 3 demos differ from paper dynamic selection; actual mode is logged.",
                                 "Reflection is off by default for smoke; actual flag is logged.",
                                 "Reply style is concise rather than the demo app's detailed default; prompts are logged.",
                                 "Initial/cleared candidate IDs use actual corpus IDs to fix the upstream boundary bug.",
                                 "No memory intervention or recommendation quality evaluation is performed.",
                                 "Recorded package versions are not assumed identical to the original environment."],
        "batch_isolation": "Gallery, tools and corrected buffer shared; a new official Agent, memory and API client per request."}
    write_json(audit.output / "manifest.json", manifest)
    os.environ["DOMAIN"] = args.domain
    os.environ["OPENAI_API_TYPE"] = "open_ai"
    os.environ["OPENAI_API_BASE"] = args.base_url
    os.environ["OPENAI_API_KEY"] = os.environ.get(args.api_key_env, "EMPTY")
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
        # SentenceTransformers 2.2.2 uses its legacy cache independently.
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(args.hf_home.resolve() / "sentence_transformers"))
    sys.path.insert(0, str(vendor))
    import numpy as np
    import torch
    from llm4crs.agent_plan_first_openai import CRSAgentPlanFirstOpenAI
    from llm4crs.buffer import CandidateBuffer
    from llm4crs.corups import BaseGallery
    from llm4crs.critic import Critic
    from llm4crs.mapper import MapTool
    from llm4crs.query import QueryTool
    from llm4crs.ranking import RecModelTool
    from llm4crs.retrieval import SimilarItemTool, SQLSearchTool
    from llm4crs.utils import FuncToolWrapper, get_openai_tokens
    from llm4crs import prompt
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    versions = {}
    for name in ("torch", "numpy", "pandas", "openai", "langchain", "sentence-transformers", "unirec"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_distribution_registered"
    write_json(audit.output / "environment_versions.json", {"python": sys.version, "packages": versions})
    domain_map = {"item": args.domain, "Item": args.domain.capitalize(), "ITEM": args.domain.upper()}
    names = {key: value.format(**domain_map) for key, value in prompt.TOOL_NAMES.items()}
    gallery = BaseGallery(str(paths["GAME_INFO_FILE"]), str(paths["TABLE_COL_DESC_FILE"]),
                          args.domain + "_information", columns=settings["USE_COLS"],
                          fuzzy_cols=["title"] + settings["CATEGORICAL_COLS"],
                          categorical_cols=settings["CATEGORICAL_COLS"])
    Buffer = make_candidate_buffer_class(CandidateBuffer)
    buffer = Buffer(gallery, num_limit=args.max_candidate_num)
    audit.emit("candidate_boundary_audit", **buffer_boundary_audit(gallery))
    tools = {
        "BufferStoreTool": FuncToolWrapper(buffer.init_candidates, names["BufferStoreTool"], prompt.CANDIDATE_STORE_TOOL_DESC.format(**domain_map)),
        "LookUpTool": QueryTool(name=names["LookUpTool"], desc=prompt.LOOK_UP_TOOL_DESC.format(**domain_map), item_corups=gallery, buffer=buffer),
        "HardFilterTool": SQLSearchTool(name=names["HardFilterTool"], desc=prompt.HARD_FILTER_TOOL_DESC.format(**domain_map), item_corups=gallery, buffer=buffer, max_candidates_num=args.max_candidate_num),
        "SoftFilterTool": SimilarItemTool(name=names["SoftFilterTool"], desc=prompt.SOFT_FILTER_TOOL_DESC.format(**domain_map), item_sim_path=str(paths["ITEM_SIM_FILE"]), item_corups=gallery, buffer=buffer, top_ratio=args.similar_ratio),
        "RankingTool": RecModelTool(name=names["RankingTool"], desc=prompt.RANKING_TOOL_DESC.format(**domain_map), model_fpath=str(paths["MODEL_CKPT_FILE"]), item_corups=gallery, buffer=buffer, rec_num=args.rank_num),
        "MapTool": MapTool(name=names["MapTool"], desc=prompt.MAP_TOOL_DESC.format(**domain_map), item_corups=gallery, buffer=buffer),
    }
    for tool in tools.values():
        audit.wrap_tool(tool, buffer)
    audit.emit("native_tools_ready", tools=[tool.name for tool in tools.values()],
               candidate_count=len(buffer), real_embedding_model="thenlper/gte-base")
    if args.preflight_only:
        return {"status": "preflight_complete_no_llm_call", "usage": audit.usage_summary()}, 0
    results = []
    failed_requests = 0
    for request in requests:
        audit.request_id = request["request_id"]
        before_tools, before_calls, before_errors = audit.tool_calls, audit.client_calls, audit.client_errors
        buffer.clear()
        buffer.clear_tracks()
        critic = Critic(model=args.engine, engine=args.engine, buffer=buffer, domain=args.domain,
                        bot_type="chat", timeout=args.timeout) if args.enable_reflection else None
        bot = CRSAgentPlanFirstOpenAI(args.domain, tools, buffer, gallery, args.engine, "chat",
                                      enable_shorten=False, demo_mode=args.demo_mode,
                                      demo_dir_or_file=str(demos), num_demos=args.num_demos,
                                      critic=critic, reflection_limits=args.reflection_limits,
                                      reply_style="concise", timeout=args.timeout, user_profile_update=-1,
                                      enable_summarize=1, verbose=True)
        bot.init_agent(temperature=0.0)
        bot.set_mode("accuracy")
        audit.wrap_client(bot.agent)
        audit.wrap_client(getattr(bot.memory, "_shortening_bot", None))
        audit.wrap_phase(bot, "plan_and_exe", "planning_and_execution")
        audit.wrap_phase(bot, "_summarize_recommendation", "reader_response")
        if critic:
            audit.wrap_client(critic.bot)
            audit.wrap_phase(critic, "_call", "critic")
        audit.emit("request_start", query=request["query"], chat_history=request.get("chat_history"))
        started = time.monotonic()
        try:
            with get_openai_tokens() as counter:
                response = bot.run({"input": request["query"]}, chat_history=request.get("chat_history"))
                upstream_diagnostic = dict(counter.get())
            tool_used = audit.tool_calls > before_tools
            failure_reply = response.startswith("Something went wrong, please retry.")
            failed = failure_reply or bool(args.require_tool_use and not tool_used)
            row = {"status": "failed_smoke_criteria" if failed else "completed",
                   "response": response, "tool_used": tool_used,
                   "native_failed_times": bot.failed_times,
                   "native_tracker_final": list(buffer.tracker),
                   "candidate_ids_final": list(buffer.get()), "dialogue_memory": bot.memory.get(),
                   "upstream_token_counter_diagnostic": upstream_diagnostic}
        except Exception as exc:
            failed = True
            row = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
            audit.emit("request_error", traceback=traceback.format_exc(), **row)
        failed_requests += int(failed)
        row.update({"request_id": request["request_id"], "elapsed_seconds": time.monotonic() - started,
                    "tool_call_count": audit.tool_calls - before_tools,
                    "client_api_invocations": audit.client_calls - before_calls,
                    "client_api_errors": audit.client_errors - before_errors,
                    "usage": audit.usage_summary(request["request_id"]), "quality_metrics": None})
        results.append(row)
        audit.emit("request_end", result=row)
        write_json(audit.output / "requests.json", results)
    audit.request_id = None
    return {"status": "completed" if failed_requests == 0 else "completed_with_smoke_failures",
            "request_count": len(results), "failed_request_count": failed_requests, "requests": results,
            "tool_call_count": audit.tool_calls, "client_api_invocations": audit.client_calls,
            "client_api_errors": audit.client_errors, "usage": audit.usage_summary(), "quality_metrics": None,
            "interpretation": "Real upstream Agent decisions and tool execution; not recommendation-quality evidence."}, (2 if failed_requests else 0)


def main():
    args = parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    audit = Audit(args.output_dir, "interecagent-" + uuid.uuid4().hex[:16])
    try:
        result, code = execute(args, audit)
    except Exception as exc:
        audit.emit("run_error", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                  "usage": audit.usage_summary(), "quality_metrics": None}
        code = 1
    write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "exit_code": code}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

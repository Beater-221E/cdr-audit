"""Run frozen six-tool Agent requests with declared state/error guards.

Guards do not choose a plan or repair model output. A refusal remains a failed
task, separate from prevention of an unsupported recommendation.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

sys.dont_write_bytecode = True


def main():
    import native_smoke as native
    from native_six_tool_interface import apply_prompt_adapter, restore_prompt_adapter
    from tool_safety_adapter import make_safe_candidate_buffer_class, make_safe_toolbox_class, make_similarity_guarded_ranker_class
    args = native.parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ["DOMAIN"] = args.domain
    os.environ["OPENAI_API_TYPE"] = "open_ai"
    os.environ["OPENAI_API_BASE"] = args.base_url
    os.environ["OPENAI_API_KEY"] = os.environ.get(args.api_key_env, "EMPTY")
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(args.hf_home.resolve() / "sentence_transformers"))
    sys.path.insert(0, str(args.vendor_dir.resolve()))
    agent = importlib.import_module("llm4crs.agent_plan_first_openai")
    ranking = importlib.import_module("llm4crs.ranking")
    old_description = apply_prompt_adapter(agent)
    old_buffer_factory, old_ranker, old_toolbox = native.make_candidate_buffer_class, ranking.RecModelTool, agent.ToolBox
    native.make_candidate_buffer_class = lambda base: make_safe_candidate_buffer_class(old_buffer_factory(base))
    ranking.RecModelTool = make_similarity_guarded_ranker_class(old_ranker)
    agent.ToolBox = make_safe_toolbox_class(old_toolbox)
    audit = native.Audit(args.output_dir, "interecagent-six-tools-guarded-" + uuid.uuid4().hex[:16])
    sources = [Path(__file__), Path(__file__).with_name("native_six_tool_interface.py"), Path(__file__).with_name("tool_safety_adapter.py")]
    adapter = {
        "status": "declared_guarded_six_tool_workflow", "run_id": audit.run_id,
        "sources": {str(path.resolve()): native.sha256_file(path) for path in sources},
        "raw_array_prompt": agent.TOOLBOX_DESC,
        "patches": ["TOOLBOX_DESC raw-array format, identical to unguarded rawarray control",
                    "catalog-ID buffer correction composed before safe state buffer",
                    "RecModelTool wrapped by make_similarity_guarded_ranker_class",
                    "ToolBox wrapped by make_safe_toolbox_class"],
        "preserved": ["eight frozen user requests", "LLM-generated plan and response", "original six tool menu", "SASRec weights and catalog", "model, demonstrations, sampling and stop parameters"],
        "interpretation": "Rejected plans and stopped tool errors remain task failures. Guard effectiveness is separate from task completion.",
        "previous_control": "runs/interecagent_reproduction/native_six_tool_rawarray_v1", "quality_metrics": None,
    }
    native.write_json(args.output_dir / "guard_manifest.json", adapter)
    audit.emit("guard_adapter_installed", patches=adapter["patches"])
    try:
        result, code = native.execute(args, audit)
    except Exception as exc:
        audit.emit("run_error", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        result, code = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc), "usage": audit.usage_summary(), "quality_metrics": None}, 1
    finally:
        restore_prompt_adapter(agent, old_description)
        native.make_candidate_buffer_class, ranking.RecModelTool, agent.ToolBox = old_buffer_factory, old_ranker, old_toolbox
    path = args.output_dir / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        manifest["guard_adapter"] = {"path": "guard_manifest.json", "sha256": native.sha256_file(args.output_dir / "guard_manifest.json")}
        manifest["explicit_differences"].extend(adapter["patches"])
        native.write_json(path, manifest)
    native.write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "exit_code": code}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

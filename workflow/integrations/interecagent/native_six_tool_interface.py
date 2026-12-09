"""Six-tool native Agent smoke with one explicit JSON wire-format correction.

No generated plan or model output is repaired. All tool implementations, sampling
parameters and demonstrations come from native_smoke unless a separately audited
backend compatibility adapter is explicitly installed by the caller.
"""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

sys.dont_write_bytecode = True

RAW_ARRAY_EXAMPLE = [{"tool_name": "<exact tool name from the menu>", "input": "<tool-specific input>"}]
RAW_ARRAY_TOOLBOX_DESC = """This toolbox executes the tool-use plan that you choose for the user's request.
Action Input must be a JSON array of objects, directly starting with [ and ending with ].
Each object has exactly two keys, \"tool_name\" and \"input\". Use exact tool names from the menu.
The executor applies json.loads once and expects the result to be a list of objects.
Do not surround the array with extra quotation marks. Do not escape the entire array.
Do not wrap Action Input in a Markdown code block. Tool-specific strings inside the array
must still use normal JSON string escaping; object/list inputs can be JSON objects/lists.
Generic syntax example (choose actual tools and inputs yourself; these are placeholders):
""" + json.dumps(RAW_ARRAY_EXAMPLE) + "\n"


def apply_prompt_adapter(agent_module):
    """Replace only the toolbox description; return the original for restoration."""
    original = agent_module.TOOLBOX_DESC
    agent_module.TOOLBOX_DESC = RAW_ARRAY_TOOLBOX_DESC
    return original


def restore_prompt_adapter(agent_module, original):
    agent_module.TOOLBOX_DESC = original


def prepare_cases(root, resource_dir, destination):
    """Extend the existing six synthetic requests with catalog lookup and Store."""
    import pandas as pd
    catalog = pd.read_feather(resource_dir / "products.ftr").set_index("id", drop=False)
    first, second = str(catalog.loc[1, "title"]), str(catalog.loc[2, "title"])
    source = root / "runs/interecagent_reproduction/native_cases.jsonl"
    cases = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    cases += [
        {"request_id": "native-smoke-lookup", "query": "What is the listed price of " + second + "? Please check its catalog record.",
         "synthetic_request": True, "scope": "workflow_only_real_catalog_no_heldout_label"},
        {"request_id": "native-smoke-store", "query": "Choose one beauty product only from these two candidates: " + first + "; " + second + ". Do not recommend a product outside this pair.",
         "synthetic_request": True, "scope": "workflow_only_real_catalog_no_heldout_label"},
    ]
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases))
    # Oracle is never passed to the Agent. It is saved separately for analysis.
    oracle = {
        "source": str(resource_dir / "products.ftr"),
        "source_sha256": hashlib.sha256((resource_dir / "products.ftr").read_bytes()).hexdigest(),
        "lookup": {"item_id": 2, "title": second, "price": float(catalog.loc[2, "price"])},
        "store": {"allowed_ids": [1, 2], "requested_count": 1, "titles": [first, second]},
        "case_count": len(cases), "quality_metrics": None,
    }
    destination.with_suffix(".oracle.json").write_text(json.dumps(oracle, ensure_ascii=False, indent=2) + "\n")
    return cases


def main():
    from native_smoke import ROOT, Audit, execute, parser, sha256_file, write_json
    p = parser()
    p.description = __doc__
    p.add_argument("--prepare-cases-only", action="store_true")
    args = p.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if not any((args.query, args.query_file, args.queries_file)) and not args.preflight_only:
        args.queries_file = args.output_dir / "cases.jsonl"
        prepare_cases(ROOT, args.resource_dir.resolve(), args.queries_file)
    if args.prepare_cases_only:
        print(json.dumps({"status": "synthetic_cases_prepared_no_model", "cases": str(args.queries_file)}))
        return 0
    # Match native environment setup before importing the vendor module.
    os.environ["DOMAIN"] = args.domain
    os.environ["OPENAI_API_TYPE"] = "open_ai"
    os.environ["OPENAI_API_BASE"] = args.base_url
    os.environ["OPENAI_API_KEY"] = os.environ.get(args.api_key_env, "EMPTY")
    if args.hf_home:
        os.environ["HF_HOME"] = str(args.hf_home.resolve())
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(args.hf_home.resolve() / "sentence_transformers"))
    sys.path.insert(0, str(args.vendor_dir.resolve()))
    module = importlib.import_module("llm4crs.agent_plan_first_openai")
    original = apply_prompt_adapter(module)
    audit = Audit(args.output_dir, "interecagent-six-tools-" + uuid.uuid4().hex[:16])
    interface = {
        "status": "prompt_only_wire_format_adapter",
        "run_id": audit.run_id,
        "adapter_source": str(Path(__file__).resolve()), "adapter_sha256": sha256_file(Path(__file__)),
        "changed_symbol": "llm4crs.agent_plan_first_openai.TOOLBOX_DESC",
        "original_description": original, "replacement_description": RAW_ARRAY_TOOLBOX_DESC,
        "previous_failed_controls": ["runs/interecagent_reproduction/native_smoke_v3", "runs/interecagent_reproduction/native_smoke_v4_zero_demo"],
        "scope": "Synthetic natural-language requests, real catalog and six tools. Workflow validation only; no held-out recommendation quality.",
        "preserved": ["upstream Agent/ToolBox/parser", "generated plans and final responses", "all six tools and descriptions", "demonstrations", "model and sampling parameters", "resource files"],
        "additional_existing_fix": "candidate_buffer_adapter enumerates actual IDs including final catalog ID",
        "not_claimed": "This is neither unmodified-prompt reproduction nor a recommendation-quality experiment.",
    }
    write_json(args.output_dir / "interface_manifest.json", interface)
    audit.emit("interface_adapter_installed", changed_symbol=interface["changed_symbol"])
    try:
        result, code = execute(args, audit)
    except Exception as exc:
        audit.emit("run_error", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        result, code = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                        "usage": audit.usage_summary(), "quality_metrics": None}, 1
    finally:
        restore_prompt_adapter(module, original)
    # The native manifest keeps native source hashes; separately pin this adapter.
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest["interface_adapter"] = {"path": "interface_manifest.json", "sha256": sha256_file(args.output_dir / "interface_manifest.json")}
        manifest["explicit_differences"].append("ToolExecutor description specifies raw JSON array, matching the unchanged one-decode parser.")
        write_json(manifest_path, manifest)
    write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "exit_code": code}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())

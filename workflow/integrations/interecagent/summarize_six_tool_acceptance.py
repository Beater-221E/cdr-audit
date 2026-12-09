"""Summarize completed real-resource acceptance runs; never execute models."""
import hashlib
import html
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/interecagent_reproduction"
FINAL = "six_tool_validation_v3"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def brief_agent(audit):
    cases = audit["cases"]
    rejected = sum(bool(c.get("error_containment", {}).get("stopped_before_map_and_reader")) for c in cases)
    physical = audit["physical_request_records"]
    usage = {key: sum(r["usage"][key] for r in physical) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    client = audit["client_usage"]["successful_response_usage_sum"]
    return {"case_count": len(cases), "strict_workflow_passes": audit["strict_workflow_passes"],
            "safely_rejected_requests": rejected,
            "other_failed_requests": len(cases) - audit["strict_workflow_passes"] - rejected,
            "tool_call_counts": audit["tool_call_counts"], "tool_calls": sum(audit["tool_call_counts"].values()),
            "physical_llm_calls": len(physical), "physical_usage": usage, "client_usage": client,
            "physical_client_usage_equal": usage == client,
            "case_outcomes": [{key: c.get(key) for key in ("request_id", "strict_workflow_pass", "failed_checks", "error_containment")} for c in cases]}


def build():
    runs = {name: read(BASE / name / "result.json") for name in
            ("six_tool_validation_v1", "six_tool_validation_v2", FINAL)}
    cases = {name: read(BASE / name / "cases.json") for name in runs}
    raw = read(BASE / "six_tool_rawarray_agent_audit_v1.json")
    guarded = read(BASE / "six_tool_guarded_agent_audit_v1.json")
    if runs[FINAL]["status"].startswith("running"):
        raise RuntimeError("Final real-resource run has not completed")
    raw_by_id = {c["request_id"]: c for c in raw["cases"]}
    same_plans = all(c["planner_outputs"] == raw_by_id[c["request_id"]]["planner_outputs"] for c in guarded["cases"])
    same_queries = all(c["synthetic_query"] == raw_by_id[c["request_id"]]["synthetic_query"] for c in guarded["cases"])
    source_diff = subprocess.check_output(["git", "-C", str(ROOT / "third_party/RecAI"),
                                          "diff", "--name-only", "HEAD", "--", "InteRecAgent"], text=True).splitlines()
    notes = {
        "store": ("Store 候选存储", "重复标题输入产生重复 ID；标题本身也可能对应多个商品。", "按 ID 稳定去重；重建候选时清空旧相似分数。不同商品同名的歧义保留并记录。"),
        "lookup": ("Lookup 信息查询", "直接查询与状态保持通过；原执行器不传播工具的失败返回。", "保持查询算法，准确识别固定失败返回并停止后续工具。"),
        "filter": ("HardFilter 条件过滤", "直接过滤正常；与相似分数组合后错位；Agent 的 SELECT title 丢失 ID 导致失败后仍 Map。", "按候选 ID 重映射相似分数；SQL 失败立即停止，不自动修复模型生成的 SQL。"),
        "similar": ("Similar 相似检索", "矩阵阈值与单次打分正常；后接过滤、重排或 Store 时分数与候选脱节。", "分数显式绑定 ID；子集/重排同步更新；新候选使旧分数失效。"),
        "rank": ("Ranking 推荐排序", "模型默认训练模式导致打分不稳定；prefer/unwanted 仅降分，在小候选池中仍返回。", "显式 eval；按原标题映射严格排除已看/不想要项；缺少合法相似分数时拒绝；不改权重或原生评分算法。"),
        "map": ("Map ID 映射", "单次顺序、上限、空集正确；Map 后恢复全目录，直接重复调用越过原候选边界。", "原始 Map 保持不变；安全执行器限定一次且位于计划末尾。直接重复 Map 仍为 known_limit。"),
    }
    tools = []
    for key, (label, problem, repair) in notes.items():
        related = lambda run: [c for c in cases[run] if key in c["tool"].split("+") or c["tool"] == "all"]
        final_related = related(FINAL)
        tools.append({"tool": key, "label": label, "native_issue": problem, "adapter_change": repair,
                      "native_related_failures": [c["case"] for c in related("six_tool_validation_v1") if c["status"] == "fail"],
                      "final_related_cases": [{"case": c["case"], "status": c["status"]} for c in final_related],
                      "judgment": "单次映射通过；直接重复 Map 仍受限，须由执行器约束" if key == "map" else
                                  ("相关实测断言通过" if all(c["status"] == "pass" for c in final_related) else "存在未通过断言")})
    repeat = next(c["actual"] for c in cases[FINAL] if c["case"] == "rank_inference_mode_and_repeatability")
    evidence = ["six_tool_validation_v1/result.json", "six_tool_validation_v2/result.json", FINAL + "/result.json",
                FINAL + "/cases.json", FINAL + "/manifest.json", "six_tool_rawarray_agent_audit_v1.json", "six_tool_guarded_agent_audit_v1.json"]
    report = {"schema": "six_tool_acceptance_v1", "date_pacific": "2026-11-10",
              "status": "tool_contracts_tested_with_declared_adapters_agent_baseline_not_accepted",
              "scope": "Synthetic requests and boundary cases over the real official Beauty catalog, similarity matrix, GTE model and SASRec checkpoint; local Qwen2.5-7B Agent.",
              "synthetic_requests": True, "quality_metrics": None, "metrics_reproduced": False,
              "native_source_changed": bool(source_diff), "native_source_diff_paths": source_diff,
              "vendor_commit": "0959ecb05b0794748426e73e6efc1b6b35ec433d",
              "direct_tool_runs": runs, "six_tools": tools,
              "ranker_repeatability": {k: v for k, v in repeat.items() if "scores" not in k},
              "agent_raw_array": brief_agent(raw), "agent_guarded": brief_agent(guarded),
              "paired_agent_checks": {"same_eight_requests": same_queries, "all_planner_outputs_identical": same_plans},
              "native_agent_baseline_accepted": guarded["strict_workflow_passes"] == guarded["case_count"],
              "memory_confirmatory_experiment_started": False,
              "v2_to_v3_test_correction": "v2 preserved 35 pass, 1 harness fail, 1 known_limit. The invalid-JSON case originally expected a returned error; guarded execution correctly raises ToolSafetyError without mutating candidates. v3 explicitly tests that exception and unchanged state. The adapter was not changed for this rerun.",
              "interpretation": ["工具契约修复不等于 Agent 完成任务；安全拒绝单列，仍是任务未完成。",
                                 "两个 Agent 版本使用相同请求和提示，八条规划输出逐字相同；已观察到的错误阻断可归因于执行适配。",
                                 "原六工具原始解析失败记录保留。本轮 raw-array 提示适配解除调用障碍，但自主规划仍未达到主实验基线验收。",
                                 "只有测试覆盖的输入和状态转移获得验证，不作绝对安全承诺；本轮不提供文字记忆增益或推荐质量证据。"],
              "evidence": [{"path": "reports/interecagent_reproduction/" + p, "sha256": sha(BASE / p)} for p in evidence],
              "adapter_sha256": sha(ROOT / "integrations/interecagent/tool_safety_adapter.py")}
    return report


def table(headers, rows):
    esc = lambda value: html.escape(str(value))
    return '<table><tr>' + ''.join('<th>' + esc(x) + '</th>' for x in headers) + '</tr>' + ''.join('<tr>' + ''.join('<td>' + esc(x) + '</td>' for x in row) + '</tr>' for row in rows) + '</table>'


def render(report):
    final = report['direct_tool_runs'][FINAL]
    raw, guard = report['agent_raw_array'], report['agent_guarded']
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六工具验收</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1120px;margin:32px auto;padding:0 20px;color:#172334}table{border-collapse:collapse;width:100%;margin:18px 0}td,th{border:1px solid #ccd5df;padding:10px;text-align:left;vertical-align:top}code{overflow-wrap:anywhere}a{color:#1553a5}</style>',
             '<h1>六工具验收：实现契约与 Agent 任务分开判定</h1><p>2026-11-10 Pacific</p>',
             '<p>最终真实资源检查：{} 项通过，{} 项失败，{} 项已知限制。安全适配后的 Agent 仍只有 {}/{} 项严格任务通过；{} 项安全拒绝不能计为推荐成功。</p>'.format(final['pass'], final['fail'], final.get('known_limit', 0), guard['strict_workflow_passes'], guard['case_count'], guard['safely_rejected_requests']),
             '<p>请求与边界案例为人工构造；目录、相似矩阵、GTE 和 SASRec 权重均为官方真实资源，Agent 使用本地 Qwen2.5-7B。没有留出标签，不报告 NDCG、Recall 或文字记忆收益。官方源码未修改，适配位于独立模块。</p><h2>六工具结果</h2>']
    parts.append(table(['工具', '原始路径发现', '明确适配', '最终判定'], [[t[k] for k in ('label', 'native_issue', 'adapter_change', 'judgment')] for t in report['six_tools']]))
    parts.append('<p>直接重复 Map 仍标为 known_limit。恢复全目录是原工具行为；同一 Agent 计划中由执行器拒绝重复或非终端 Map。不同商品同名、未知标题被 fuzzy 映射等语义边界仍须在主实验中控制。</p><h2>直接工具与状态测试</h2>')
    parts.append(table(['运行', '案例', '通过', '失败', '已知限制', '工具调用', '秒'], [[n, r['case_count'], r['pass'], r['fail'], r.get('known_limit', 0), r['tool_calls'], round(r['elapsed_seconds'], 2)] for n, r in report['direct_tool_runs'].items()]))
    parts.append('<p>' + html.escape(report['v2_to_v3_test_correction']) + '</p><p>最终运行包含正常工具计算、边界/状态检查和五项执行器拒绝测试；拒绝测试通过意味着错误被阻断，并不代表生成有效推荐。正确 SELECT id 的价格过滤通过独立元数据 oracle；SELECT title 丢失 ID 的错误不会被适配层偷偷修复。</p>')
    repeat = report['ranker_repeatability']
    parts.append('<p>SASRec 原构造器 training={}；同输入在显式训练模式重复打分的最大差为 {}，eval 模式为 {}。这是推理模式修复的真实数值证据。</p>'.format(repeat['native_constructor_training_before_adapter_eval'], repeat['explicit_training_mode_repeat_max_abs_diff'], repeat['explicit_eval_repeat_max_abs_diff']))
    parts.append('<h2>同八个请求的自主 Agent</h2>')
    parts.append(table(['版本', '严格完成', '安全拒绝', '其它失败', '工具调用', 'LLM 调用', '输入 / 输出 token'], [[label, '{}/{}'.format(a['strict_workflow_passes'], a['case_count']), a['safely_rejected_requests'], a['other_failed_requests'], a['tool_calls'], a['physical_llm_calls'], '{:,} / {:,}'.format(a['physical_usage']['prompt_tokens'], a['physical_usage']['completion_tokens'])] for label, a in [('raw-array 提示适配', raw), ('同提示 + 工具安全适配', guard)]]))
    parts.append('<p>八条规划输出逐字相同。安全层阻止价格 SQL 失败后继续映射，也阻止无有效候选/相似分数时继续生成推荐。其余失败包括虚构占位商品、错误调用 Store、跳过排序和不满足当前请求。token 减少来自提前停止错误路径，不能解释为等质量省 token。输入已包含工具结果；两组物理调用账本均与客户端 usage 一致。</p><h2>结论与边界</h2><ul>')
    parts.extend('<li>' + html.escape(x) + '</li>' for x in report['interpretation'])
    parts.append('</ul><p>可复用已验证的工具契约，在新的开发请求上验证自主规划；固定工具轨迹的记忆归因须单独报告。完整六工具 Agent 基线尚未验收，新的记忆确认实验未启动。</p><h2>证据与复跑</h2><ul>')
    for evidence in report['evidence']:
        rel = evidence['path'].split('reports/interecagent_reproduction/', 1)[1]
        parts.append('<li><a href="{}">{}</a></li>'.format(html.escape(rel), html.escape(rel)))
    parts.append('</ul><p><a href="REPRODUCE.txt">复跑命令</a> · <a href="six_tool_acceptance.json">机器可读汇总</a> · <a href="../../integrations/interecagent/tool_safety_adapter.py">独立适配模块</a></p></html>')
    return '\n'.join(parts)


def update_navigation(report):
    final, guard = report['direct_tool_runs'][FINAL], report['agent_guarded']
    summary = '六工具真实资源终验：{} 项通过、{} 项失败、{} 项直接 Map 重复调用限制；安全执行器拒绝重复或非终端 Map。相同八条请求的 Agent 严格完成 {}/{}，另有 {} 项安全拒绝、{} 项其它失败。工具修复已验证，完整自主 Agent 基线尚未验收。原论文指标未复现，新的记忆确认实验未启动。'.format(final['pass'], final['fail'], final.get('known_limit', 0), guard['strict_workflow_passes'], guard['case_count'], guard['safely_rejected_requests'], guard['other_failed_requests'])
    path = BASE / 'progress.json'
    progress = read(path)
    progress['date'], progress['status'] = '2026-11-10', report['status']
    progress['metrics_reproduced'] = False
    progress['new_confirmatory_memory_experiment_enabled'] = False
    progress['latest_six_tool_acceptance'] = {key: report[key] for key in ('date_pacific', 'status', 'direct_tool_runs', 'agent_raw_array', 'agent_guarded', 'paired_agent_checks', 'native_agent_baseline_accepted', 'native_source_changed', 'v2_to_v3_test_correction')}
    progress['latest_six_tool_acceptance']['summary_zh'] = summary
    progress.setdefault('reports', {}).update({'six_tool_acceptance': 'reports/interecagent_reproduction/six_tool_acceptance.html', 'six_tool_acceptance_json': 'reports/interecagent_reproduction/six_tool_acceptance.json', 'six_tool_final_contracts': 'reports/interecagent_reproduction/' + FINAL + '/result.json', 'six_tool_guarded_agent': 'reports/interecagent_reproduction/six_tool_guarded_agent_audit_v1.json'})
    path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + '\n')
    path = ROOT / 'CURRENT.html'
    current = path.read_text()
    start = current.index('<div class="status">')
    end = current.index('</div>', start) + len('</div>')
    current = current[:start] + '<div class="status"><strong>当前工作：</strong>' + summary + ' <a href="reports/interecagent_reproduction/six_tool_acceptance.html">本轮验收与证据</a>。旧实验及失败记录保留。</div>' + current[end:]
    current = current.replace('状态记录：2026-11-09。', '状态记录：2026-11-10。')
    heading = '<table><tr><th>入口</th><th>用途与状态</th></tr>'
    row = '<tr id="six-tool-acceptance"><td><a href="reports/interecagent_reproduction/six_tool_acceptance.html">六工具完整验收</a> · <a href="reports/interecagent_reproduction/six_tool_acceptance.json">汇总数据</a></td><td>' + summary + '</td></tr>'
    if 'id="six-tool-acceptance"' not in current:
        current = current.replace(heading, heading + '\n' + row, 1)
    current = current.replace('六工具 smoke 原始失败结果', '历史六工具 smoke 原始失败结果')
    path.write_text(current)


def append_commands():
    path = BASE / 'REPRODUCE.txt'
    marker = '8. 六工具真实资源验收（2026-11-10 Pacific）'
    if marker in path.read_text():
        return
    prefix = 'kubectl exec user-1928703 -- env PYTHONPATH=/home/user/agent4rec/.venvs/interecagent/lib/python3.9/site-packages OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= HF_HOME=/home/user/agent4rec/.cache/interecagent-hf SENTENCE_TRANSFORMERS_HOME=/home/user/agent4rec/.cache/interecagent-hf/sentence_transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /home/user/agent4rec/.cache/interecagent-python/cpython-3.9.25-linux-x86_64-gnu/bin/python3.9 -u /home/user/agent4rec/integrations/interecagent/'
    lines = ['\n' + marker, '', '最终报告 six_tool_acceptance.html/.json；原始源码未修改。所有输出目录须为新目录。', '真实资源工具测试不调用 LLM；Agent 两组会调用已有 GPU 7B 服务。CPU 客户端的 CUDA_VISIBLE_DEVICES 为空，不影响独立 GPU 模型服务。', '', 'CPU 适配回归（15项）：', '  /usr/bin/python3 -B integrations/interecagent/test_tool_safety_adapter.py', '', '最终六工具契约（37项，正常与拒绝测试分开）：', '  ' + prefix + 'validate_six_tools.py --safe-adapters --output-dir /home/user/agent4rec/reports/interecagent_reproduction/six_tool_validation_rerun', '', '去掉 --safe-adapters 可运行当前扩展测试集的原始工具版本；这不是历史v1的精确30项计数复现。v1/v2/v3原始结果保留，v3仅修正非法JSON测试对明确异常的期望，不修改适配层。', '直接重复Map仍known_limit；执行器拒绝该计划不等于修改原Map实现。', '所有请求人工构造，官方资源真实；无质量标签，无推荐质量指标。', '']
    suffix = ' --base-url http://127.0.0.1:18090/v1 --queries-file /home/user/agent4rec/runs/interecagent_reproduction/six_tool_interface_cases_v1/cases.jsonl --hf-home /home/user/agent4rec/.cache/interecagent-hf --demo-mode fixed --num-demos 3 --enable-reflection 0 --output-dir /home/user/agent4rec/runs/interecagent_reproduction/'
    for label, script, output in [('同八请求 raw-array 提示版本', 'native_six_tool_interface.py', 'native_six_tool_rawarray_rerun'), ('同八请求工具安全适配版本', 'native_six_tool_guarded.py', 'native_six_tool_guarded_rerun')]:
        lines.extend([label + '：', '  ' + prefix + script + suffix + output, ''])
    lines.extend(['从本轮冻结原始结果重新生成汇总/导航（仅CPU分析，不运行实验）：', '  /usr/bin/python3 -B integrations/interecagent/summarize_six_tool_acceptance.py', '', 'Agent错误阻断成功单列为安全拒绝，不能计为推荐任务完成。token减少由提前终止错误路径产生，不是等质量记忆节省的证据。', ''])
    with path.open('a') as stream:
        stream.write('\n'.join(lines))


if __name__ == '__main__':
    report = build()
    pair_path = BASE / 'six_tool_agent_pair_comparison_v1.json'
    report['agent_pair_comparison'] = read(pair_path)
    report['evidence'].append({'path': 'reports/interecagent_reproduction/' + pair_path.name, 'sha256': sha(pair_path)})
    (BASE / 'six_tool_acceptance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    (BASE / 'six_tool_acceptance.html').write_text(render(report))
    update_navigation(report)
    append_commands()
    print(json.dumps({'final_tool_run': report['direct_tool_runs'][FINAL], 'native_source_changed': report['native_source_changed'], 'agent_strict_passes': report['agent_guarded']['strict_workflow_passes'], 'reports_written': ['six_tool_acceptance.json', 'six_tool_acceptance.html'], 'navigation_updated': True}, ensure_ascii=False))

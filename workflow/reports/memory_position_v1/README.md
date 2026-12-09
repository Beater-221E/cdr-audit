# memory_position_v1：已完成实验 A

全部2,576次reader完成：16技术检查+2,560正式，0writer/encoder、0自动重试；2026-11-15 Pacific 19:27–20:06。技术、正式质量和最终完整性门槛均PASS；独立验证PASS。当前决策STOP，不进入B。

主HR交互K=+0.01047619，95% CI [−0.03403431,+0.05611501]；未识别方向，也未排除±0.02。不能解释为位置无效或摘要改善。

- 完整九节报告：`mechanism_report_v3.md`；最终决策：`decision.md`。
- 机器可读结果：`analysis.json`；`means.csv`、`effects.csv`、`per_user.csv`、`repeat_disagreement.csv`、`strata.csv`、`hit_transitions.csv`。
- 独立审计：`independent_execution_validation.json`；解释复核：`final_interpretation_review.json`。
- 旧竞争画像静态覆盖：`legacy_competition_coverage.json/.csv`，不是新机制确认。
- 预分析：`pre_analysis_plan_position_v1.md`；准备校验：`VALIDATION.json`；执行前测试分别12项、49项。
- `protocol.json`、`FREEZE.json`、`prepared_requests.json`、`reader/`链接到`../../runs/memory_position_v1/`的规范数据。实际授权、EXECUTION_FREEZE、PREFLIGHT、RESOURCE_CHECK、STATUS、FINAL_INTEGRITY、SERVER_RECONCILIATION及WORKFLOW_STATUS也在该runs目录。

冻结PAP/protocol中的未授权、零调用状态是执行前历史快照，未被事后改写；本轮新授权与终态分文件记录。FREEZE冻结研究输入与准备代码，EXECUTION_FREEZE冻结执行/分析实现；最终报告不属于执行前冻结内容。`FINAL_OUTPUT_MANIFEST.json`登记最终输出。`write_final_report.py`只是从完成后的结果生成文档，不改变分析，也不会调用模型。

预检最初将tokenizer返回字典的字段数误计为token数，已在首次调用前纠正并保留撤回记录；最终4996–6209输入tokens在32768上下文内。两次本地只读监控退出未影响pod内后台执行，没有重复启动实验。未知归属服务未被停止。本轮不修改旧实验或论文正文，v2 STOP_FORMAT_FAILED仍保留。

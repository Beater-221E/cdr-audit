# v2 决策记录

当前状态：**STOP_FORMAT_FAILED；已授权首阶段完成，后续实验停止。**

2026-11-15，用户明确授权“首阶段，最多376次reader”。实际完成16次技术检查和360次正式格式/重复控制，0 writer、0 encoder，无重试。两台项目服务各188次；客户端与物理日志376/376一致。冻结输入、执行代码及准备文件hash未变。

| 冻结检查 | 结果 | 要求 | 判定 |
|---|---:|---:|---|
| technical有效 | 16/16 | 16/16 | PASS |
| F20/M20有效 | 119/120 | ≥118/120 | PASS |
| 相同top10请求重复有序一致 | 120/120 | ≥114/120 | PASS |
| top10a与top20前缀有序一致 | 49/120 | ≥114/120 | FAIL |

相同top10请求在本批可重复；改变请求返回数量后，新top20的前十经常改变。119个有效比较中62个改变成员、8个只变顺序，另1条无效仍计入120对分母。不因辅助分析放宽门槛。此结果不识别摘要机制，也未证明格式变化对M比F的影响更大。

按预设规则，不执行剩余pilot的168次或main的2,560次，不自动改full50、token预算、prompt或样本。top20不能补全旧top10隐藏rank；120/120不证明模型普遍确定，也未测top20重复性。

| 项目 | 当前状态 |
|---|---|
| 16次技术检查、360次正式请求 | COMPLETE |
| 独立解析与逐条指标复算 | PASS；1,128单元，0差异 |
| 首阶段物理日志对账 | PASS；376次，0重复 |
| top20兼容gate | FAIL；49/120<114/120 |
| pilot B / E reader效果 | NOT_RUN |
| main位置交互与CI | NOT_RUN |
| 人工事实核查 | 未完成 |
| v1全局mediator搜索STOP | 保持有效 |

证据见`pilot_execution_validation.json`、`pilot_analysis.json`、`pilot_execution_report.md`。冻结的`pilot_format_control.md`、`pre_analysis_plan_v2.md`和prepared协议保留执行前文字，是历史方案而非当前状态；执行前报告归档于`amendments/authorized_stage_A_2026-11-15/`。

若将来修改，须另建版本并保留失败。优先保持top10任务、仅改变明确呈现因素，这是建议，不是自动执行许可。不恢复全局mediator搜索，不将失败改写为“已证明边界机制”。

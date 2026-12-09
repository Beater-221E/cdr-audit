# 位置实验 A：最终决策

**COMPLETED / AUDIT PASS / UNRESOLVED / STOP**。全部2,576次reader已完成（16技术+2,560正式），0writer/encoder、0重试；不进入B。推理完成于2026-11-15 20:05:56 Pacific，自动分析20:06:01完成。

| 必须回答的问题 | 最终答案 |
|---|---|
| K是否排除0？ | 否。HR K=+0.01048 [-0.03403, +0.05612]，95% CI跨0。 |
| 是否排除±0.02大幅调节？ | 否。CI同时覆盖−0.02和+0.02，不能宣称等价或位置无效。 |
| 是否因退化CI而不可解释？ | 否，非退化；执行可信但精度不足。 |
| common-valid是否改变判断？ | 否。317人，K=+0.01436 [-0.02886, +0.05995]。 |
| 是否进入B1/B2/B3？ | 全部不执行。B1仅可作为未来独立表示策略提案，另立协议并获授权；B2缺少已识别交互，B3不启动。 |
| 是否保留v2停止？ | 是。STOP_FORMAT_FAILED仍有效，top20/full50不重做。 |
| 当前论文定位 | 保留boundary/measurement audit；没有稳定证据识别位置对摘要差异的调节或统一机制。 |

正K不代表摘要改善：M置前HR下降3.51pp，F下降4.55pp；两者都是次要分解，不能代替主K。after中M−F的HR/NDCG区间均跨零，同一320人也不是新确认集。重复门槛1276/1280通过，其中全部1276有效配对有序一致；8条无效涉及3用户，严格零与common-valid结论一致。

独立验证PASS、0差异；170,745为审计检查数，7,680为独立HR/NDCG值核对数，另3,840项rank/NA。此次完整核对不补齐旧实验的全局日志缺口。数据与完整解释见`analysis.json`、`independent_execution_validation.json`及`mechanism_report_v3.md`。旧协议中的NOT_RUN为执行前冻结快照，当前授权见`authorization.json`，实际终态见`execution_status.json`。

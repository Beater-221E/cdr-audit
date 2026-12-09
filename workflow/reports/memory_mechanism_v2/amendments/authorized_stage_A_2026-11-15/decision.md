# v2 决策记录

状态：**DESIGN_ONLY / NOT_RUN**。

## 当前决策

本轮只构建零新模型调用的定位与测量方案，保留 v1 STOP，不后台调用、不提交执行申请，也不声称人工事实核查已完成。现有命中丢失定位不能恢复未输出 rank 或证明统一机制；本轮不做全局机制搜索。

7/17/9等标签先作交叉描述；主分类保持互斥，使用正确风险分母。M/M2/S/G不能混成 paraphrase variance；E只作为另一个表示策略。

## 最小下一步及调用边界

先交用户审阅。若以后明确授权，第一批只含 technical4 的16次与 format60 的360次，**硬上限376 reader、0 writer**。technical或任一格式gate失败就停止。gate通过只代表操作兼容性，不证明top10/top20等价。

第一批不包含余下pilot或main。gate通过后，B仍需另行授权168次；main需独立授权2,560次。完整提案3,104 reader、0 writer不是当前执行/授权量。main不复用任何历史或pilot输出充当重复。

## 主方案边界

main固定IO320，八个domain×CF格各40；pilot96和format60有意嵌套。CF6–10全体只有88人，不能声称可建立360人平衡主样本或与pilot分离的平衡样本。

唯一干预是source_evidence键从candidates之后移到之前，target_domain保持末尾；内容和CF固定。F/M×before/after四prompt各新鲜调用两次。唯一primary为按原IO840构成加权的HR@10交互，实质阈值0.02。重复不是新增用户，K功效未知，旧gap不能代替K精度。

## 停止和重开规则

1. 格式gate失败：保留失败并停止，不自动full50、调prompt/预算或补样本。
2. E实际reader tokenizer不可用，或抽取配置未冻结：不运行E，不用embedding token代替。
3. main CI宽：报告unresolved后停止，不追样本、不改假设。
4. CI约束了预设幅度：只限制本位置干预，不推出所有机制不存在或摘要普遍等价。
5. K为正：仍分解四均值，不把facts下降说成summary改善。
6. 输入/版本/日志问题：保留记录并报告，不修改冻结旧文件、不清理未核实归属服务。
7. 用户后续决定改变方案：另建版本、保留本方案和已见结果，不覆盖历史。

| 项目 | 状态 |
|---|---|
| 新reader/writer输出 | NOT_RUN |
| technical/format gate | NOT_RUN |
| E reader效果 | NOT_RUN |
| main效应、CI和分解 | NOT_RUN |
| 人工事实核查 | 未完成 |
| v1 STOP | 保持原状 |

方案文件：measurement_ladder.md、pilot_format_control.md、pre_analysis_plan_v2.md。

## 新附件增补决定

已补齐target-competition coding；56例不变，164条交换记录校验一致。强命中CF更强换入项0/7，救回失败7/9，全部lost中M新增代理优势5/24，均只作描述。不能由此将M1/M2/M3排成已被支持的统一机制，也不能把未被代理解释的交换命名random。

下一步仍是已限定的376次首阶段，不自动启动544次完整pilot或2560次main。新附件硬约束再次要求新模型调用得到明确授权；本轮只准备离线请求，未提交推理请求。首阶段须审阅准备校验并获得明确授权，执行前核对模型/后端身份、可用资源及日志归属。

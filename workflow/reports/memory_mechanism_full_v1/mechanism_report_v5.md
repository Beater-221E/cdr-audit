# 跨域文字记忆机制检查 Stage1 结果报告

**Stage1 已完成并通过执行与指标审计；未识别稳定的跨域退化机制。** IO上的摘要相对facts劣势在同一批用户的新调用中再次出现，CV没有确认同一劣势。四个主HR比较在两个域对的98.75%区间全部跨零；预注册决定为 `STOP_NO_STABLE_IDENTIFIED_MECHANISM`。这不是机制不存在的证明，也不支持把同用户重跑称为独立人口确认。

## 1. 已核实事实

后台流程于 **2026-11-16T00:48:58-08:00（美国太平洋时间）** 完成。1,212名既有用户：IO840、CV372；正式9,324次reader，技术16次，总9,340次。0 writer、0 encoder、0自动重试；Stage2–4未执行。正式9,300条有效、24条已核实执行但格式无效；无缺失或未知执行。技术16/16有效、8/8对重复排序一致，各臂质量门槛均通过。

9,340次请求全部与物理服务端记录对应；独立复算18,648个HR/NDCG指标及9,324个rank字段，并核对184个聚合点估计，差异为0。独立核验没有另行重算bootstrap区间；bootstrap实现已通过执行前代码审查和合成测试。来源：[WORKFLOW_STATUS.json]($PROJECT_HOME/agent4rec/runs/memory_mechanism_full_v1/WORKFLOW_STATUS.json)、[SERVER_RECONCILIATION.json]($PROJECT_HOME/agent4rec/runs/memory_mechanism_full_v1/SERVER_RECONCILIATION.json)、[independent_metric_validation.json]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/independent_metric_validation.json)。

## 2. 不能声称

- 摘要具有普遍或已跨域确认的劣势：CV的M−F区间跨零，且NDCG仍允许超过+0.01的收益。
- 已找出信息丢失、连贯性、格式或个性化的统一机制：主比较未提供校正后方向证据，干预也未纯粹隔离这些概念。
- 所有机制都不存在：多数区间仍允许实质大小的差异，部分干预覆盖有限。
- neutral/generic稳定优于个人摘要：IO的两条NDCG解释性信号在common-valid下跨零。
- facts完全无用：IO的F−L0在HR上有解释性正证据，NDCG未确认；不能跨指标一概而论。
- 重新调用同一批用户是独立cohort确认，或本次新日志审计修复了旧实验的全部日志缺口。

## 3. 机制全景与设计矩阵

Stage1保持候选、别名、CF分数/排序、reader、top10输出和证据位置不变。IO八臂、CV七臂（没有M2），只替换源域文字。完整冻结设计见[design_matrix.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/design_matrix.csv)和[pre_analysis_plan_full_v1.md]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/pre_analysis_plan_full_v1.md)。其中“未运行”属于执行前历史记录，本报告登记最终状态；冻结协议未改。

| 方向 | 已执行对照 | 可识别范围与限制 |
|---|---|---|
| 内容/具体信息 | E−M、E−F | 预算内字段抽取策略；仅6/1,212保留全部字段，不是保真摘要 |
| 句序/连贯性 | S−M | 句序置换；47人无实际变化，保留ITT，非所有连贯性机制 |
| 用户内容/通用画像 | G−M | 特定公共generic句池，不是所有画像方法 |
| 中性文本/长度 | M−N、N−L0 | 与M精确token匹配的公共句池，N/G约62%重复句，仍保留M长度信息 |
| 原始facts | F−N、F−L0 | 当前短metadata事实利用，HR与NDCG分开 |
| Writer | IO M2−M | 两个既有writer版本、长度不匹配，不能估计改写总体方差 |
| Domain/metric | IO与CV分别报告；HR/NDCG/命中和可见rank | 固定注入正例候选池内的条件排序，top10外rank为NA |
| 纯格式、位置、CF顺序、候选政策、reader替换 | 本阶段未做纯隔离或交互 | 不能由主比较空结果宣称已排除；后续设计尚未执行 |

## 4. Stage1 结果

主表按冻结的strict-zero口径：仅已执行且核实的无效输出计0，不回退CF；这与历史主表的回退口径不同，不能将两轮小数值差直接解释为模型变化。HR为百分比，NDCG为原始单位。来源：[means.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/means.csv)。

| 条件 | IO HR@10 | IO NDCG@10 | CV HR@10 | CV NDCG@10 |
|---|---:|---:|---:|---:|
| L0 无source | 37.976% | 0.23323 | 45.430% | 0.26278 |
| N 中性公共文字 | 38.095% | 0.23362 | 45.430% | 0.26375 |
| F 原始facts | 39.405% | 0.23620 | 44.086% | 0.25646 |
| M 个人摘要 | 37.500% | 0.22621 | 44.624% | 0.26109 |
| M2 第二writer摘要 | 37.381% | 0.22722 | 未设此臂 | 未设此臂 |
| E 预算抽取文本 | 38.214% | 0.23209 | 45.430% | 0.26131 |
| S 句序置换摘要 | 37.619% | 0.22656 | 45.699% | 0.26440 |
| G 通用画像 | 39.048% | 0.23380 | 45.699% | 0.26343 |

**摘要劣势复核是解释性95%比较。**

| 摘要M减facts F | IO 840 | CV 372 |
|---|---|---|
| HR差（百分点） | -1.90 [-3.33, -0.60] | +0.54 [-1.61, +2.69] |
| NDCG差 | -0.00999 [-0.01709, -0.00342] | +0.00463 [-0.00556, +0.01538] |

IO区间支持负差，但NDCG区间同时容许小于和大于0.01的损失，不能确认损失至少为0.01。CV区间跨零且容许+0.01以上的收益，没有复现劣势；这也不是证明两个域对间存在显著交互。两域均为既有用户的同cohort复核。

**唯一主family：HR差，单位为百分点，98.75% CI。**

| 预设比较 | IO | CV | 判断 |
|---|---|---|---|
| M−N 个人摘要减中性文字 | -0.60 [-2.14, +0.95] | -0.81 [-3.90, +2.42] | 两域均跨零 |
| E−M 抽取文本减摘要 | +0.71 [-0.60, +2.14] | +0.81 [-1.88, +3.49] | 两域均跨零 |
| S−M 句序置换减原摘要 | +0.12 [-1.43, +1.67] | +1.08 [-1.08, +3.23] | 两域均跨零 |
| G−M 通用画像减个人摘要 | +1.55 [-0.12, +3.33] | +1.08 [-1.61, +4.03] | 两域均跨零 |

没有主比较达到跨域候选提名要求；即使不考虑至少2pp的提名门槛，八个校正区间也全部跨零。IO的S−M校正HR区间完全位于±2pp内，限制了这一次句序操作的大幅平均HR效应；对应NDCG为+0.00035 [-0.00608, +0.00704]（95%），位于±0.01内。CV的句序效应仍精度不足。不能将此推广为所有连贯性机制无效。

**校正区间提供的单侧界限。** G−M区间反向后，个人摘要M相对此特定通用文字G的HR优势上界为IO 0.12pp、CV 1.61pp，均低于2pp（同一98.75%区间的直接变换，并非新增检验）。S−M的下界为IO -1.43pp、CV -1.08pp，也限制了当前句序打乱造成至少2pp平均HR损失的解释。这些界限不等于处理完全等价，不代表所有个性化/连贯性机制，也不能直接解释M−F的损失。

**命中与排序分解。** IO的M−F新增命中9、丢失25、共同命中306、共同未命中500；NDCG改善39、不变748、恶化53。共同命中者中30人排名改善、28人恶化、248人不变。CV新增命中10、丢失8。IO在834个F/M均有效用户中，463人的top10成员集合改变，但这不是463个target丢失；集合变化、目标命中变化和NDCG变化必须分开。来源：[hit_transitions.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/hit_transitions.csv)、[effect_distributions.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/effect_distributions.csv)、[set_changes.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/set_changes.csv)、[rank_transitions.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/rank_transitions.csv)。

**预设敏感性。** 全臂共同有效用户为IO829、CV368；保留原donor组件和原目标域权重。这是处理后子集敏感性，不替代全体分析。

| 全臂共同有效 M−F（95% CI） | IO829 | CV368 |
|---|---|---|
| HR差（百分点） | -1.93 [-3.28, -0.60] | +0.27 [-1.90, +2.45] |
| NDCG差 | -0.00928 [-0.01609, -0.00307] | +0.00179 [-0.00694, +0.01070] |

IO劣势及CV未决的判断均保留；全臂共同有效、主family共同有效两种敏感性中，所有主HR区间仍跨零。S实际可操纵子集IO816的HR差为+0.13 [-1.10, +1.35]pp（解释性95%），未发现无操纵病例掩盖大幅IO平均句序效应的证据。

**辅助观察，不升级为主机制结论。**

- N−L0 HR：IO +0.12 [-0.83, +1.07]pp；CV +0.00 [-1.88, +1.88]pp（95%）。两域区间在±2pp内，NDCG区间也在±0.01内；仅限制这一种中性文字的平均效用影响。即便如此，N相对L0在IO836个共同有效者中改变263人的top10集合，在CV372人中改变147人：输出响应不能充当效用改善或偏好迁移证据。

- IO F−L0 HR为+1.43 [+0.24, +2.62]pp，NDCG为+0.00297 [-0.00303, +0.00850]（95%）；不能把本轮概括为所有源域facts无用。CV没有确认同样收益。

- IO M2−M HR为-0.12 [-1.43, +1.19]pp，NDCG为+0.00101 [-0.00535, +0.00773]（95%）。所测两个writer版本的平均差被限制在HR±2pp/NDCG±0.01，但这不能识别所有writer或paraphrase方差。

- IO的M−N NDCG为-0.00741 [-0.01499, -0.00016]，G−M为+0.00759 [+0.00061, +0.01491]（95%解释性）。全臂共同有效后分别为-0.00630 [-0.01370, +0.00069]和+0.00649 [-0.00018, +0.01355]，均跨零；不能突出为稳健的generic/neutral优势。

完整估计、校正口径和子集记录见[effects.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/effects.csv)、[analysis.json]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/analysis.json)和[policy_exclusions.csv]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/policy_exclusions.csv)。

## 5. Stage2 screening

未执行。先前20条件饱和设计与32条件半分数设计仍只是互斥候选；16条件不足以估计完整20参数模型，hard5候选构造核验尚未完成。Stage1没有提出符合门槛的跨域候选，不自动进入环境交互screen，也不从本轮宽区间推出位置、CF顺序、候选或reader因素已被排除。

## 6. Stage3和Stage4

未授权、未执行。预注册决定为 `STOP_NO_STABLE_IDENTIFIED_MECHANISM`；不是执行失败。若未来提出新的隔离实验，应作为新的、有限问题与独立授权，不把已用1,212人的再次调用当独立确认，不因本轮方向临时加臂或更换阈值。

## 7. 机制判定表

| 解释候选 | 本轮证据 | 允许判断 |
|---|---|---|
| 摘要丢失具体信息 | 两域E−M主HR区间跨零；E不保留全部事实 | 未证实，也未排除 |
| 句序/连贯性 | IO S−M的HR区间在±2pp内，CV更宽；实际可操作子集无反向结论 | 限制当前句序操作的大幅IO平均作用，不能排除所有连贯性机制 |
| 个性化内容有效 | M−N及G−M均无主family方向证据；generic点估计更高但不稳健 | 未证明个人摘要有额外效用，也未证明个性化无用 |
| 任意文字造成退化 | N−L0效用变化小且区间有界，但集合变化明显 | 强调响应与效用分离；不能归因于任意文本/长度的一般机制 |
| facts无信号 | IO F−L0 HR有解释性正差，NDCG未确认，CV未确认 | 不支持一概声称facts无用 |
| Qwen writer独有缺陷 | IO两writer摘要平均差小，长度与内容未纯匹配 | 尚无证据把劣势归于这一个writer |
| CF锚定/位置/候选竞争/纯格式 | Stage1固定环境且没有纯格式对照；旧位置交互仍宽 | 本轮未识别，不能作为剩余唯一机制 |
| 统一跨域退化机制 | IO M−F负差，CV未复现；四个主family无候选 | 尚未识别，保留条件性boundary表述 |

## 8. 人类审计

本轮没有新增人工事实标签；已有AI辅助审查不是真人真值。E的机械字段覆盖检查也不是对summary factuality的人工认证。没有足够证据将排序劣势直接解释为幻觉、失真或关键事实遗漏。

## 9. 论文修订含义

建议核心论点：**在有目标域CF先验、固定正例注入候选池的跨域top10排序中，源域文字可以改变排序而不产生可靠的效用增量；摘要相对原始facts的劣势在IO同cohort复核中保留，但未在CV确认。预注册的文本对照未识别稳定、可跨域复核的退化机制。**

贡献是有边界的效用与归因审计：将输出变化、目标命中变化、推荐指标和机制归因分开；报告无效输出策略敏感性及精度限制；不以更多条件追求正向结论。当前没有修改论文正文。研究范围仍是两个域对、既有用户、短metadata、单Stage1 reader、CF条件排序；不能推到自然retrieval、零历史cold-start、长程记忆或所有recommender系统。

## 10. 一句话回答

**实验完整完成，IO的局部摘要劣势保留，但没有跨域确认同一劣势或找到统一机制；最明确的分析收获是“文本引起的排序变化不等于推荐收益”，并按预注册规则停止继续扩展机制筛查。**

本报告替代执行前状态说明；执行前版本保留于[mechanism_report_v5_pre_execution.md]($PROJECT_HOME/agent4rec/reports/memory_mechanism_full_v1/mechanism_report_v5_pre_execution.md)。研究FREEZE、EXECUTION_FREEZE、原始模型输出、分析器及统计结果均未修改。

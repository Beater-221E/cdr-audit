# top10 evidence 位置干预：机制探索报告 v3

状态：**COMPLETED / AUDIT PASS / POSITION INTERACTION UNRESOLVED / STOP**。实验于2026-11-15太平洋时间19:27启动、20:05:56完成推理、20:06:01完成自动分析，推理约38分22秒。完成16次技术检查及2,560次正式reader，共2,576次；0 writer、0 encoder、0自动重试，不进入B。当前授权仅覆盖实验A。

## 1. 已核实事实

1. 技术16/16有效、8/8对有序一致；正式2,560条全部执行并核实，2,552有效、8无效，0缺失、0未知执行。服务端物理记录2,576条与2,576个独立client调用一一对应，两服务分别1,286/1,290条。输入、代码、模型身份和最终日志检查均PASS。来源：`execution_status.json`、`FINAL_INTEGRITY.json`、`SERVER_RECONCILIATION.json`。
2. 独立验证器从原始响应与物理日志重新核对调用、payload、样本、指标与精确主K，结论PASS、0差异。总170,745项审计检查不等于170,745个指标值；其中独立HR/NDCG效用核对7,680项（2,560条执行记录及1,280条用户内均值，各两个指标），另3,840项rank/NA核对。来源：`independent_execution_validation.json`。独立验证未重新计算bootstrap CI；区间由冻结分析器生成，执行前已通过49项分析测试及独立代码审查。本轮核对不修复旧实验全局server日志缺口。
3. 样本为既有IO cohort的固定320人，两目标域×四CF层各40；不是新的独立确认集。每条件重复两次先在用户内平均，再按原IO840的八格构成标准化。after的真实JSON顺序为`candidates,source_evidence,target_domain`，before只移动为`source_evidence,candidates,target_domain`。保持50候选、CF、别名、F/M、模型及top10输出规则。来源：冻结PAP、`protocol.json`、`FREEZE.json`及`EXECUTION_FREEZE.json`。
4. 唯一主比较为K=(M_before−F_before)−(M_after−F_after)，HR估计+0.01048 [-0.03403, +0.05612]，即**+1.05 [-3.40, +5.61]个百分点**。95%区间跨0，同时覆盖−2pp和+2pp。两套政策均完成10,000次有效donor-component bootstrap、0空格重抽；主区间非退化。来源：`analysis.json`。
5. common-valid保留317人，K为+0.01436 [-0.02886, +0.05995]，即+1.44 [-2.89, +5.99]个百分点；方向仍未识别，大幅调节亦未排除。来源：`analysis.json → policies.common_valid`。

## 2. 不能声称

- **“位置机制被证实”或“位置没有作用”均不成立。** 主交互区间跨0且较宽，既未确认方向，也未限制到±2pp内；未识别不是严格无效。
- **不能说“把摘要放前面改善推荐”。** M本身置前后的HR和NDCG点估计均下降；正K来自F下降更多，且K本身不确定。
- **不能以绝对位置效应替代摘要特有机制。** F/M的before−after是解释性比较，未经全研究多重性控制；它们不是内部注意力、CF覆盖或信息损失的识别。
- **不能把本320人结果称为独立确认摘要劣势。** 同一已观察cohort被复用；本轮after的M−F在HR与NDCG上的区间也均跨0，不能用原840人的显著区间替换本轮区间。
- **不能说2,560次正式调用就是2,560个独立样本。** 效用单位为320用户、重复先合并；执行可复现不等于因果机制或普遍确定性。
- **不能外推自然检索、CV或统一跨域机制。** 本轮仅IO、正样本注入50候选、目标历史可用的条件排序；自然CF top50覆盖率旧审计为33/840（3.93%），CV未确认普遍劣势。
- 旧24 lost或56例竞争画像按旧输出选择，不能当新确认子群；AI审查也不等于人工事实真值。v2的`STOP_FORMAT_FAILED`仍有效，top20/full50没有重启。

## 3. 实验 A 的八条执行列、四格均值与 K

下表展示四条件各两次fresh重复（八次执行列）及用户内合并值；所有均值标准化到原IO840构成。两次重复的效用相同不意味着复用缓存，原始调用与物理记录逐条独立核实。

| 条件 | 重复1 HR | 重复2 HR | 用户内合并 HR | 重复1 NDCG | 重复2 NDCG | 用户内合并 NDCG |
|---|---:|---:|---:|---:|---:|---:|
| F_after | 0.39592 | 0.39592 | 0.39592 | 0.24238 | 0.24238 | 0.24238 |
| M_after | 0.38235 | 0.38235 | 0.38235 | 0.23281 | 0.23281 | 0.23281 |
| F_before | 0.35039 | 0.35039 | 0.35039 | 0.20566 | 0.20566 | 0.20566 |
| M_before | 0.34729 | 0.34729 | 0.34729 | 0.20231 | 0.20231 | 0.20231 |


| 对比 | HR@10 估计 [95% CI] | NDCG@10 估计 [95% CI] |
|---|---:|---:|
| **K（HR 为唯一主比较）** | +0.01048 [-0.03403, +0.05612] | +0.00621 [-0.02966, +0.04263] |
| M−F，after | -0.01357 [-0.03212, +0.00541] | -0.00956 [-0.02231, +0.00066] |
| M−F，before | -0.00310 [-0.04144, +0.03504] | -0.00335 [-0.03461, +0.02732] |
| M：before−after | -0.03506 [-0.06762, -0.00321] | -0.03051 [-0.05804, -0.00347] |
| F：before−after | -0.04554 [-0.07490, -0.01863] | -0.03672 [-0.06240, -0.01185] |


HR_K是唯一主比较，NDCG_K及所有分解为解释性。主HR精确点估计为11/1050；边界判定用精确分数而不是表格四舍五入值。两位置内M−F从−1.36pp变为−0.31pp；与此同时，M的HR下降3.51pp、F下降4.55pp。因此差距点估计缩小来自F下降更多，**此次置前没有观察到摘要的绝对收益**。这两项绝对HR变化的解释性95%区间分别为[−6.76,−0.32]pp和[−7.49,−1.86]pp，不能据此将不确定的K改判为已识别。

完整均值区间与全部对比见`means.csv`、`effects.csv`。未加权平衡样本K为+0.028125，仅为描述；它改变目标混合，不代替按840构成标准化的+0.010476主结果。

## 4. repeat / invalid / strict-zero / common-valid

| 条件 | 有效/640 | 无效 | 有序一致/320 | 门槛 |
|---|---:|---:|---:|---|
| F_after | 638 | 2 | 319 | PASS |
| M_after | 640 | 0 | 320 | PASS |
| F_before | 640 | 0 | 320 | PASS |
| M_before | 634 | 6 | 317 | PASS |


正式门槛要求每臂有效≥628/640且有序一致≥304/320，全部通过。门槛口径为**1,276/1,280（99.69%）**；4对含无效输出按失败计。两次都有效的配对为**1,276/1,276有序完全一致**，没有有效配对的仅顺序或成员分歧。8条无效集中在3个用户，包含1对F_after和3对M_before；一个用户涉及两臂。两重复HR/NDCG效用均一致。

strict-zero对已执行且核实的无效生成计零效用，rank保持NA；不把CF fallback当reader排序。有效输出中target缺席仅知rank>10，不补为第11名。没有缺失或未执行请求被填零。

common-valid要求用户八条全部有效，保留317/320人（剔除0.94%）；其八格如下，均非空。

| 目标域 | CF层 | 保留/原40人 |
|---|---|---:|
| Industrial_and_Scientific | 1-5 | 40/40 |
| Industrial_and_Scientific | 6-10 | 40/40 |
| Industrial_and_Scientific | 11-20 | 40/40 |
| Industrial_and_Scientific | 21-50 | 39/40 |
| Office_Products | 1-5 | 40/40 |
| Office_Products | 6-10 | 38/40 |
| Office_Products | 11-20 | 40/40 |
| Office_Products | 21-50 | 40/40 |


common-valid K_HR=+0.01436 [-0.02886, +0.05995]；K_NDCG=+0.00749 [-0.02773, +0.04378]。结论仍为未识别。它是在处理后完整有效子集上的敏感性分析，不能替代原主估计量。组件数strict-zero为265（I&S130、Office135），common-valid为263（129、134），保留原donor组件定义；均按固定八格权重归一。来源：`analysis.json`、`repeat_disagreement.csv`。

## 5. 分层与 target 竞争画像

以下是预先指定分层的描述性K点估计，**无分层CI、不据此选择新主结论或补样**。domain/CF结果保留预定总体权重；domain×CF格内为该格均值。CF_hit与CF_bucket仅为同一固定分层的汇总。

| 固定分层 | 取值 | 人数 | K_HR 点估计 |
|---|---|---:|---:|
| domain | Industrial_and_Scientific | 160 | +0.03798 |
| domain | Office_Products | 160 | -0.01096 |
| CF_bucket | 1-5 | 80 | -0.02857 |
| CF_bucket | 6-10 | 80 | +0.02955 |
| CF_bucket | 11-20 | 80 | +0.07128 |
| CF_bucket | 21-50 | 80 | +0.01113 |
| domain_CF | Industrial_and_Scientific / 1-5 | 40 | +0.10000 |
| domain_CF | Industrial_and_Scientific / 6-10 | 40 | +0.12500 |
| domain_CF | Industrial_and_Scientific / 11-20 | 40 | -0.07500 |
| domain_CF | Industrial_and_Scientific / 21-50 | 40 | +0.02500 |
| domain_CF | Office_Products / 1-5 | 40 | -0.10000 |
| domain_CF | Office_Products / 6-10 | 40 | -0.07500 |
| domain_CF | Office_Products / 11-20 | 40 | +0.22500 |
| domain_CF | Office_Products / 21-50 | 40 | +0.00000 |
| CF_hit | hit | 160 | -0.01288 |
| CF_hit | miss | 160 | +0.02529 |


命中转移按重复分别列出；同用户的两次不能当两位独立用户。整数人数来自平衡320人，最后一列按840构成标准化，因此新增=丢失也不保证加权差为0。

| 比较（左−右） | 重复1 新增/丢失 | 重复2 新增/丢失 | 总体标准化 HR 差 |
|---|---:|---:|---:|
| M_after−F_after | 6/15 | 6/15 | -0.01357 |
| M_before−F_before | 24/24 | 24/24 | -0.00310 |
| M_before−M_after | 14/23 | 14/23 | -0.03506 |
| F_before−F_after | 7/25 | 7/25 | -0.04554 |


旧竞争画像仅登记覆盖：56例=24 lost+8 gained+24 unchanged，本320人覆盖31例（15 lost、5 gained、11 unchanged）。旧lost互斥路径覆盖strong_CF_supported 2/7、boundary_CF_supported 5/8、rescue_failure 8/9；非互斥boundary_swap覆盖13/17，其中包含rescue。旧164条pair行来自43用户，其中本轮覆盖88行/23用户，不能按164个独立用户理解。来源：`legacy_competition_coverage.json/.csv`与v2 `target_competition_by_user.csv`。

这些数字只说明旧案例在当前固定样本中的覆盖，不是位置介入后路径被确认，也不是新mediator。没有在新结果上搜索品牌、类别或新的机制子群；不以旧lost补样。

## 6. K 的解释：位置调节、未识别、精度不足

**执行可信；主交互方向未识别；实质幅度未排除。** K的95%区间[−0.03403,+0.05612]宽约9.01pp，同时允许至少2pp的正向或反向调节，不满足等价或“大幅作用已排除”的条件。区间非退化，问题是当前样本下交互精度不足，不是实现或重复输出不稳定。

可观察的有限结论是：解释性比较中，将evidence置前伴随F/M整体HR下降；但该位置操作是否改变summary相对facts的差异尚无可靠方向证据。不能从绝对下降进一步推出注意力、CF锚定或信息损失的中介链。四格值、K、无效输出敏感性共同支持保留这一边界，而非证明统一劣势机制。

## 7. 是否进入 B，以及 B 的预注册条件

**当前决定STOP，不运行B1/B2/B3。** A已达到全部授权上限，按照冻结方案完成分析后停止；不追样本、换阈值或提示词。K跨0且两侧实质幅度都未排除，不能把B1写成“位置被排除后证明剩余真机制”的顺序检验。

如果将来单独授权，B1可作为新的表示策略问题：source-only确定性抽取E，与同场fresh M比较HR，固定320人、相同top10任务；各320次共640 reader，0writer/encoder。执行前需独立冻结token预算匹配、字段选取、不可构造规则、实质界值、质量门槛和唯一主比较。E胜出只支持该抽取策略，不纯粹识别信息损失；E不胜出也不排除信息损失。

B2要求已支持的位置交互作为动机，本轮未提供该证据；不启动。B3不因某个次要负差启动。S/G改变内容、指代或个性化，不自动视为纯格式控制。本轮未准备任何B请求。最稳妥的当前交付是boundary/measurement audit；继续研究只能作为另一个有边界的问题，而非为获得正向机制结果而循环调试。

## 8. 论文修订含义

建议新增下面一段结果表述，替换任何“置前挽救摘要”“已排除位置主因”或“定位到统一机制”的表述：

> 在固定320名既有IO用户上，我们仅改变源域evidence相对候选的位置，四条件各执行两次fresh top10排序。位置×表示交互的标准化HR@10为+0.01048（95% CI [−0.03403,+0.05612]），common-valid敏感性结论一致。解释性分解显示，置前时facts和summary的绝对HR均下降，正交互点估计来自facts下降更多，而非summary改善。当前区间不能确认交互方向，也不能排除±0.02的实质调节，因此本实验没有识别摘要劣势的位置解释。

对应英文可写：

> On a fixed sample of 320 previously observed IO users, we varied only the position of source evidence and obtained two fresh top-10 rankings per condition. The standardized position-by-representation interaction in HR@10 was +0.01048 (95% CI [−0.03403, +0.05612]); the common-valid analysis remained inconclusive. Exploratory decomposition showed lower absolute HR for both facts and summaries when evidence was placed before candidates. Thus, the positive interaction estimate reflects a larger decline for facts rather than an improvement for summaries. The interval neither identifies the interaction direction nor excludes effects of at least two percentage points in either direction.

贡献仍定位为可审计的条件性收益/劣势与测量边界：本轮补充一个冻结的、执行可核实的单因素干预，同时报告未解决的精度。不能把无法确认机制包装成已证明的负机制。保留正样本注入、条件排序、短源域metadata、目标历史可用、既有cohort复用、CV未确认、无人工事实真值、旧全局日志缺口等限制。本轮只写报告与修订建议，未修改论文正文或旧冻结实验。

## 9. 一句话回答

实验A完整且可复核，但位置交互K=+1.05pp（95% CI [−3.40,+5.61]pp）仍未识别，正点估计来自facts下降更多，因此保留条件性审计论点、停止自动机制分支，既不宣布位置无效，也不宣布摘要机制已被证明。

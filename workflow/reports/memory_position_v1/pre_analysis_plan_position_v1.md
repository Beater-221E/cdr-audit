# top10 evidence 位置实验：执行前预分析方案 v1

状态：PREPARED_NOT_AUTHORIZED / NOT_RUN。2026-11-15（America/Los_Angeles）制定。当前新增 reader/writer/encoder 调用均为 0。此前 376 次授权已用于 v2，不覆盖本实验。这里冻结一个新的、复用已观察 IO cohort 的探索性干预，不是新确认集，不追溯改变原主比较 J 或既有 candidate-order K。

## 1. 研究问题、预测与可证伪范围

问题是：在同一 top10 任务中，将源域 evidence 从候选之后移到之前，是否改变 summary 相对 facts 的 HR@10 差异？

唯一主比较为 K_position_HR10 = (M_before − F_before) − (M_after − F_after)。正向预测是 before 使 M−F 相对提高；若 CI 完全低于 0，正向预测受反证；若 CI 严格位于 (−0.02,+0.02) 且非退化，只限制该干预的大幅调节。CI 跨 0 而仍覆盖实质效应则未识别，不是位置无效。

位置是可操作的输入因素，不是已识别的内部 mediator。即使 K 为正，也不证明注意力、CF 覆盖或信息损失机制，更不证明解释了所有原始摘要劣势。必须同时报告四格均值、M_before−M_after、F_before−F_after 和两个位置内 M−F，避免把 F 恶化误写为 M 改善。

v2 技术/重复审计产生 376 次调用：同 prompt top10 有序重复一致 120/120；top10 与新 top20 前缀一致 49/120，低于 114/120。故 v2 STOP_FORMAT_FAILED 保留，不重新运行 top20/full50。本实验使用新的版本与新的 top10 请求；不是继续已失败的 top20 gate。

## 2. 对附件中不一致处的明确修订

| 项目 | 冻结处理 |
|---|---|
| 附件 after 写 target_domain,candidates,source_evidence | 实际旧请求是 candidates,source_evidence,target_domain；保留真实 after，不顺便移动 target_domain。 |
| before 的目标域字段位置 | before 仅为 source_evidence,candidates,target_domain；其余字段的相对顺序与值保持。 |
| “8 个 prompt/格子” | 四个处理条件，各 fresh 重复两次；八次输出不是八种处理，也不是八个独立样本。 |
| “8 格 × 2 次”技术检查 | 正式样本外固定 8 人，各只接受一个条件的两次重复，共 16 次；覆盖 domain×arm，不估计技术样本处理效应。 |
| 沿用 fallback 与 strict-zero | 既有摘要实际文本（包括既有 writer fallback）保持；新 reader 原始无效输出不修补，主效用 strict-zero，CF 回退不得进入 reader ranking 或重复率。 |
| 未给出 invalid 数值、沿用小 pilot gate | 本版本在新结果前明确设置下述每臂质量阈值，不宣称原 v2 已规定这些 320 人门槛。 |
| K 跨零就进入 B1、或只有明确信号才能进入 B | A 完成或失败均先停止。B 只是有条件的后续提案，任何分支需要另立方案和授权。 |
| “top10重复稳定、K为空，所以位置不是主因” | 必须区分 CI 宽与限制实质幅度；不能由不显著推断主因已排除。 |

## 3. 固定样本、输入与条件

原 IO frame 为 840 人，target domain 为 Industrial_and_Scientific（368）和 Office_Products（472）。原八格人数如下，不根据新输出修改：

| target domain | CF 1–5 | 6–10 | 11–20 | 21–50 |
|---|---:|---:|---:|---:|
| Industrial_and_Scientific | 85 | 46 | 62 | 175 |
| Office_Products | 153 | 42 | 59 | 218 |

逐字节复用 v2 的 320 人 sample_manifest.csv：每域×CF 四层各 40 人，每域 160。不得扩大、缩小、替换样本或以旧 LM 结果挑人。该名单包含 v2 pilot96/format60，旧结果已知；所有本实验请求仍必须新鲜执行，旧响应不作为重复或对照观测。

四条件为 F_after、M_after、F_before、M_before，每条件重复两次，共 320×4×2=2,560 次 reader。两重复先在用户内取效用平均。每人仍为 50 个固定候选，CF 顺序、分数、排名、别名和文本不变；目标真值不进入模型消息。F/M 都是既有冻结输入，不新增 writer 或 encoder。

after 整个 payload 与对应原 LF/LM request_payload 完全相同。before 只移动 user JSON 顶层 source_evidence 字段；保留 compact 序列化、其余键的原顺序、候选数组与嵌套键序。system prompt 仍要求十项，model=Qwen2.5-7B-Instruct，temperature=0，max_tokens=256，其他参数沿用原值。不得 sort_keys 使 before 被还原或改变其他键序。准备器证明反向移动后恢复 after 的原字节串。

技术用户从 320 人外的原 IO frame 按每个 domain×CF 格选 1 人。排序键为 SHA256(memory_position_v1_20261115|technical|domain|bucket|user_id)，取最小值，禁止结果筛选。四 bucket 依次映射 F_after、M_after、F_before、M_before；每人同 arm fresh 两次，共 16。技术数据不纳入正式统计；条件与 CF bucket 的技术映射不用于效果比较。

## 4. 执行、预算与门槛

总上限为 2,576 次 reader（16 technical + 2,560 formal），0 writer、0 encoder、0 自动重试。未获本阶段明确授权前只准备文件。获授权后先只读检查 GPU/进程与归属，复用身份一致的项目服务；不得停止未知归属服务。沿用 v2 核实的模型、tokenizer/chat-template 和 runtime identity，并在执行前重新核验；不默换模型。

technical 先于 formal。每个阶段内按 SHA256(memory_position_v1_20261115|schedule|stage|user_id|arm|repeat) 排序交错派发，不按结果重排；记录实际 worker/server 分配。两个核实服务各一个在途请求，每次无会话历史。保存 request/response、payload hash、usage、finish_reason、完整身份、时间及物理日志 receipt；发送前建立独占调用标记和运行锁，无法确认是否执行过的请求不自动重发。

合法输出为恰好一个仅含 ranking 的 JSON 对象，十个互异且属于候选池的字符串别名，HTTP 成功、finish_reason=stop，且没有传输或身份问题。无效输出不靠 parser 放宽、追加 token 或 CF ranking 修复。

| 检查 | 冻结门槛 | 失败处理 |
|---|---|---|
| technical 有效性 | 16/16 有效、身份/usage/物理记录一致 | 立即停止；不启动 formal |
| technical 同 prompt 重复 | 8/8 对精确有序一致 | 停止；不换用户或 prompt |
| formal 有效性 | 每臂 640 请求至少 628 有效（无效最多 12） | 同臂第 13 条无效时门槛无法恢复，停止派发 |
| formal 重复一致性 | 每臂 320 对至少 304 对精确有序一致；总体至少 1,216/1,280 | 同臂第 17 对失败时停止派发；无效输出所在配对算失败 |
| 模型/manifest/输入/日志不一致或执行状态不明 | 0 项未解决异常 | 停止并保留证据，不重试 |

每臂有效率 ≥98% 向上取整为 628/640，四臂最多 48 条无效；没有额外的隐含重试预算。重复率阈值为新冻结的 95% 操作标准，各臂限制防止总体掩盖某臂异常；它不是统计等价检验。门槛失败时允许已在途至多两条完成并记入实际数量，绝不突破总调用上限。

未调用/缺失/执行状态不明不等于无效生成，不填零。若提前停止导致 formal 不完整，主 K 与正式 CI 为 NOT_ESTIMABLE，报告实际分母和停止原因。若所有 2,560 条完整且身份/日志核实、但最后批次质量 gate 失败，保留 strict-zero 结果并标 execution compromised，不作为干净的位置机制证据。任何 B 均不自动运行。

## 5. 主估计量、bootstrap 与精度

每用户每条件两次先取平均 y_i,t,p。k_i=(y_i,M,b−y_i,F,b)−(y_i,M,a−y_i,F,a)。主点估计：

K = Σ_h (N_h/840) × (Σ_i∈h k_i / 40)。

这等价于用户权重 N_h/40；不能直接平均 320 人，不能将两个域各赋一半权重。用户是效用单位，重复不是新增用户。

组件沿用完整 IO840 donor 图的原 component ID，再保留所抽中的成员，不从 320 人诱导子图重新连通。准备时核对全 frame/子样本的组件数、大小、跨 bucket/跨 domain 情况，并与原 reader 中的 ID 核对。组件跨 bucket 不能被拆开。若发现组件跨 target domain，本版本停止准备，不能静默改变域分层假设。

CI 为目标域分层、donor-component 整块 bootstrap 10,000 个有效 draws，seed=20261111，95% percentile CI（2.5%/97.5%，linear quantile）。每域按组件 ID 字典序，从包含入选用户的组件有放回抽取原组件数；同组件的所有保留用户共享重采样次数 m_c。

每个 draw 在八格内归一，再按固定 N_h/840 汇总：
K* = Σ_h (N_h/840) × [Σ_i∈h m_c(i) k_i / Σ_i∈h m_c(i)]。

这是对旧 v2 草案“仅域内权重归一”的执行前明确修订；点估计相同，此处固定设计的八格总体构成，避免 bootstrap 偶然格占比改变目标混合。使用同一批 draws 计算所有四格均值、HR/NDCG 对比及分解。此区间不是精确有限总体抽样区间，也不控制整个既有研究历史的选择。

空格 draw 记录并重抽；最多 100,000 次尝试收集 10,000 个有效 draws，收集完成或达到尝试上限后，空格失败比例若超过 1% 或无法收齐则停止 CI 推断、报告精度问题，不更改重采样方案。strict-zero 和 common-valid 各以同一固定 seed、明确排序独立生成各自 draws，不对两套 CI 的差异作联合检验。

若用户级 K 没有变异、所有有效 bootstrap draws 数值相同（极差≤1e−12），或 95% CI 宽度≤1e−12，如实输出数值但标记 DEGENERATE_PRECISION_UNRESOLVED；不得以退化区间声称总体等价或确认机制，不事后改估计器寻找结论。

HR 实质幅度为 0.02（2pp），不使用 NDCG 的 0.01 代替。固定 320 人不保证能区分 2pp 交互；旧 gap 精度不等于新 K 的功效。区间宽时停止，不按结果扩样或挑 bucket。

## 6. 无效输出、敏感性与次要报告

strict-zero 主分析：仅对已执行、可核实的无效生成将 HR/NDCG 记 0；rank 为 NA，无 reader ranking。有效十项中未出现 target 时 HR/NDCG=0、rank=NA，记右删失 >10，不能插值为 11。任何 CF fallback 不进入本阶段主效用、排名或重复一致率。

common-valid 只保留同一用户四条件×两次全部有效的用户。每格按剩余有效用户均值再以原 N_h/840 标准化，并保留原 component ID；报告八格保留人数与剔除率。任何格为空，该八格标准化敏感性为不可计算，不静默丢格或重分配总体权重。这是对处理后完整有效子集的标准化敏感性，不代替原目标估计量。

正式报告四条件的两次各自均值（八条执行列）及合并重复后的四格均值，K_HR10 唯一 primary。K_NDCG、两个位置的 M−F、每表示 before−after、未加权平衡样本、分域/CF层结果、命中新增/丢失与重复分歧均为 explanatory。对重复命中转移分别报 repeat1/repeat2；可再用户内平均，不把两次当独立人。次要 CI 不作全研究多重性控制或新机制检验。

复用 v2 的56例竞争画像只作旧案例描述及与本320的覆盖登记，不按新结果选出“有效机制子群”。不对新数据搜索阈值、模型、分层或 mediator。

## 7. 结果解释与 B 分支

先报告三个独立维度：执行是否可信、方向（CI 是否排除 0）、幅度（是否排除 ±0.02）。方向与幅度可能同时成立，例如小而确定的正交互；不得用互斥标签隐藏这一点。全部门槛以未四舍五入的数值判断。区间恰好触及 0 不算排除 0，触及 ±0.02 不算排除该幅度。

| A 结果 | 允许解释 | 后续决定 |
|---|---|---|
| 门槛失败/未完整/身份未核实/退化精度 | 操作或测量不足，不能作干净的位置推断 | 停止，保留 measurement audit |
| CI 完全在 0 以上 | 正向位置调节；下界>0.02支持严格超过2pp | 可提出 B2，仍另立方案与授权 |
| CI 完全在 0 以下 | 反向交互；分解四均值，不等同 before 普遍更差 | 核查后报告，默认停止，不自动 B3 扩展 |
| CI 位于 (−0.02,+0.02) 且非退化 | 限制本操作的2pp及以上交互 | B1只能是独立内容问题，不能视为位置被证伪后剩余的真机制 |
| CI 跨 0 且仍覆盖实质效应 | 当前精度下未识别 | 默认停止；可另行提出探索性B1，不自动运行 |

B1候选为同 top10 下 fresh E_after 与 fresh M_after，各320次，共640次reader、0writer/encoder；不同时声称M“已有复用”与640新调用。唯一候选 primary E−M 的 HR@10，CI与实质阈值须另立方案。E由F整字段确定性抽取，只用source，不看target/candidates，使用实际reader tokenizer满足token(E)≤token(M)；预算匹配不等于长度完全相等或信息保真。需冻结字段选择、空抽取和不可构造规则。E优于M只支持表示策略，E不优于M也不能排除信息损失。

B2候选为 fresh M/E × before/after ×320，单次各格共1,280reader；唯一候选 primary (E−M)_before−(E−M)_after。重复次数、预算与操纵检查须另立协议；不得把A缓存伪装为fresh同会话对照。

S/G暂不成为自动分支。S改变句序且可能无操作或改变指代；G改变语义与个性化，不能视为纯格式。S≈G≈M不证明profile机制。若以后研究，先核对操纵，再选一个主对比与fresh M控制；S/G/M三臂各320单次即960次，而不是两臂640却无同场M。若要两个共同primary，须另定多重比较与等价界值。

本轮不实现、不准备、不授权任何B请求。最终decision必须报告K的方向与幅度判定以及是否仅提出某B候选；“提案”不等于“执行”。

## 8. 审计与交付

所有新文件限 runs/memory_position_v1/ 与 reports/memory_position_v1/。冻结旧五个实验目录；不改论文文件。PAP、protocol、样本、exact payloads、评估标签和准备代码在 FREEZE.json 登记。准备冻结不等于执行授权；获授权后另外记录执行器/分析器版本与资源/模型预检，不改既有请求或本方案。

规范位置：PAP及未来分析报告在reports；protocol、FREEZE、prepared_requests.json、evaluation_labels.json和未来reader原始记录在runs。analysis/means/effects/per_user/repeat等尚无观测，明确NOT_RUN或仅列名，不编造效果。读取范围和未读内容在input inventory登记，不把目录存在当成全目录核查。

保留限制：同一已观察cohort，短正向源历史，目标域历史可用，50个正样本注入候选、条件排序而非自然retrieval；CV未确认普遍劣势，无人工事实真值，历史全局server日志缺口未修复。新位置结果不扩张到这些范围之外。

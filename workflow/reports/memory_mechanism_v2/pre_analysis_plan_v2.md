# v2 预分析方案：内容保持的 evidence 位置干预

新附件增补：本轮已完成固定56例的target-competition coding，分析定义与原始版本分别见`competition_analysis_plan.json`及`amendments/competition_coding_2026-11-15/`。该描述性增补不改变这里的样本、gate或primary，不因观察到5/24的M代理新优势重新选人。新附件提出的M/M2/E/S/G混合方差判据不用于机制判定；若后续改成等义改写研究，必须另写命题保持验证与单一估计对象。

状态：**NOT_RUN；方案待审阅；不申请或执行新调用。** v1 STOP、冻结协议和数据保持原状。

## 队列与 estimand

原 IO frame 为 840 人。main 固定 320 人，每个 target domain × CF bucket 各 40；八格为两域 × 1–5/6–10/11–20/21–50。pilot96 嵌套 main、每格 12；format60 嵌套 pilot、每格 7/8，合计每域 30、每 bucket 15。CF 6–10 全体仅 88 人，因此不能改成 360 人平衡主样本或与 pilot 分离的平衡队列。所有嵌套关系须披露。

main/pilot/format 已按冻结格与稳定 hash 取样，见 `sample_manifest.csv`、`sampling_capacity.csv` 和 `offline_specification.json`；不按未来 outcome 替换。technical4 从 main 外的 520 人中按原 `source_text` 字符长度排序，长度相同用固定 hash 打破平局，等分四段后各取中位序号案例，见 `technical_sample_manifest.csv`。旧 outcome 只用于另列的描述性案例 eligibility，不用于 primary 样本选择。

冻结后核对：main320 包含旧 lost15/gained5；pilot96 包含旧 lost5/gained2；format60 包含旧 lost2/gained0。名单不为增加 discordance 而修改。pilot 不是 24 个旧丢失案例的全覆盖复查，也不具备独立机制确认精度。旧结果已知，此方案仅可称在新调用之前冻结的探索性后续设计，不能追溯地把 IO 原结果改为新的预注册确认。

唯一 primary 为 K_HR10=(M_before−F_before)−(M_after−F_after)。四个条件各两次新调用，先在用户内对每条件两次效用取均值。HR@10 实质阈值为 0.02，95% CI；不能套用 NDCG 的 0.01。

## 干预与执行

统一使用通过格式 gate 的 top20，HR@10/NDCG@10 取新列表前十。after JSON 键序沿用 candidates,source_evidence,target_domain；before 只移动 source_evidence 为 source_evidence,candidates,target_domain。其余字段与值、候选顺序、CF score/rank、别名、模型/后端、temperature、输出限制均固定。

320×F/M×before/after×2=2,560 次 reader，0 writer。四个 prompt 的两次必须全部新鲜，在同一受控服务会话交错：每次请求用 `SHA256(memory_mechanism_v2_20261115|schedule|stage|user_id|arm|repeat)` 排序后派发；并发完成顺序另记，不按结果重排。不使用历史、technical 或 pilot 缓存充当重复。不暴露 target 真值、旧 outcome 或分组。每次清空上下文，不带先前输出；记录 request/response、prompt hash、模型和服务版本、时间与有效性。固定 Qwen2.5-7B-Instruct、temperature=0、max_tokens=256、原始候选与系统说明（仅 ten→twenty），reader/后端/tokenizer revision 在执行前作身份核对并记录；不能以另一模型默默替代。

## 加权统计

每人固定权重 w=N_domain,bucket/40，估计原 IO840 构成；同时报告未加权平衡样本及分域结果，明确 estimand 不同。权重不依输出优化。

沿用 donor-component、目标域分层 bootstrap，10,000 次、seed=20261111、95% CI。component 即使横跨 CF bucket 也整体保留，不拆成 bucket 内独立单位。每次复制保留固定权重，域内重新归一，域间按原 N_domain/840 合并。用户是效用单位，两次重复不是两个样本。若实际 component/域结构与既有实现不兼容，报告并停止，不静默改单位。

## 无效输出

主分析 strict-zero：无效输出的 HR/NDCG 为 0，rank 为 NA；不得以 CF fallback 代替 reader 观测。有效 top20 未出现 target 也不插值精确 rank，保留 NA 与右删失标志。

paired-common-valid 敏感性只保留四条件两次全部有效的用户，使用原固定权重重归一，报告排除人数和格分布。这是条件性敏感性，不能只挑每条件有利的一次有效输出。

## 次要分析与解释

K_NDCG、各位置 M−F、每表示 before−after、四个均值、命中转移及同 prompt 两次一致性均为 explanatory。报告分域/CF 层，但不据显著性挑子群。E、M2、S、G 不进入主研究合并 SD，M2 不是等义改写。

N=320 不保证未知 K 的功效。旧 HR gap 的精度情景须明确不能代替 K 功效。CI 包含实质正负效应时为 unresolved，停止而非追样本。CI 完全位于 [−0.02,+0.02] 时只排除该干预的预设大幅调节；跨零不是等价。K 为正也必须分解 M/F 各自变化，不能自动认为 summary 改善或机制成立。

`precision_context.json` 用旧 HR gap、八格各40的独立抽样近似得到95%半宽约0.01911；未计 donor dependence、未用有限总体修正。这不是 K 的功效估计或保证。即便假设独立同分布，要使 N320 的 K 区间半宽约0.02，其用户级 SD 需约≤0.1825；真实 SD 未知，不能宣称足以检测2个百分点交互。该数值只说明固定预算的分辨率风险。

单一 primary 的解释：95% CI 下界>0 支持该位置干预的正向相对调节，下界>0.02才支持至少预设幅度；上界<0为反向调节；整个CI在[−0.02,+0.02]内限制大幅调节；其他情况保留不确定性。任一种结果都不单独证明内容机制或 boundary instability。原论文主比较J不被本轮K替换。

## 阶段、预算与授权

| 阶段 | reader | 累计 | 约束 |
|---|---:|---:|---|
| technical4：F/M×10/20 | 16 | 16 | 未授权，NOT_RUN |
| A：format60，每人 F10a/F10b/F20/M10a/M10b/M20 | 360 | 376 | 第一批如获授权的最高总额 376 |
| B：其余36人的F20/M20 + 全96人的E20 | 168 | 544 | gate 通过并另行授权后执行 |
| main：320×4×2 | 2,560 | 3,104 | 独立授权，全部新鲜调用 |

全 pilot 为 528 formal +16 technical=544。全部 writer 为 0。3,104 是完整提案预算，不是当前授权或运行量。gate 失败不自动改 full50、prompt、预算或样本；新设计需另建版本并保留失败记录。当前技术结果、gate、E 效果、main 效应均 NOT_RUN；人工事实核查未完成。

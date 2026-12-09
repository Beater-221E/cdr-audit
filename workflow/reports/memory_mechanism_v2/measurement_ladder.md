# v2 测量阶梯

状态：**NOT_RUN / DESIGN_ONLY**。本方案不改变 v1 STOP，不启动新模型调用，也没有完成人工事实核查。

## 已有测量

原输出只有 top10。target 未出现时只能确定 rank>10；其精确 rank 为 NA，不能填成 11、20 或 50。新增 top20 是新的输出任务，不能恢复旧 top10 的隐藏真实排名。CF 分数 margin 可以离线计算；rank 距离不是 reader score margin。不得向 reader 暴露 target 身份后请求专门评分。

lost 固定为 LF 命中 top10、LM 未命中，共 24 人。互斥主分类可用原 CF 状态：CF-hit 后丢失 15 人；被 facts 从 CF-miss 救回后丢失 9 人。风险分母分别为 314 和 18，属于条件性描述而非原因。7/17/9 等其他标签先报告交叉组合，不直接当作互斥分区，也不能人为规定优先级来制造机制类别。

CF 分层为 1–5、6–10、11–20、21–50。CF-miss@10=11–50，不能再与 11–20 并列为互斥层。unchanged 案例 control 的 eligibility 是原 NDCG 不变的 750 人，不是 hit-state 不变的 808 人；domain/CF/source count 匹配仅用于描述性案例，不进入 primary 抽样。

## 层级与允许的解释

| Level | 测量 | 能回答 | 局限 |
|---|---|---|---|
| L0 | 既有 top10 hit 与入选 rank | 是否进入十项、共同命中时如何重排 | 未入选 rank 为 NA；不再据此继续全局 mediator 拟合 |
| L1 | 新 top20 target rank / hit@20 | 新输出任务中是 11–15、16–20，还是 >20 | top20 改变任务；不是旧 top10 隐藏排名；>20 仍右删失 |
| L2 | rank 到 cutoff 的有向距离；另列既有 CF/encoder score margin | 新列表中离 cutoff 有几个名次；代理模型的分数差 | `10.5-rank` 只是序数距离，不能称 reader utility margin；缺失 rank 不计算 |
| L3 | 同 prompt 重复 + 内容保持的单一呈现干预 | 执行重复性与指定呈现敏感性是否不同 | 当前改为位置敏感性；没有有效等义改写样本，不能称 paraphrase variance |
| L4 | 经验证的单一属性修复/消融 | 被操纵属性能否改变效用 | 必须先定义并验证属性；当前没有选定 mediator 或启动 L4 |
| L5 | 新队列、固定方案确认 | 结果能否在未使用用户中复现 | 320 人与 pilot 均复用 IO；不是独立队列确认 |

| 层级 | 可测对象 | 可以声称 | 不能声称 |
|---|---|---|---|
| 现有缓存 | 命中转移、共同命中排名、换入/换出候选 | 可见输出在哪里丢失 | 单一换入商品因果性挤掉 target；隐藏 rank |
| 格式 pilot | top10 重复、top20 前缀、合法性与截断 | 操作兼容性 | 严格等价；恢复旧完整排名 |
| E 策略 | source-only、预算受限抽取 | 某个抽取策略的效果 | 纯信息损失、抽象程度机制 |
| 位置主研究 | F/M × evidence 前/后 | 指定呈现干预的调节 | paraphrase variance、统一内部机制、已选 mediator |

M2 writer 改变内容、长度和生成过程，不是等义改写；S 句序可能单句无操作，也可能改变指代/限定/时间关系；G 改变语义或个性化。不能把 M/M2/S/G 的 SD 当摘要随机性。同 prompt 重复只测执行重复性；位置干预单独测呈现效应。方差与平均效应单位不同，标准差大于平均差也不证明 boundary 或等价。

## 新任务的删失与效用

有效 top20 的前十用于 HR@10/NDCG@10。有效 top20 未出现 target 时效用为 0、精确 rank 为 NA 并标右删失；无效输出 rank 为 NA。主分析对无效输出 strict-zero，不把 CF fallback 当观察到的 reader 排名。top20 的排名不能冒充旧 top10 任务的潜在排名。

## 唯一呈现干预

after 的原 JSON 键序为 candidates,source_evidence,target_domain；before 仅改为 source_evidence,candidates,target_domain。target_domain 保持末尾，其他字段、候选 CF 顺序、别名、evidence 值及参数不变。不得自动排序键。四个 prompt 各新鲜执行两次；历史/pilot/technical 缓存都不能充当重复。

primary K_HR10=(M_before−F_before)−(M_after−F_after)，实质阈值单独设为 0.02。必须分解四个均值，不能把 F 下降解释成 M 提升。未知 K 功效不能用旧 F/M gap 代替估计。CI 宽就报告 unresolved 并停止；精确接近零也只限制本位置干预，不证明所有机制不存在。

定位数据来源是现有 top10。若以后获得 top20，不用只在两臂都出现 target 的用户的平均 rank 差代表全体差异：该完整案例子集本身依赖输出。主效用使用 HR@10，rank 分布、删失率、11–15/16–20/>20 的频数作为描述性测量；本方案不新增删失回归模型。

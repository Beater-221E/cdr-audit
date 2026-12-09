# 从 target 丢失到更细测量：v2 定位与首阶段测量审计

## 1. 已核实事实

2026-11-15获用户明确授权后，首阶段已完成376次reader：16次技术检查、360次正式格式/重复控制，0 writer、0 encoder。两台已核实服务各完成188次；物理日志与客户端记录一一对应。推理约7分46秒。技术检查通过，正式格式兼容gate失败，状态为**STOP_FORMAT_FAILED**；剩余pilot和main未运行。独立复算1,128个指标单元（877数值、251未定义值）零差异，见`pilot_execution_validation.json`；本阶段对账不能补齐历史全局服务器日志缺口。

IO840、CV372；原IO的LM−LF NDCG=−0.009163，95% CI [−0.015887,−0.002898]，包含−0.01，不能确认至少该幅度劣势。HR差=−0.019048，[−0.033333,−0.005952]。这些是v1已验证结果，本轮未改原主比较J。

原IO共同命中308、gained8、lost24、共同未命中500；共同命中250人rank不变、30改善、28恶化；NDCG不变750、hit-state不变808、top10成员集合不变373，三者不能混用。来源：v1 `decomposition.csv`、`process_table.csv`、`diagnostic_effects.csv`。

修正encoder的IO dense hits为F234、M232；CV无可用F/M向量。原95个AI案例无人工真值。现有代理量没有识别稳定mediator，因此v1 STOP保持不变。

本轮读取并hash登记1,709个实际输入文件，流式解析452,400候选行，核对1,680个原始LF/LM记录，生成56例taxonomy与320/96/60嵌套名单。完整状态以`VALIDATION.json`为准；只声称本轮实际读取范围，不能由此补上原全局服务器日志未独立reconcile的缺口。

## 2. 不能声称

| 不可表述 | 原因 |
|---|---|
| “已经证明边界不稳定” | 新top20未通过与top10的前缀兼容门槛，不能恢复旧隐藏rank；跨边界是指标事件，不是原因。 |
| “top20恢复原来的真实第11名” | top20改变输出任务；它产生新的排名测量。 |
| “方差大于F−M均值差，所以不是内容机制” | 方差与均值单位不同；改为SD也不成立，稳定内容效应与呈现波动可以并存。 |
| “M2/S/G是等义扰动” | writer、句序与泛化同时改变不同属性，不能合成paraphrase variance。 |
| “E优于M就证明信息丢失；所有条件无显著差异就证明profile形式” | E是多属性策略；空结果还受精度与操纵有效性限制。 |
| “M没提目标品牌，所以删除了关键品牌” | 这些丢失例中F同样无词面匹配；相关性与属性语义未核查。 |
| “算法一致56/56就是人工一致率” | 尚无人类语义复核，既有AI标签也不是真值。 |

## 3. 三类损失路径

新附件要求的target-competition编码已追加：164条换入/换出记录与原始LF/LM排名、prepared CF和修正dense分数一致，最大margin误差0。56例、匹配关系与后续抽样不变；这是离线描述性增补，没有新调用。

| 标签 | n | 与其他标签关系 | 可观察特征 |
|---|---:|---|---|
| strong_hit_override | 7 | 与boundary互斥 | LF1–5，CF1–6；平均换入/换出CF12.10/4.79 |
| boundary_swap | 17 | 包含全部9个rescue | LF6–10，CF4–15；平均换入/换出CF8.73/10.29 |
| rescue_failure | 9 | boundary的子集 | CF11–15，LF8–10；平均换入/换出CF8.37/12.24 |
| other lost | 0 | 无剩余 | 无 |

互斥交叉表为强命中且CF支持7、边界且CF支持8、CF未命中而facts救回9。全部24例的F与M均无目标品牌词面匹配（23可判、1U），均无目标类别叶节点词面匹配（13可判、11U）。这不支持依据目标品牌/类别删除而优先选content mediator，也不排除未测量的相关内容变化。

使用风险分母后，CF原命中损失15/314=4.78% [2.56%,7.28%]；被facts救回后损失9/18=50% [27.78%,72.22%]。后者适合先讨论其可重复性，不能把9个选择后的案例用于总体机制确认。详情与24个匹配control见`loss_path_summary.md`和逐用户CSV。

| 互斥lost路径 | 有CF更强换入项 | 有M代理更相似换入项 | 有M新增相对优势换入项 |
|---|---:|---:|---:|
| 强命中、CF支持 | 0/7 | 4/7 | 2/7 |
| 边界、CF支持 | 3/8 | 6/8 | 1/8 |
| facts救回后丢失 | 7/9 | 4/9 | 2/9 |
| 全部lost | 10/24 | 14/24 | 5/24 |

每格是至少有一个该类换入项的用户数，不是唯一挤出者。“M新增优势”指同一候选相对target在M query下cosine占优、在F下未占优；这仍是encoder代理。46个lost换入项中有16个既无更高CF也无更高M代理相似度，只能说这些指标未解释，不能标random。详见`target_competition_report.md`，不由这些选择后计数恢复全局mediator搜索。

## 4. 测量升级（top20/margin）

`measurement_ladder.md`定义L0–L5。优先检验新top20能否提供可解释的更细输出，并与原top10任务作操作兼容性比较；禁止向reader暴露target后索取专门评分。top20之外仍为NA/右删失。`10.5-rank`只叫序数距离；CF/encoder的分数margin与reader效用分开。

固定样本为IO320，domain×CF四层各40；pilot96、format60嵌套。四层是1–5、6–10、11–20、21–50，不用含糊的miss重复覆盖11–20。CF6–10仅88人，不存在每层90–100人的平衡360–400方案。

## 5. pilot 结果

**首阶段完成，格式兼容gate失败。** 技术16条全部有效；正式360条中359条有效。唯一无效输出为M20返回18项，finish_reason为stop，输出94 tokens，非256-token预算截断。无重试、无CF回退。见`pilot_execution_report.md`及376行`pilot_top20_results.csv`。

| 冻结检查 | 实际结果 | 预设要求 | 判定 |
|---|---:|---:|---|
| 技术检查合法且未截断 | 16/16 | 16/16 | PASS |
| 正式F20/M20有效 | 119/120 | ≥118/120 | PASS |
| 同一top10请求重复有序一致 | 120/120 | ≥114/120 | PASS |
| top10a与top20前十有序一致 | 49/120 | ≥114/120 | FAIL |

120对来自60人×F/M，不是120名独立用户。无效输出计入固定分母；不改用集合一致或择优选重复。门槛是操作检查，不是统计等价检验。120/120只描述本批top10重复性；top20未重复，不能推断模型普遍确定。

门槛失败后的描述性分解（非新假设检验）：119对有效比较中，49对完全一致、8对仅变顺序、62对改变成员集合。F有序一致26/60、成员变化29/60；M有序一致23/59、成员变化33/59，另1条无效。不能把所有差异都叫质量下降：F的target新增/丢失命中为2/2，M为2/1；各自有效子集的格式前后HR差为0和+0.01695，NDCG差为+0.01114和+0.00301。两臂分母不同，不据此作交互检验；详见`pilot_prefix_descriptive.json`。

| 新top20任务：F/M共同有效59人 | HR@10 | HR@20 | NDCG@10 |
|---|---:|---:|---:|
| F20 | 0.50847 | 0.77966 | 0.28282 |
| M20 | 0.49153 | 0.79661 | 0.26466 |
| M20−F20 | −0.01695 | +0.01695 | −0.01815 |

以上是新任务、CF分层样本的描述，无CI，不与原840均值直接比较，不确认摘要劣势，也不声称HR@20“消除了”旧HR@10差异。有效F20的target在1–5/6–10/11–15/16–20/>20分别为17/13/9/7/14人；M20为15/14/9/9/12人，另1人无效。>20保留右删失，不赋值21，不当作旧隐藏rank。

原计划B的168次和main的2,560次均NOT_RUN，不自动执行。冻结format60仅含旧lost2/gained0，不能解释全部24例；未重选样本。

## 6. perturbation-response 结果

**NOT_RUN。** `perturbation_response_results.csv`只有列名，没有效应、CI或方差。

主提案改为内容保持的单因素位置干预：F/M × evidence在候选前/后，每prompt新鲜重复两次，320×8=2,560reader、0writer。只移动`source_evidence`键，原after为`candidates,source_evidence,target_domain`，before为`source_evidence,candidates,target_domain`。两次重复区分执行波动；位置对比衡量这一个呈现因素，不能叫paraphrase variance。

唯一primary是K_HR10=(M_before−F_before)−(M_after−F_after)，每格两次先在用户内平均。按N_domain,bucket/40加权到原IO840构成；目标域分层、donor-component整块bootstrap10,000次，seed20261111；95%CI和专门设定的HR阈值0.02。无效输出效用strict-zero，rank NA，另做四格两次全部有效的共同有效敏感性；不让CF回退冒充reader rank。

原HR gap的独立采样精度情景半宽约0.01911，不包含component依赖，也不是未知K的power。320人是固定预算的探索，不承诺能确认2个百分点交互。CI宽则unresolved，不追样本。完整待授权预算544+2,560=3,104reader，不代表已执行或已授权。

## 7. 稳定性 vs 内容 vs 格式 vs 边界

本轮不接受新附件“当前证据最支持M1+M2/M3”的机制排序。top10跨界不能识别不稳定性；简单更高CF竞争解释不覆盖强命中7例；profile形式仍缺有效因果对照。本阶段操纵请求返回数量10→20，max_tokens固定256，观察到前缀不兼容；这不是摘要独有机制，也未证明格式变化对M相对F影响更大。新top20中位置较远不等于content机制，放宽cutoff后的命中变化不能把原效用差称为假象。

| 将来可能结果 | 可支持的表述 | 仍不能支持 |
|---|---|---|
| 同prompt重复有较多分歧 | 当前执行过程不稳定，需查明版本/调度/计算因素 | 语义保持改写导致边界机制 |
| top10与top20前缀明显改变 | 输出任务会影响排序；新旧排名须分开 | top20更接近真实偏好或恢复旧隐藏rank |
| 新任务中丢失项常见11–15，受位置干预跨线 | 该任务中局部、指定呈现敏感的边界转移 | 所有摘要劣势均由边界不稳定造成；内容机制已排除 |
| 位置K为正且CI排除0 | 指定位置干预调节F/M差异，须拆开四均值 | 摘要一定改善；统一内部机制已证明 |
| K的CI完全在±0.02内 | 排除该位置因素的大幅HR调节 | 排除内容/词序/其它呈现机制 |
| K的CI宽或primary unresolved | 当前数据未识别该干预的作用 | 用次要绝对效应替换primary；宣布无机制 |
| E优于M | 该预算抽取策略更有效，可为单属性修复提供线索 | 纯信息丢失因果解释 |
| IO局部下降而CV不确认 | 已测设置的异质性与外推边界 | 普遍跨域摘要劣势 |

即使SD大于平均差，也只如实报告离散度与均值及其区间；不能自动改写成“不是稳定内容效应”。若将来要验证等义改写，必须单独构建并核验命题保持，不能复用Mistral writer当作已验证paraphrase。

## 8. 推荐/停止

**STOP_FORMAT_FAILED：首阶段已完成，机制未识别。** 按冻结规则停止，不自动full50、增预算、调prompt、补样本，不执行B或main。预分析方案及prepared协议保留冻结时NOT_RUN/未授权文字作为历史记录；当前授权和状态见runtime的AUTHORIZATION、STATUS及本报告。人工事实核查仍未完成。

若将来修订，应保持top10任务，将呈现干预与测量任务分开，在新版本冻结估计对象并明确授权。这是建议，不是执行许可；位置仍非已识别mediator。v1全局搜索STOP保持有效。

## 9. 论文修订含义

可以补充：摘要的IO局部劣势由稀疏命中损失主导，17例原处于LF6–10，其中9例是facts救回后丢失；另7例原LF1–5，不能把所有损失视为第10/11位互换。词面目标实体在原事实中也未匹配，不能据此证明摘要删除。本阶段取得了新top20与top10重复响应，但前缀兼容检查失败，旧隐藏rank和丢失原因仍未识别。

新增竞争画像可以补入附录：7个强命中丢失案例无CF更强换入项，而9个救回失败案例中7个有；只有5/24lost存在M相对F新出现的encoder排序方向优势。写作上应使用“观察到不同竞争画像”，而非“证明两个机制”；不对这组结果选择后的计数做总体因果推断。

可用英文段落：

> Of the 24 lost IO hits, 17 were ranked 6–10 under facts and seven were ranked 1–5. All nine losses among CF-miss users were within the former group; these categories therefore overlap. Literal target-brand matches were absent from both facts and summaries in the 23 cases with known brands. These observations locate heterogeneous output transitions but do not identify information deletion or boundary instability. Ranks outside the returned top ten remain unobserved.

可新增测量审计段落：

> In a frozen 60-user format check, repeated top-10 requests produced identical ordered lists in all 120 user-by-evidence pairs. Changing the requested list size from 10 to 20 preserved the first ten positions in only 49/120 pairs, below the prespecified 114/120 compatibility threshold. Of the 119 valid comparisons, 62 changed top-ten membership and eight changed only order. We therefore stopped the planned top-20 follow-up and do not use these new rankings to reconstruct positions omitted by the original task or identify the cause of the summary deficit.

保留条件性实证审计定位，CV未确认同样劣势，正样本注入池不等同自然retrieval。首阶段可列已完成实验，B和main仍为未执行方案；本阶段日志完整不能覆盖历史日志缺口，不写机制论文。

## 10. 一句话回答

本批top10重复响应稳定，但新top20前缀不兼容，故按预设规则停止；这增加了测量审计证据，尚未解释摘要为什么更差，也未证明边界不稳定。

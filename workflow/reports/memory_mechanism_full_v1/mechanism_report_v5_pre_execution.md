# 跨域文字记忆全面机制方案：v5设计与离线准备报告

**状态：DESIGN_ONLY / STAGE1_PREPARED / NOT_RUN。新增reader、writer、encoder调用均为0。** 本报告交付可审阅的方案与请求准备，不包含新模型结果。既有停止决定、冻结实验与论文正文未修改；Stage2–4未授权、未执行。

## 1. 已核实事实

既有队列为IO840、CV372，共1,212人。原IO的LM−LF为NDCG −0.009163，95% CI [−0.015887,−0.002898]；HR −0.019048，[−0.033333,−0.005952]。这是条件性局部劣势，不能确认至少0.01的NDCG损失；CV原顺序结果未确认同一劣势。

IO命中分解为共同命中308、gained8、lost24、共同未命中500。共同命中者250人位次不变、30改善、28恶化。因此750是NDCG不变人数，808是target命中状态不变人数，373是整个top10成员集合不变人数；另467人集合改变。24/8/750不是互斥且穷尽的同一分解。24个lost中LF原rank1–5为7人、6–10为17人；CF原rank1–5、6–10、11–15分别为9、6、9人。

v1没有选出稳定且可操纵的mediator，但不能把own/donor结果概括为全都无差异：修订encoder fusion的**own-summary−donor-summary**为+.01472，解释性95% CI [.00055,.02865]。它不是facts matching，也不等于优于CF。Reader own-facts−donor-facts为+.00016，98.333% CI [−.00552,.00531]；不同路线与表示应分开解释。

v2共376次历史reader（16技术+360正式），top20前缀有序兼容49/120，低于114/120门槛，故STOP_FORMAT_FAILED；120对来自60人×F/M。top20/full50不重开。

v3共2,576次历史reader（16技术+2,560正式），复用固定IO320人，全部质量门槛通过。位置HR交互K=11/1050=+.010476，95% CI [−.034034,+.056115]；正点估计来自facts置前下降更多，summary绝对HR也下降。区间同时允许±2pp实质调节，方向未识别，不进入B。这不是“单因素设计错误”，也不能保证扩大样本会解决识别问题。

证据范围见`evidence_audit.json`：18个实际读取文件及SHA256，0不可读；包括指定报告/表格、论文和四个旧run的protocol。未宣称整目录、全部原始输出或历史服务器日志审计，也未独立重算历史bootstrap区间。

## 2. 不能声称

- 当前已经观察到任何新arm的HR、NDCG、命中转移、机制效应或复制结果。
- E−M纯粹识别信息丢失、S−M纯粹识别连贯性、G−M纯粹识别个性化、M2−M识别paraphrase variance。各干预同时改变多个属性。
- M−N是any-text效应，或M≈N说明内容问题已排除。N−L0仅描述加入这一具体公共文本对照的效果；跨零不表示等价。
- top10外target的精确rank为11，或者跨边界事件本身是上游机制。
- 16个设计行可以识别20参数的完整交互模型，或20行饱和模型不依赖遗漏交互假设。
- 重新调用同一批1,212用户产生独立cohort确认，或者盲于outcomes的评审能消除结果选样偏差。
- 本方案能识别reader内部注意力、预训练污染、自然retrieval或长程记忆效应；没有稳定信号也不能改写为所有机制不存在。

## 3. 机制全景与设计矩阵

| 类别 | 预定覆盖 | 能回答的问题及边界 |
|---|---|---|
| A 内容 | F/M/E及字段保留审计 | 预设抽取策略差异；不纯粹隔离信息损失 |
| B 格式 | 本轮记录文本形式；未来内容核验后的structured/prose对照 | 当前没有独立纯格式臂，不能由S/G空结果替代 |
| C 连贯性 | S−M、句序操纵率 | 特定句序变换；保留无操纵用户的ITT |
| D Generic | G−M | 此公共generic句池相对用户摘要，不代表所有generic profile |
| E Any-text | M−N主比较；N−L0解释性 | 相对此neutral句池的增量和加入效应，不排除内容机制 |
| F Facts | F−N、F−L0解释性 | 当前任务的facts利用；HR与NDCG分别解释 |
| G Paraphrase/writer | IO M2−M解释性 | 两个既有writer版本，非已验证等义改写分布 |
| H Position | Stage1固定after；Stage2 before/after | 特定呈现位置交互；历史v3仍未决 |
| I CF order | Stage2 CF/hash顺序 | 保留显式CF字段的数组顺序干预，非全部CF prior移除 |
| J Candidate | Stage2 original/hard5候选 | 具体候选池政策；准备核验尚未完成 |
| K Reader | Stage2 Qwen/Mistral | 完整reader系统替换；非内部机制定位 |
| L Domain | IO/CV分开估计 | 既有域对上的异质性，不pool绝对值，不当随机域实验 |
| M Metric/boundary | HR、NDCG、membership、hit transitions、可见rank | 指标核算与条件排名，不恢复隐藏rank |
| N Source richness | metadata、review缺失等适用范围登记 | 不可操纵限制，不强行归因 |

Stage1为IO八臂L0/N/F/M/M2/E/S/G与CV七臂L0/N/F/M/E/S/G；Stage2仅F/M/E/N×Position/Order/Candidate/Reader的候选分数设计。具体设计行及aliasing以`design_matrix.csv`、`factorial_design_audit.json`和PAP为准，设计行存在不代表执行请求获准。

## 4. Stage1结果：NOT_RUN，仅有构造审计

已准备**9,340条未发送请求规格**：IO840×8=6,720，CV372×7=2,604，正式共9,324；另16技术检查。所有新条件正式cell均计划一次fresh请求，0自动重试；旧输出不充当新结果。保持top10、原50候选与aliases/CF、Qwen2.5-7B-Instruct、temperature=0、max_tokens=256。有源条件位于candidates之后，L0保留原无source字段封装。请求准备和tokenizer操作不是reader调用。

| 离线项目 | 已有检查结果 | 解释边界 |
|---|---|---|
| N/G完整句构造 | 动态规划从冻结公共句池选完整句；2,424个文本全部与对应M精确source-token匹配，完整句和tokenizer roundtrip通过 | 内容不是任意neutral/generic总体；仍保留M长度这一用户相关标量 |
| N/G重复性 | 所报告重复句比例IO61.876%、CV63.036% | 重复句频率本身是处理属性；只能称具体公共句池对照，不当作无重复的自然profile |
| E字段保留 | 仅6/1,212用户保留全部字段 | E不是保真重写或纯内容操纵；字段选择、长度、格式、覆盖共同改变，不能承诺保留所有brand/category/rating/date |
| S操纵 | 47/1,212用户无实际句序变化 | 保留在全体ITT，不改成word-shuffle补救，不因结果换分句规则 |
| 历史模板核对 | 4,476个历史基准prompt的token计数与模板均一致 | 包括IO既有M2 reader payload；不再声称M2旧reader设置与本模板不同。M2文本仍非length-matched paraphrase |

独立准备校验通过242,085项断言检查，6,536份输入文件hash一致；这些检查数不是新模型指标数。IO420个donor组件、CV372个用户单位已核验，最大prompt为6,209 tokens，加256输出上限共6,465。四阶段103行设计矩阵、统计口径和预算也已完成跨文件只读复核。

上述为输入构造与兼容性证据，尚无技术reader门槛或正式reader结果。完整准备核验、研究冻结及未来执行器/分析器验证各有职责；不能因输入通过而宣布模型执行质量通过。

| IO primary family（HR@10） | 新估计 | 校正区间 | 当前判定 |
|---|---|---|---|
| M−N | NOT_RUN | NOT_RUN | 未检验 |
| E−M | NOT_RUN | NOT_RUN | 未检验 |
| S−M | NOT_RUN | NOT_RUN | 未检验 |
| G−M | NOT_RUN | NOT_RUN | 未检验 |

每个主比较预设98.75% CI，10,000次bootstrap，seed=20261111；CV单独同family，不pool。用户级配对，IO保留核验后的donor graph组件；CV372名用户为372个单成员组件，等同域内用户bootstrap。实质HR界值±0.02；跨零且宽为未决，非退化校正区间严格在界内才限制大幅效果。NDCG、F−N/F−L0/N−L0/M−F/E−F/M2−M为解释性，不能擅自用于主机制分支。

执行后才报告strict-zero/common-valid、invalid、fallback、hit transitions与top10集合变化。只有已执行且核实的无效生成可strict-zero计0；缺失或执行未知不能填0。未返回target的rank保持NA/右删失>10。

## 5. Stage2 screening：仅设计候选

完整模型有20参数：截距1、Text主效应3、四环境主效应4、Text×环境12。16行矩阵rank16，不能承载全部交互；缩为12参数M−F交互模型会遗漏其余8个Text交互，不符合全面screen的主张。

| 候选 | 正式调用 | 核验 | 代价与假设 |
|---|---:|---|---|
| 20行D-optimal×320人 | 6,400 | rank20，饱和 | 模型依赖环境×环境及更高阶作用为0或不足以污染纳入项；没有run-level lack-of-fit自由度 |
| 32行半分数×320人 | 10,240 | 20列正交，加入6个环境二阶后rank26 | 可分开这些环境二阶，但部分Text交互仍与环境三阶混叠；不是无假设机制识别 |

两者是互斥候选，各另需冻结16次技术预算；不能看20行结果后将32行写作预先独立确认。候选选择、20行的遗漏项假设、32行aliasing及实际执行版本须在任何调用前另行冻结。

Stage2的primary screening family为四环境因素×(M−F/E−F/N−F)共12个交互，统一99.583333% CI，95%仅描述；10,000draw每端约21个尾部draw，须报告Monte Carlo精度限制。具有校正区间仍不把screen当确认。

**Stage2尚未就绪。** hard5的warm universe、原始负采样未观察商品排除定义、CF评分、别名一致性及“确实更难”的操作检查尚未完成；不能擅自把旧unobserved定义改成另一时间边界。当前未准备Stage2执行请求，也未把candidate-policy效果称为纯难度机制。跨reader保持冻结字符串并分别计token，不随新tokenizer偷偷重新裁剪。

## 6. Stage3/4：未执行与确认边界

Stage3候选或reader的四文本×两水平×320 block每个2,560正式reader，仅为条件性提案；Stage4取决于实际候选所需最小隔离对照，不能将所有示例预算累加成授权或自动计划。

提名必须遵守PAP的预定方向、校正区间、实质幅度和操纵有效性条件。只有一个合格候选才可提出进一步隔离；没有则停止，多于一个则记录非互斥候选并停止，不能以最大点估计强制选出“唯一真机制”。任何后续阶段都须独立输入冻结与明确授权。

当前Stage1拟使用全部1,212人，Stage2再复用其中320人。因此Stage4在同840/1,212人上fresh调用最多是**同cohort新干预复核**，不能成为独立新用户确认；temperature=0重复也不增加独立人口样本。当前不新增cohort，故独立确认要求明确未完成，不能事后把已用用户重新命名为holdout。

## 7. 机制判定表

| 待解释方向 | 当前证据/状态 | 当前允许的判定 |
|---|---|---|
| 内容/具体信息 | E构造已审计；全字段仅保留6人；E−M未运行 | 可比较抽取策略，不能定位信息丢失 |
| 格式/profile形式 | 无独立内容保持的格式对照 | 尚未识别；S/G/N不能替代纯格式对照 |
| 连贯性 | S有47个identity；S−M未运行 | 尚未检验特定句序效果 |
| Generic/user matching | G−M未运行；历史修订fusion有正匹配证据 | 不抹去历史正证据，也不据G对比直接定位个性化 |
| Any-text/facts | M−N等未运行；N/G含高重复公共句 | 仅候选控制，不能宣告source weak或any-text机制 |
| Writer/paraphrase | IO有既有M2；M2−M未运行 | writer路线描述，不是paraphrase方差识别 |
| Position | 历史v3交互宽且跨0 | UNRESOLVED；既不证明位置主因，也不排除 |
| Order/candidate/reader | 历史与本轮设计范围不同；Stage2未准备执行 | 本轮交互未检验，不用绝对效应替代交互 |
| Domain/metric | IO/CV与HR/NDCG保留独立口径 | 条件性复制与指标分解，不推出普遍机制 |

当前没有新效用数据，不能提前使用“全部primary为空”的结果性停止标签。未来若在通过操纵与执行检查后全部primary未提供稳定支持，应同时区分效应被限制、精度未决和操纵不足，而非统一写成机制不存在。

## 8. 人工审计：未执行

没有本轮人工标签；既有95个结果选择AI案例不是人工真值。旧taxonomy只有56人，其中24lost、8gained、24matched controls。旧lost互斥分类为strong7、boundary非rescue8、rescue9；rescue原本嵌套于boundary17，不能重复算人数。

因此“120 random+120旧lost分层”不能兑现为240个独立案例。若随机120后加入全部旧lost，唯一总数至多144，重叠后更少。若要240人，必须在实际抽样前给出更宽frame、互斥strata、容量、固定缺额规则和纳入概率；不能重复旧24人凑数或根据新结果临时换抽样规则。

未来两名真人应盲于排序outcomes、效用差与选择标签，分别标注事实矛盾、unsupported inference、字段遗漏、实体归属及uncertain/not-assessable；target相关性任务与事实忠实性任务分开。随机样本与目的抽样分开报告，保留分歧。盲评不消除结果选择，内容标签不识别causal mediation。

## 9. 论文修订含义

本轮只能新增“设计与离线准备”的方法说明，不能写Stage1–4结果或宣称找到/排除了退化机制。论文正文当前未修改。历史论点保持条件性审计：原IO reader局部劣势、CV未确认同一结果、修订fusion有正own-summary匹配证据、top20测量不兼容、位置交互尚未解决。

N/G可如实写作精确token匹配的冻结公共完整句池，但必须披露高重复句比例和M长度依赖；E应称预算约束抽取策略，不能称事实保持重写；S应披露identity用户并保留ITT。Stage2应披露模型秩、aliasing、遗漏交互假设及尚未完成的候选核验，不能把矩阵可估计等同于机制已识别。

保留正样本注入条件排序、短metadata、未用review、既有cohort复用、无人工真值及旧全局日志缺口等限制。新增输入一致性检查不能修复这些历史或外推限制。

## 10. 一句话回答

**已完成覆盖主要解释类别的离线方案与Stage1的9,340条未发送请求准备，但尚无新模型结果；本轮能比较具体表示操作，不能保证识别唯一机制，Stage2与独立确认仍未完成。**

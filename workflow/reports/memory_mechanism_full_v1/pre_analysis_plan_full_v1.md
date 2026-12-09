# 全面机制检查：执行前方案 v1

状态：**离线设计与准备；未授权；0新reader/writer/encoder调用**。本方案不继承已用完的位置实验2,576次授权。研究对象是既有IO840与CV372用户的top10条件排序；不新增cohort、不重开top20/full50、不修改旧实验。本版本的目的，是比较预定表示操作与上下文交互，压缩解释范围；不保证穷尽机制或排除到唯一真实机制。

## 1. 已有证据与这次要回答的问题

原IO840的M−F NDCG差为−0.00916，95% CI [−0.01589,−0.00290]；CV未确认同一劣势。位置实验复用320人，主HR交互+0.01048，95% CI [−0.03403,+0.05612]，common-valid仍未识别；正点估计来自F置前后下降更多。位置实验质量门槛通过，这不是“单因素设计错误”或“位置已排除”的证据。更大样本未必足以解释原因，尤其本阶段的统计对象、校正和对比不同。

问题分为两层：第一，在统一reader与候选设置下，预定文本控制相对M是否有可重复的效用差异；第二，这些差异是否依赖位置、展示顺序、候选构成或reader。只有对真实可操作因素作有限归因；内部注意力、预训练污染、自然retrieval、review缺失的效应不在可识别范围。完整事实核对以`evidence_audit.json`为准，解释限制见`mechanism_taxonomy.md`。

## 2. 阶段与调用预算

| 阶段 | 样本与条件 | 正式reader | 技术预算 | 当前状态 |
|---|---|---:|---:|---|
| Stage1文本battery | IO840×8；CV372×7 | 9,324 | 16 | 本轮唯一准备为可供后续授权的请求包；尚未执行 |
| Stage2最小完整交互screen | 固定IO320×20条件 | 6,400 | 另16，须单独冻结技术样本 | 设计候选；不准备执行请求、不自动运行 |
| Stage2更稳健替代 | 同320×32条件 | 10,240 | 另16 | 与20条件互斥的备选，不叠加运行 |
| Stage3候选或reader block | F/M/E/N×两水平×320 | 每个2,560 | 后续单独核定 | 条件性提案；不是必做阶段 |
| Stage4新干预复核 | 由唯一预定候选所需对照决定 | 内容3×840=2,520或3×1,212=3,636；格式4×840=3,360；顺序3×2×840=5,040；候选2×2×840=3,360 | 后续单独核定 | 同cohort不能称独立确认；不得全部累加 |

Stage1总上限9,340次reader、0writer/encoder、0自动重试。Stage1加20条件screen若将来分别授权，含两次技术预算为15,756；32条件备选为19,596。这里列预算不构成授权。

以已完成A的两服务吞吐约1.12次reader/秒作纯条件性估算：Stage1推理约2.3小时；20条件screen约1.6小时，32条件约2.5小时。新文本、Mistral服务、资源可用性、上下文长度及停机门槛都可能改变耗时；这不是当前资源承诺。新调用前重新做GPU归属、服务身份与输入token检查，不能停止不明归属服务。离线tokenizer操作不加载模型权重。

## 3. Stage1固定样本与统一任务

IO与CV全体既有eligible用户均保留，不按旧或新LM结果选择，不换人。IO八臂L0/N/F/M/M2/E/S/G，CV七臂不含M2；不得补造CV M2。新条件全部fresh请求，旧输出不充当新对照。M2只复用既有Mistral writer的文字，统一用本轮reader重新生成，不把旧输出当同场对照；旧M2非evidence字段核对实际与LF一致。

同一用户各臂候选、aliases、CF分数与排名、候选顺序、系统指令、模型、解码及输出规则相同。Stage1 reader固定为原Qwen2.5-7B-Instruct，temperature=0、max_tokens=256、非streaming，top10-only；以原LF reader模板构造。L0/F/M维持原内容；新文本只替换source_evidence。有源条件实际after键序为`candidates,source_evidence,target_domain`；L0保留原`candidates,target_domain`两键，不额外插入null source字段。无原始目标域历史追加；评估标签不进入生成输入，模型仅看到候选池内的目标商品而不知道哪一个是正例。

正式请求按固定seed标识`memory_mechanism_full_v1_20261115`及用户、语料、arm的SHA256排序派发，不因输出调整。每格一次，重复不是本阶段正式因素。16次技术检查使用八个固定prompt各fresh两次：IO覆盖L0/F/M2/S，CV覆盖N/M/E/G，各以固定hash选用户。技术用户可与正式总体重合，但技术输出不纳入正式估计，正式请求仍fresh；技术小样本不用于比较arm效应。

## 4. 确定性文本构造及操纵检查

构造代码只接触源事实、既有M/M2、公共文本池、reader tokenizer和固定hash，不读取target/item relevance或新reader结果来选择内容。评估阶段可检查自然重合，但不得以target相关性过滤或修补文本。冻结的逐例构造审计是协议的一部分。

| 文本 | 只改变什么 | 保持一致 | 允许的解释与推翻边界 |
|---|---|---|---|
| L0 | 移除source evidence内容 | 统一reader与50候选 | 无源对照，不是无CF对照 |
| N | 固定公共neutral占位文本，匹配M的source token预算 | 位置、预算、reader任务 | M−N检验相对此占位文本的增量；N−L0才描述加入该文本的效应，不代表所有文本 |
| F | 原始source facts | 既有截断、顺序与内容 | F与无源/neutral比较是该reader的事实利用效果，不等于事实信息量 |
| M | 既有Qwen摘要 | 原冻结文本含既有fallback | 主参照；不重写、不按结果挑摘要 |
| M2 | IO既有第二writer文本 | 新reader模板统一 | writer路线比较，长度不匹配，不能当纯paraphrase噪声方差 |
| E | 按源记录顺序与字段顺序，固定标识/模板逐个完整字段贪心抽取，不超M token预算 | 不生成偏好、不看target/candidate | 表示选择策略；不保证全字段保留，也不等同纯prose或纯信息损失干预 |
| S | 固定分句规则下置换M的完整句子片段 | 原句/词内容尽量保留；不另改写 | 特定句序操作；BPE多重集不保证保持，单句identity需登记 |
| G | 固定公共generic偏好文本，匹配M预算 | 同位置与source token预算 | generic对照有一般语义先验；不等同donor，不能完全隔离个性化 |

N/G逐例预算由M决定，所以仍保留长度这一用户相关标量，不能声称完全不含用户信息。最终构造只拼接完整公共句，禁止裁词/裁句；不看target/candidate或效用结果。neutral固定句池依次为：`This is text.`、`These are ordinary words.`、`This passage contains neutral filler.`、`The wording provides no personal description.`、`No individual preferences are described here.`；generic依次为：`Quality matters.`、`Durability matters.`、`Reliable performance is desirable.`、`The shopper values practical features.`、`The shopper appreciates convenience and good overall value.`。相邻句之间只放一个空格。DP只依arm和整数M token预算，以(token长度,已用句索引集合)为状态，保留最少句数再按字典序的路径；预算处按(重复句数,总句数,句索引序列)选取。所有首句成本、25种相邻句成本及完整文本tokenizer往返均检查；不可达或不稳定则STOP，不继续试句池。公共池与完整实现冻结于text_construction.json和prepare_full.py。

冻结前第一版裁剪式N/G会产生大量不完整句，已在0模型调用下归档并一次性改为上述完整句DP；这是操纵质量修订，未查看新效用结果。最终2424份N/G全数精确匹配M预算、完整成句且往返通过；按(句数−不同句数)/句数计，平均重复比例IO61.876%、CV63.036%。因此它们是重复公共句池对照，不是自然profile或纯粹any-text操纵。

E严格按原记录顺序、每条的date→rating→Title→Category→Brand顺序，保留record标识及字段名，贪心加入放得下的完整字段；超预算就跳过该字段并继续，不裁字段、不补偏好、不补齐预算。它是带字段标签的抽取表示，不是纯prose。全1212均非空，但只有IO5、CV1保留全部原非空字段；E平均token为IO82.064、CV87.126，对应M84.644、89.516。字段覆盖详见逐例audit；不能将E−M单独解释为纯信息损失或保真摘要效应。空抽取、未解释输入差异、目标/alias人为注入或预算往返失败使准备STOP，不更换用户或自动换模板救结果。

S仅做句序干预，不在单句样本上自动改成词序破坏。单句/相同句/置换不改变文本时保留原样并标记无操纵；主分析仍按全体ITT。可按执行前确定的S操纵eligible标记给敏感性，但不能以该子集替代主family或按结果重新分句。所有自然source/target/candidate词面重合只审计，不等于标签泄漏；生成代码不得接收target标签作选择参数。

## 5. Stage1主family、复制与精度

IO唯一主family为HR@10的四个配对比较：M−N、E−M、S−M、G−M。每个报告98.75% bootstrap CI（Bonferroni .05/4）；10,000有效draws，seed=20261111。预期方向分别为正、正、负、负；允许反向结果，不事后翻转为预期。CV预先登记同四比较、独立98.75% family，单独报告，不pool绝对指标。只有同一预定对比在两语料都支持相同方向才称该对比的跨域复核；不是新cohort独立确认，也不是所有机制的复制。

所有HR对比的实质界值固定±0.02。校正CI排除0是方向证据；整个区间越过相应±0.02才支持至少该幅度；非退化校正CI严格位于(−0.02,+0.02)才限制较大效应。CI跨0但宽为UNRESOLVED，不能写≈。Bonferroni配合cluster percentile bootstrap提供名义误差控制，不能宣称精确有限样本FWER。

F−N、F−L0、N−L0、M−F、E−F、M2−M，以及全部NDCG、分域/CF层、词面覆盖、writer长度、rank/membership转移均为解释性95% CI或明确的描述性汇总。它们不能单独触发“机制已确认/排除”分支。特别是本轮若未观察到M相对F的清晰劣势，E>M只能称表示收益，不能直接称解释了本轮不存在的已证实劣势。

推断先在用户级配对，不把请求或候选当独立样本。IO沿用已核验的420个donor组件，CV的372名用户各为单成员组件（即用户bootstrap），在target domain内整组件有放回重采样，保留组件成员；每域归一后按冻结总体域占比加权。全840/372主分析没有320分层抽样权重；Stage2的320子样本另按八格总体权重标准化。组件若跨target domain，准备即停并需新方案，不静默拆组件。strict-zero/common-valid分别用同一固定seed启动；同一政策内所有比较共用draws。

正式缺失、执行未知不能计零。已执行且核实的无效生成才strict-zero记HR/NDCG=0，rank=NA；不让CF回退充当reader。common-valid在每语料保留所有本语料臂均有效的用户，报告每域/CF层剔除；它是处理后子集敏感性。为主family共同valid敏感性可另列仅四对所涉及N/E/S/G/M均有效的预定共同子集，但不得择优替代全臂common-valid。若某target domain为空，完整域标准化敏感性不可估。

target未出现在有效top10时记rank右删失>10/NA，HR/NDCG=0，不补为11。报告target命中转移、共同命中时的可观察位次、top10集合变化，并区分HR不变与NDCG不变。primary用户效应/重采样或CI数值退化则标PRECISION_UNRESOLVED，不能据零宽区间认定等价；空域draw比例>1%或100,000尝试无法获得10,000有效draw则CI不可用。

不能由v3交互CI与sqrt(320/1212)预测新主family精度：主样本是IO840，CV独立；新对比不是同一个差中差，校正更严格，discordance与聚类未知。可另报paired binary方差场景近似，但不承诺检测<2pp，不因宽CI扩样。

## 6. Stage1操作门槛与停止

没有本阶段明确授权不发请求。授权后先完成执行器/分析器独立校验与执行代码冻结、GPU/服务身份/上下文预检，再做16技术请求；这不改变已冻结研究输入。没有自动重试、重发未知执行或替换样本。

- 技术16/16有效、8/8对有序完全一致；模型、tokenizer/template、usage、finish_reason、客户端payload与物理服务日志均须核实。
- 正式IO各臂840条至少824有效，最多16无效，第17条即停止派发；CV各臂372条至少365有效，最多7无效，第8条即停止派发。
- 身份、payload、日志不一致或执行未知为0容忍，停止并保留记录。允许最多两个已在途请求收尾，不突破9,340尝试上限。每臂仅一次正式调用，无正式重复门槛。
- 提前停止或未完整核实任一正式臂时，完整预注册primary family为NOT_ESTIMABLE，禁止把未执行当零或只展示已完成有利arm。若完成全体但末批质量门槛失败，仅作execution-compromised审计，不作为清洁机制证据。
- 全部完成才计算主比较；运行中只看完整性与质量计数，不检查效用方向。独立核对原始输出、指标、调用总数、旧输入hash及新执行版本。

## 7. Stage2：20条件最小screen及32条件替代

四水平Text与四个二级因素的模型有20参数：截距1、Text主效应3、四因素主效应4、Text×因素12。16条件不能估计完整模型；数值核验rank16。缩成四个M−F交互虽然可得12参数满秩，但省略E/N交互，不满足“全面交互筛查”。不把它称resolution IV。

最小20条件候选对完整20参数模型满秩，每Text5行，四因素总体10/10；Text内部2/3近似平衡而非正交。它是饱和D-optimal设计，没有run-level lack-of-fit自由度，Text交互估计依赖省略环境因素互作/更高阶项的模型假设。别名投影和数值证明见`factorial_design_audit.json`及对应`alias_projection`CSV。用户重复测量提供用户变异，不能弥补设计遗漏项的偏差。

32条件备选令Text编码A/B，环境编码P/O/C/R，采用ABPOCR=+1半分数。20列模型正交，加入六个环境二阶后rank26；这些二阶与主模型投影为零。但ABP=OCR、ABO=PCR、ABC=POR、ABR=POC仍混叠。32比20更有利于把Text交互与环境二阶分开，成本增加3,840次正式reader。最终选20或32必须在该阶段新调用前单独明确，不能看完20结果后把32当预先确认。

Stage2固定原320用户，两个目标域×四CF层各40，沿用原IO840八格权重和donor-component bootstrap。四因素：evidence before/after；候选展示CF顺序/固定hash随机顺序；original/hard5；Qwen/Mistral reader系统。所有条件仍返回top10。S/G/M2不混入该screen。

Stage2同一family有12个预定交互：各因素下(M−F)、(E−F)、(N−F)的两水平差中差。四因素对应四组，每组3对；同时报告99.583333% CI（.05/12），95%仅附描述，不作机制确认。10,000次bootstrap的极端分位每端只有约21个draws，须承认Monte Carlo精度。不得把四组各3自由度简写成四个普通一维95%CI而漏校正。

Order仅改变候选数组顺序，CF分数/排名继续显示，所以测试展示顺序而非去CF先验。随机序列只依固定hash/user/item，与target outcome无关。Reader因素换完整reader系统，冻结输入字符串不随tokenizer重新裁剪；两tokenizer的实际长度单独审计。

hard5尚是需离线核验的构造规范：先核对原冻结negative eligibility、warm universe、observed排除规则和训练/事件时间边界，不能擅自假定只排除事件前交互。按核实的原规则，从warm未观察目标商品中排除正例与原池，按既有CF得分选择最高的五个替换项；从原49负例中按固定CF低分顺序移除五个（hash解tie），保留正例。保留45个原商品的别名和文本，五个替换继承被移除槽位别名；重新计算该50池内CF ranks并按所选展示顺序呈现。没有足够五个候选、找不到冻结CF/metadata或时间边界不一致时STOP，不降为hard3或换用户。须离线报告新旧五个负例的CF分数分布与逐对差；仅从池外取top5并不自动保证更难，若新分数不逐对至少达到被移除项，就不能以hard5名义执行，需停止报告。它改变候选组成/排名/竞争者，不能解释为纯难度中介。仅在candidate构造与别名/CF一致性离线通过并另立PAP后，Stage2才可准备执行。

## 8. 候选提名、Stage3/4与独立性边界

Stage1完成后先报告完整family和两语料结果，再停止。预定方向上的校正CI证据只能提名“候选操作”，不能直接赋予机制标签。若仅一个候选对比在IO和CV均同向、其操纵有效且至少IO区间越过相应2pp实质阈值，可提出针对该操作的进一步隔离对照。无符合者则STOP_NO_STABLE_IDENTIFIED_MECHANISM；多于一个则STOP_MULTIPLE_NONEXCLUSIVE_CANDIDATES，不按最大点估计强选唯一胜者。反向信号如实报告，不翻转主假设或另开未登记臂。若仅IO有信号而CV宽/不支持，只能作为IO条件性提案，不称稳定跨域机制。

N−L0、F−N、M2−M等解释性结果不能触发正式“source weak/any-text/paraphrase已识别”决策。Stage2具有校正区间也仍是模型依赖screen；尤其20条件不能独自支撑交互确认。任意Stage3/4需新的具体方案、候选选择记录、输入冻结和授权，不自动运行。

所有1,212人都在Stage1使用后，再次fresh调用不能产生独立确认样本。Stage4只可称同cohort新干预复核/技术可重复性；若要主张独立确认，需新独立cohort，与当前“不新增cohort”约束冲突，故本方案明确该项未完成。不得事后把已经查看的用户划为新holdout。温度0重复也不能消除winner选择或提供新人口样本。

## 9. 人类内容审查

当前没有人工标注，不用AI标签代替。若将来文本操作出现值得解释的信号，可另交盲审表和抽样表，0模型调用。全1,212人中按固定hash抽120随机用户；另按事先定义的lost strong/boundary/rescue互斥分类最多各40人，并去掉与随机样本重合者，最终最多240，不保证恰好240。若沿用旧IO24 lost，则该分层最多24独立用户（strong7、boundary非rescue8、rescue9），总唯一人数至多144且可能更少；不得重复用户凑数，rescue不能在boundary再计一次。

两名真人独立标注，隐藏排序输出、处理收益及选择组。事实忠实性用source与匿名表示；target相关性另用目标metadata，明确评审者可见target但不见排序结果。标注unsupported inference、contradiction、字段遗漏和实体归属，报告一致率及预定agreement指标；需要仲裁时记录原始分歧。随机样本与按结果选择样本分开报告；盲评不消除选择偏差，标注不识别因果中介。

## 10. 输出与停止解释

所有新文件只写`runs/memory_mechanism_full_v1/`与`reports/memory_mechanism_full_v1/`。本轮交付taxonomy、设计矩阵、PAP、协议、准备输入/请求及离线审计；`reader/`为空，analysis为NOT_RUN，结果CSV仅列头，不伪造数字。FREEZE登记执行前研究文件；未来执行代码另立EXECUTION_FREEZE，不覆盖研究协议。Stage2–4候选行在design_matrix中明确不可执行/未授权，不能把所有行当已冻结请求。

最终报告必须区分：已观察事实、校正统计支持、待验证解释、不可覆盖范围；全部primary为空或宽时写“本方案未识别稳定机制”，不能写“机制不存在”或“文字记忆普遍无效”。当有稳定操作差异时，也必须给出剩余混杂与最小隔离控制，而非由一组signature宣告唯一机制。

## 11. 冻结前离线核验摘要

独立验证器完成242,085项断言检查，6,536个输入文件hash一致；这不是新模型指标数量。正式请求9,324，技术16，全部未发送；4476个历史prompt token计数和模板身份匹配。IO420个组件、CV372个单成员组件；S无实际置换47例保留ITT。reader目录为空、授权数0。研究输入冻结不等于执行器已实现或获得调用授权，执行前仍须完成EXECUTION_FREEZE及资源/服务预检。

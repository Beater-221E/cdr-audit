# Manuscript terminology guide

本轮原则：先使用已有研究中的概念，再说明本文如何操作化，最后限定证据范围。已有文献使用过某个词，不等于本文指标已获得普遍认可；A 和 S 始终是本研究定义的具体统计量。

| 原有表述 | 统一表述 | 本文含义与使用边界 |
|---|---|---|
| owner matching | **user specificity**；具体对照写 **own versus other-user summaries** | A 是本人摘要与他人摘要的配对 HR 差。它检查输入是否对其所属用户更有帮助，不是通用个性化指标、因果身份效应或相对 CF 的收益。 |
| rewrite sensitivity / target-hit sensitivity | **input sensitivity** 为上位概念；具体写 **rewrite hit disagreement** | S 是改写间平均成对命中分歧减去相同 prompt 重复的分歧。保留公式，不把名称当成公认标准指标。 |
| paraphrase invariance、semantic equivalence（作为结果解释） | **unverified meaning preservation**；结果写 **sensitivity to requested rewrites** | 未验证改写保持任务相关信息，故不能解释为语义等价条件下的不变性测试。S 只涉及二值 target hit，不涉及完整排序稳定性。 |
| writer / reader | **summary generator / LLM reranker** | 分别生成源域摘要、重排固定候选；不暗示额外训练或独立检索。 |
| facts | **source interaction records**；定义后简称 **records** | F 为截断后的正向交互元数据，不等于完整偏好或经人工核验的事实。F 符号保持不变。 |
| signed utility | **HR/NDCG differences** 或 **recommendation performance** | 收益要由有方向的性能差支持。S 反映变化，不能单独证明提高了性能。 |
| positive-injected conditional ranking | **reranking with sampled candidates**，同时明确 **held-out positive always included** | 不是自然检索、全目录评价或端到端推荐。不得省略正样本必然进入候选池这一条件。 |
| natural top-50 coverage | **CF candidate recall@50 under natural retrieval** | 33/840 是历史 IO 的独立诊断，不是本次候选构造的第一阶段，也不是 held-out 队列的 recall。 |
| donor-component bootstrap | **domain-stratified cluster bootstrap** | held-out 队列的 cluster 是互惠用户对；历史 cyclic assignments 按原依赖组件保留，不能统一改成用户对。 |
| post-hoc resolution | **approximate minimum detectable effect (MDE) at 80% power, estimated post hoc** | 4.6/6.0pp 为从已有区间反推的诊断，不是前瞻功效计算或样本量保证。 |
| strict-zero / common-valid | **invalid-as-zero scoring / shared valid-output subset** | 前者将无效输出记零；后者使用共享有效性筛选，S 另要求重复臂有效。进一步排除 fallback 时移除受影响的整个互惠用户对。 |
| fresh / registered | **held-out users / pre-specified in a locally frozen protocol** | 未使用用户不代表整个研究序列预注册；无公开 registry 的首次限定保留。 |
| non-faithful extraction | **incomplete extraction / extraction that omits fields** | 信息遗漏与事实矛盾不同；不以遗漏直接证明失真或幻觉。 |
| no advantage / no effect | **advantage not established / cannot rule out** | 结合对应 CI 描述不确定性，不把未确认收益改写为等价或严格无效。 |

## 文献依据及其限度

- **User specificity**：ENOUGH 在 [Less Is Personal, §§2.3、3.5](https://arxiv.org/html/2609.08180v1) 中通过匹配的他人输入替换研究此问题。本文替换整份摘要并比较 HR，不复现其逐项替换目标或训练方法。这篇论文提供已有用法，不能证明本文 A 是社区标准指标。
- **Input sensitivity / behavioral testing / invariance testing**：[CheckList, §2.2](https://aclanthology.org/2020.acl-main.442/) 将 invariance tests 纳入 behavioral testing，并要求相应扰动不改变标签。本文没有验证这一前提，所以使用更保守的 input sensitivity。
- **Sampled ranking evaluation**：正文已有 [Krichene and Rendle, *On Sampled Metrics for Item Recommendation*](https://research.google/pubs/on-sampled-metrics-for-item-recommendation/) 支持抽样候选与全目录指标的区分；本文保留具体候选构造说明，不用简短术语替代关键条件。
- **Reranker、interaction records、cluster bootstrap、MDE** 按通常的方法学含义使用，同时写出本文的输入、聚类单位、公式和估计方式；未给这些通用术语赋予新的技术含义。

## 后续编辑规则

1. 首次出现写清“已有概念 → 本文操作 → 推断边界”；后续优先使用短的描述性名称。
2. A/S/F 等符号只是本研究的记号，不包装为新方法、新机制或公认量表。
3. 仅替换同义表达；不能把 rewrite 改成已验证的 paraphrase，把 swap 改成已识别的 causal intervention，或把未显著改成无效。
4. 统计对象始终明确：用户、互惠用户对、历史依赖组件及有效输出子集不可互换。
5. 冻结 artifact 的文件名、schema keys 和 historical stage labels 不重命名；它们是复现标识，不作为新的理论概念推广。

数字、实验、A/S 公式和匿名 artifact 均未更改。术语与简洁性修订覆盖摘要、正文、补充材料及已有三张图；既有文献的正式标题不改写。

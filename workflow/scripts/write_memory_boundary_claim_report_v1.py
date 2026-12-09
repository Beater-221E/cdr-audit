#!/usr/bin/env python3
"""Write the final interpretation from audited, fully completed evidence only."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'reports/memory_boundary_supplement_v1'
RUN = ROOT / 'runs/memory_boundary_supplement_v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main():
    ev = read(R / 'completed_evidence.json')
    audit = read(R / 'independent_completed_audit.json')
    assert audit['passed'] and audit['scope'] == 'all_completed_experiments'
    assert ev['all_planned_supplement_components_complete']
    for entry in ev['source_hashes'].values():
        assert sha(Path(entry['path'])) == entry['sha256']
    original = read(ROOT / 'runs/cross_domain_memory_use_v1/analysis/confirmation.json')
    orig_independent = read(ROOT / 'reports/cross_domain_memory_use_v1/independent_metric_check.json')
    assert not orig_independent['per_user_metric_mismatches']
    settings = {'original_Qwen_CF_fields': '原Qwen+CF字段',
                'P1_Mistral_CF_fields': 'P1 Mistral+CF字段',
                'P2_Qwen_without_CF_fields': 'P2 Qwen去CF字段',
                'original_competitive_lambda_0': '开发集选择λ=0（按构造等同CF）'}
    effects = {(e['setting'], e['comparison']): e for e in ev['effects'] if e['metric'] == 'ndcg10'}

    def effect(setting, comparison):
        e = effects[(setting, comparison)]
        level = '97.5%' if e['interval_used'] == 'ci97_5' else '95%'
        prefix = 'ci97_5' if level == '97.5%' else 'ci95'
        return f"{e['estimate']:+.5f}，{level} CI [{e[prefix + '_low']:+.5f}, {e[prefix + '_high']:+.5f}]"

    def raw_effect(e, interval='ci95'):
        level = '97.5%' if interval == 'ci97_5' else '95%'
        return f"{e['estimate']:+.5f}，{level} CI [{e[interval][0]:+.5f}, {e[interval][1]:+.5f}]"

    claims = [
        ('摘要在所有reader中都显著更差', '收窄', '三个设置点估计均负；仅原Qwen的摘要−raw区间排除零，P1主比较未确认负差。', '不能把方向一致写成确认性复现。'),
        ('摘要相对raw没有观察到实质优势', '有条件保留', '840人合并总体的三个逐比较CI上界均低于+0.01；P1使用97.5%，原实验/P2解释性对比使用95%。', '不是联合等效检验；不是每个目标域子组都排除+0.01，也不排除小于0.01的收益。'),
        ('摘要相对无源域输入没有收益', '按条件分别报告', '完整CF字段下两个reader没有正向证据，Mistral为明确负差；P2点估计为正且区间包含+0.01。', 'P2不能排除具有实质意义的收益；不能推广为文字记忆严格无效。'),
        ('CF锚定/覆盖导致摘要下降', '降为未决假设', 'P2预设差距交互CI跨零且跨越±0.01；虽然各臂绝对表现下降，但差距变化未确认。', '候选仍按CF排序；没有去除全部CF先验，也没有识别内部推理机制。'),
        ('摘要错误或遗漏造成损失', '不作为结论', 'AI标记遗漏与矛盾，但改善/恶化组共同矛盾标记分别为6/30与5/30。', '缺少人工真值、相关事实保真干预和因果辨识；AI一致不是事实真值。'),
        ('摘要破坏了已被证明有效的跨域信号', '不作为结论', '原Qwen raw−L0不确定；Mistral raw−L0明确负；P2 raw−L0仍不确定。', '尚未先建立稳定有效的raw增量。'),
        ('J为正说明摘要帮助LLM', '撤回这种解释', 'J正号来自BM−C下降远大于LM−L0；固定λ=.5融合两种文本均下降。', 'J比较的是两条具体路线的增量差；竞争性融合选择λ=0是另一问题。'),
        ('本人摘要与他人摘要等效', '收窄', '原reader差值接近0，区间较窄；encoder差值区间仍包含约+0.01。', '只支持未检测到可靠的身份匹配收益，未做正式等效检验。'),
        ('原Qwen和Mistral的摘要劣势显著不同', '未获支持', 'LM−LF的reader交互CI跨零。', '一个显著、另一个不显著不构成交互证据。'),
        ('源域信息增量与reader有关', '解释性支持', 'LF−L0的Mistral−Qwen配对交互为负，95%CI排除零。', '这是解释性比较；更换包含模型权重及native模板，不能归于单一内部机制。'),
    ]
    lines = []

    def add(text=''):
        lines.append(text)

    add('跨域文字记忆：全部冻结补充实验完成后的结论与论点比对')
    add('生成时间：' + datetime.now(timezone.utc).isoformat())
    add('本报告是条件性收益审计与论文分析草稿，不是机制已经识别的声明。')
    add('\n### A. 已核实事实')
    add('正式补充实验全部完成：P1 Mistral 2,520条、P2 CF字段消融2,520条；AI辅助审查95例×2份。P1恢复运行完成于2026-11-13 01:47:31 UTC；专用服务退出。旧失败尝试和canary保留但排除出正式指标。')
    add('独立核对：4,217个原冻结文件、两组共30,240项逐用户指标值，0处指标差异；两组正式请求均与服务端完成记录一一对应。来源：' + str(R / 'independent_completed_audit.json'))
    add('原确认集840人、3,360条reader记录的独立指标核对也为0差异。原实验全局服务端日志仍未独立核对；本次补充实验完成对账不能替代原实验对账。来源：' + str(ROOT / 'reports/cross_domain_memory_use_v1/independent_metric_check.json'))
    for setting, comparison in [('original_Qwen_CF_fields','LM-LF'), ('P1_Mistral_CF_fields','current_LM_minus_LF'), ('P1_Mistral_CF_fields','current_LM_minus_L0'), ('P1_Mistral_CF_fields','current_LF_minus_L0'), ('P2_Qwen_without_CF_fields','interaction_LM_minus_LF'), ('P2_Qwen_without_CF_fields','current_LM_minus_L0')]:
        add(f"{settings[setting]}，{comparison}：{effect(setting, comparison)}。来源：completed_effects.csv；冻结分析路径及哈希见completed_evidence.json的source_hashes。")
    add('AI审查：两份判断共同标记15例事实矛盾、3例无依据主张、90例型号/规格遗漏、87例日期遗漏；10例至少一个标签有分歧，未强行裁决。643条证据引用核对通过仅意味着引用存在，不证明AI判断正确。来源：ai_review/summary.json、VALIDATION.json、DISAGREEMENTS.json。')

    add('\n### B. 不能声称')
    add('| 原说法 | 处理 | 原因/证据 | 缺失证据或适用限制 |\n|---|---|---|---|')
    for row in claims:
        add('| ' + ' | '.join(row) + ' |')

    add('\n### C. 待验证解释')
    add('| 假设 | 支持观察 | 还缺的实验 | 被推翻或削弱的条件 |\n|---|---|---|---|')
    add('| H1：CF先验与源域文本的交互改变排序 | 显式CF字段移除使各臂整体下降；CF命中者的损失值得关注 | 在P2基础上只改为固定伪随机候选顺序，并检查L0/LF/LM的配对交互 | 在没有字段且没有CF顺序时，差距仍相近且交互CI足够窄，则CF先验不足以解释摘要差距；宽CI跨零不能推翻 |')
    add('| H2：摘要删除相关事实或增加不实推断 | AI标记了大量遗漏及部分矛盾 | 只修复事先定义的事实问题，控制长度/格式，对照当前M；需要先验证被修复的是排序相关事实 | 修复成功但差距没有缩小，并且CI排除预设的实质修复收益，将削弱这一充分解释；单纯不显著不足以推翻 |')
    add('| H3：有限源域信息本身帮助不足，或reader难以使用 | raw相对L0没有稳定正向证据，Mistral raw也下降；LF−L0存在reader交互 | 对源—目标相关性预先分层，或在独立任务中确认raw先有收益，再测试压缩 | 事先确认有效的raw在不同reader仍稳定有用、而只有摘要受损，将削弱“仅因源信息弱”的解释 |')
    add('| H4：固定融合给弱dense排序器过高权重 | BF/BM均大幅低于CF，开发集竞争性融合均选0 | 若要外推，需要独立开发集选择更合适的encoder/校准，再在新测试集评估 | 更强且适配的dense路线稳定提升CF会否定“融合普遍无用”，但不会改变当前固定实现的结果 |')
    add('以上均不构成已识别的LLM内部机制；本轮没有启动这些新实验。H1仍有区分力，但已不能作为默认正确解释。')

    add('\n### D. 论文或实验方案')
    add('任务A：可开始撰写workshop boundary论文；无需为了加强负向结果继续调参或追加样本。是否录用取决于具体workshop范围与审稿，以下是研究定位判断。')
    add('\n标题：Does Source-History Summarization Improve CF-Conditioned Cross-Domain Ranking? A Controlled Benefit Audit')
    add('中文：源域历史摘要能改善CF条件下的跨域排序吗？一次受控收益审计')
    add('\n摘要：我们在Amazon23两个相关领域的双向迁移中，对同一840名用户、固定50候选以及相同源域事实和摘要，比较LLM reader与encoder+CF融合两种使用方式。原确认实验的增量差J为正，但其来源是固定融合端下降更多，不能解释为摘要帮助了LLM。补充Mistral复验和显式CF字段消融后，三个reader设置中摘要相对原始事实的点估计均为负，各自适用置信区间上界均低于预设的+0.01 NDCG@10阈值；只有原Qwen设置确认了负差，Mistral预设复验未确认负差。Mistral中原始事实和摘要均低于无源域输入。CF字段移除降低整体表现，却未确认摘要差距的变化；95例双份AI盲审也未识别内容遗漏与损失之间的因果关系。结果支持此设置下的收益边界，而非文字记忆普遍无效或某种失效机制已被证明。')
    add('\n贡献点：')
    add('1. 在共享源域文本、候选和目标域CF信息下，分别审计新增源域信息、摘要替换raw、文字使用路线三个不同问题。')
    add('2. 完整报告唯一原主比较、两项补充主比较的未决结果、实质阈值、分布和敏感性，并提供可复算的输入/调用/指标证据。')
    add('3. 对照已有正向画像研究，明确输入长度、训练目标、目标历史与检索/条件排序的适用边界；AI审查用于提出和约束解释。不得把这些贡献写成首次发现或普遍机制。')
    add('\n方法：')
    add('Amazon23 Industrial_and_Scientific ↔ Office_Products。开发集96人，确认集840人（目标I&S 368、Office 472）；一人一个目标事件，历史严格早于目标。目标域CF独立训练32维SVD，训练排除全部10,901个共享用户；测试用户由目标历史的rating/5加权物品向量均值表示，与候选物品向量点积打分（xVVᵀ投影），没有训练存储这些测试用户的向量。')
    add('每人1个注入的真实目标+49个hash采样的warm未观察目标商品。所有条件共享候选，按CF排序，别名与相关性无关。源域最多6条正向历史，含截断的标题/类别/品牌及评分/日期，没有评论文本。目标历史只通过CF分数、排名和候选顺序进入reader。')
    add('原writer/reader为Qwen2.5-7B-Instruct，temperature=0，writer最多192 tokens/120 words，reader最多256 tokens；M是source-only摘要，不见目标事件。L0无源域输入，LF原始事实，LM本人摘要，LD配对他人摘要。Writer格式失败回退F；reader严格解析10个唯一候选别名，无效输出回退CF top10，同时报告strict-zero/common-valid敏感性。')
    add('Encoder为固定Qwen3-Embedding-4B-pinned；384-token分块，last-token归一化后按token数加权平均，再归一化，token audit无截断。BF/BM/BD分别编码F/M/donor文本，与候选编码排序再用RRF(k=60)融合CF。固定归因权重λ=.5；竞争性权重在开发集[0,.25,.5,.75,1]分别选择，F/M均为0，确认集按构造等同CF，不能据此断言文本不含信息。')
    add('P1只更换reader权重及对应native tokenizer/chat template，模型为Mistral-7B-Instruct-v0.3，原Qwen生成的F/M字节不变。P2删除cf_score/cf_rank及引用这些字段的一句system说明，但保留CF候选顺序，因此不是完全去CF先验。两组各3臂×840=2,520条，无新writer/encoder。复用已分析用户，干预在补充结果产生前冻结；不是新的holdout用户复验。')
    add('统计：NDCG@10主指标、HR@10辅助。420个donor配对簇按目标域分层bootstrap 10,000次，seed=20261111，保持原域人数比例。原唯一主比较J=(LM−L0)−(BM−C)用95%CI；P1的LM−LF与P2的差距交互两项补充主比较采用97.5%CI。其他对比为解释性95%CI，不构成全体多重检验控制。0.01实质阈值仅用于NDCG@10；没有预设正式等效检验。')
    add('\n主结果表（所有正式条件均840人）：')
    add('| 设置 | 条件 | NDCG@10 | HR@10 |\n|---|---|---:|---:|')
    for row in ev['means']:
        add(f"| {settings[row['setting']]} | {row['arm']} | {row['ndcg10']:.5f} | {row['hr10']:.5f} |")
    add('\n原确认实验所有预设效应（J为唯一主比较，其余解释性）：')
    for name in ('J','I','LM-L0','LF-L0','LM-LF','LM-C','BM-C','BF-C','BM-BF','LM-LD','BM-BD'):
        add(name + '：' + effect('original_Qwen_CF_fields', name))
    add('J正号必须分解为LM−L0约−.00626与BM−C约−.08901；它不支持“摘要帮助LLM”。BF也下降约−.07043，融合端损失并非摘要独有。I跨零，不能把原始事实换摘要的路线差异说成已确认。')
    add('\n补充效应表（主比较用97.5%，其余95%；完整59行含辅助指标见completed_effects.csv）：')
    add('| 设置 | 对比 | 估计与区间 | 推断地位 |\n|---|---|---|---|')
    keys = ('current_LM_minus_LF','current_LM_minus_L0','current_LF_minus_L0','current_LM_minus_C','interaction_LM_minus_LF','interaction_LM_minus_L0','interaction_LF_minus_L0','current_minus_original_L0','current_minus_original_LF','current_minus_original_LM')
    for setting in ('P1_Mistral_CF_fields','P2_Qwen_without_CF_fields'):
        for comparison in keys:
            row = effects[(setting, comparison)]
            role = '补充主比较' if row['role'] == 'supplement_prespecified_primary' else '解释性'
            add(f"| {settings[setting]} | {comparison} | {effect(setting, comparison)} | {role} |")
    add('\n实质界限：在840人合并总体中，三个reader设置的LM−LF点估计均为负，各自适用CI上界低于+0.01；这是一组逐比较界限，不是联合等效或各领域子组一致性的证明。P1区间仍包含低于−0.01的伤害，不能写成差距近似为零。P2的LM−L0上界+.01762，仍容许具有实质意义的正收益；不显著不等于无效。')
    add('\n分布：指标变化不等于输出排序是否变化。')
    add('| LM−LF设置 | NDCG改善人数 | 恶化人数 | 指标不变人数 | 改善者平均变化 | 恶化者平均变化 |\n|---|---:|---:|---:|---:|---:|')
    distributions = [('原Qwen', ev['change_distributions']['p1']['original_LM_minus_LF']), ('P1 Mistral', ev['change_distributions']['p1']['current_LM_minus_LF']), ('P2去字段', ev['change_distributions']['p2']['current_LM_minus_LF'])]
    for name, d in distributions:
        add(f"| {name} | {d['improved']} | {d['worsened']} | {d['unchanged']} | {d['mean_improvement_when_improved']:+.4f} | {d['mean_change_when_worsened']:+.4f} |")
    add('原Qwen有90/840人NDCG改变，损失来自稀疏尾部；Mistral改善人数多于恶化人数，但恶化幅度更大，不能写成多数用户变差。')
    add('原Qwen的top10命中转移（新增/丢失）：LM vs LF=8/24，LF vs L0=19/7，LM vs L0=11/15。')
    for setting in ('p1','p2'):
        for comparison, d in ev['hit_transitions'][setting].items():
            add(f"{setting} {comparison}：新增{d['gained']}、丢失{d['lost']}。")
    add('\nCF命中分层与目标域分层（解释性，不能替代全体主结果）：')
    add('原Qwen CF命中326人LM−LF约−.02025；未命中514人约−.00213。')
    for setting in ('p1','p2'):
        for dimension in ('cf_hit_strata_exploratory','by_target_domain'):
            for group, d in ev[dimension][setting].items():
                if isinstance(d, dict) and 'comparisons' in d:
                    e = d['comparisons']['current_LM_minus_LF']['ndcg10']
                    add(f"{setting} {dimension} {group}，n={d['n_users']}，LM−LF：{raw_effect(e)}。")
    add('P1/P2的CF未命中子组可见摘要相对raw的正向95%区间，这是需要保留的异质性线索，不可选择性隐藏，也不是全体摘要受益或预先可识别受益用户的证明。域子组区间更宽，不能将合并总体的+0.01上界推广到每个域。')
    add('\n敏感性：')
    add('原无效输出L0/LF/LM/LD为3/3/3/2；P1为6/2/4；P2为3/1/5。3个writer格式失败，连同donor影响共6人。原共同有效子集831人；P1为822人、P2为827人；无摘要回退均834人。')
    for name, d in ev['sensitivities']['original'].items():
        s = d['analysis']
        add(f"原{name} n={s['users']}：J {raw_effect(s['effects']['J'])}；LM−LF {raw_effect(s['effects']['LM-LF'])}；LM−L0 {raw_effect(s['effects']['LM-L0'])}。")
    for setting in ('p1','p2'):
        primary = 'current_LM_minus_LF' if setting == 'p1' else 'interaction_LM_minus_LF'
        for name, d in ev['sensitivities'][setting].items():
            if name == 'main':
                continue
            add(f"{setting} {name} n={d['n_users']}：主比较同名敏感性 {raw_effect(d['comparisons'][primary]['ndcg10'], 'ci97_5')}；LM−L0 {raw_effect(d['comparisons']['current_LM_minus_L0']['ndcg10'])}。")
    add('主要判断不依赖这些回退处理；受限子集改变了分析总体，不能当作新增独立主检验。')
    add('\nAI辅助审查：原方案抽样30改善/30恶化/30不变，再加入全部6个own-or-donor fallback用户去重，共95例（不变组35例）。两份审查在分开上下文中不见排序结果及对方标签，原始证据和分歧保留。')
    add('| 标签 | AI A明确存在/U | AI B明确存在/U | 两份共同标记存在 |\n|---|---:|---:|---:|')
    ai = ev['ai_review']
    for field, values in ai['agreement'].items():
        a = ai['per_reviewer']['A'][field]['counts']; b = ai['per_reviewer']['B'][field]['counts']
        add(f"| {field} | {a['1']}/{a['U']} | {b['1']}/{b['U']} | {values['both_clear_present']} |")
    add('改善组共同矛盾标记6/30、恶化组5/30；型号/规格遗漏分别29/30与30/30、日期遗漏28/30与28/30。这里只是按原Qwen结果分层的描述，不能估计未经加权的全队列错误率，不能排除信息损失，也不能证明遗漏引发下降。两次AI判断仍可能共享模型偏差，未进行独立人工事实核查。')
    add('\n分析与论点修订：')
    add('保留：在这些固定候选排序条件下，没有观察到摘要相对raw的优势；原Qwen的负差真实，固定融合也下降。收窄：跨reader仅方向一致，Mistral主复验未确认摘要劣势；也没有确认其差距与Qwen显著不同。新增：Mistral raw−L0本身为负，且其相对Qwen的增量交互为−.01382、95%CI[−.02196,−.00595]，提供了源域信息使用随reader变化的解释性证据。')
    add('P2使L0/LF/LM绝对NDCG分别下降约.0733/.0650/.0630，却没有确认摘要−raw差距的改变。故“模型依赖CF字段”与“CF字段解释摘要差距”是不同结论。不能因为前者成立而宣称后者成立。')
    add('原LM−LD接近零的区间限制了该reader中可检测到的身份匹配收益，但没有证明所有用户信号被忽略；BM−BD区间还包含约+.01。λ=0说明当前开发集网格未选择文本融合，不证明文本没有信息。')
    add('\n文献与论点比对（详细7篇见literature_comparison.csv及literature_claim_boundaries.txt）：')
    add('LIPA是最接近的反向证据：出版社摘要报告Movies→Books、无目标用户历史的review/profile检索，summary相对raw的NDCG/MAP约20–23%相对提升，Recall@10 .487对.387。仅摘要可核查，全文访问受限；不能宣称已核实预算匹配、CF基线或用户/物品摘要各自贡献。它说明画像可能在另一种输入与cold-start retrieval条件下有效，既不反驳本固定池结果，也不能被本结果推翻。定位：Abstract。https://www.sciencedirect.com/science/article/pii/S1110866526000988')
    add('BLUE提供正文可核实的直接对照：Table 2固定encoder，Books All History/Profile的NDCG@10为.134/.291（BLUE Profile）；profiler经reward训练，测试域用户历史仍存在且达20–1000条，zero-shot是模型/领域适配意义，不是零目标历史。等token预算未确认。不能说已有文献都没有summary/raw对照。定位：§3.1–3.2、Table 2、Appendix E/H。https://arxiv.org/html/2605.06981v1')
    add('PAMO的50候选与强平台baseline使其有方法参照意义，但跨平台历史遮蔽与agent训练不是摘要替换raw。LLM4CDSR/LLM-EDT/PerCDR的画像模块消融主要是训练框架证据。UPR复现比较profile/raw，但各配置分别微调，不是固定reader权重。对应章节、表号及修正均在7篇对照表中；不比较跨论文绝对指标高低。')
    add('\n限制：两个相关领域；单一Qwen writer、一个encoder和一个SVD CF家族，两个约7B reader；同一用户/摘要/候选重复使用；源域最多6条正向商品事实且无评论，完整时期的元数据及positive-only/5-core预处理限制外推；注入正样本的50候选排序，无端到端评估。自然CF top50仅覆盖33/840=3.93%，不能把本排序收益直接当作检索或线上推荐收益。P2保留CF顺序；AI审查不是人工真值；原全局服务日志未独立核对；多项解释性比较没有全局多重校正。')
    add('技术恢复只更改显存准入与经独立位级复制校验的跨GPU传输路径，未改变科学参数；所有失败尝试保留排除。标准NDCG单正例第2名为1/log2(3)≈.63093，第3名为.5；旧文字例子若把第2名写为.5应纠正，不影响已通过独立核对的指标计算。')
    add('\n结论：在所测试的跨域候选排序任务中，源域摘要没有显示出相对原始事实的排序优势；两个保留CF字段的reader均没有显示摘要相对无源域输入的收益，其中Mistral的摘要和raw均导致下降。CF字段消融和AI内容审查尚未解释摘要差距。论文应定位为有明确条件的收益边界，不声称文字记忆普遍无效、跨模型劣势已经确认或机制已被识别。')
    add('\n后续实验仅作为建议，未自动启动：若继续检验H1，在P2基础上只将候选顺序改为固定伪随机顺序，保持同一840人、F/M、候选、Qwen、解码和输出规则，运行L0/LF/LM共2,520次reader、0 writer。预注册关注相对P2的LM−LF配对交互及LM−L0；若CF顺序是差距来源，预期差距向零收缩；若交互区间足够窄且排除+.01的收缩，则削弱具有实质幅度的顺序解释。宽区间跨零不构成推翻。该实验仍不能单独辨识信息损失与格式效应。写boundary论文不以继续实验为前提。')

    add('\n### E. 一句话回答')
    add('当前最值得继续区分的是CF先验（尤其仍保留的顺序）与弱源域信息的交互，而非已证实的摘要失真；LIPA仅在另一种评论驱动的cold-start检索设置提供正向摘要对照证据；若继续做机制实验，最小且接续现有控制的是只随机化P2候选顺序的2,520次reader实验，但当前可以先写条件性收益审计论文。')
    add('\n可复核文件：')
    for name in ('completed_evidence.json','completed_means.csv','completed_effects.csv','independent_completed_audit.json','bootstrap_implementation_audit.json','reader_effects.png','reader_effects.pdf','literature_comparison.csv','literature_evidence_verified.json'):
        add(str(R / name))

    report = R / 'conclusions_and_claim_comparison.txt'
    with report.open('x') as f:
        f.write('\n'.join(lines) + '\n')
    with (R / 'claim_comparison.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['original_claim','decision','evidence','limits'])
        w.writerows(claims)
    new_json(R / 'final_interpretation_provenance.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'report_sha256': sha(report), 'generator_sha256': sha(Path(__file__)),
        'evidence_sha256': sha(R / 'completed_evidence.json'),
        'audit_sha256': sha(R / 'independent_completed_audit.json'),
        'claim_comparison_sha256': sha(R / 'claim_comparison.csv'),
        'literature_comparison_sha256': sha(R / 'literature_comparison.csv'),
        'additional_model_calls': 0,
        'limitations_preserved': ['conditional_ranking','not_independent_users','AI_not_human','mechanisms_unresolved','primary_replication_inconclusive'],
    })
    status = {
        'schema': 'memory-boundary-completed-status-v1',
        'updated_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'all_authorized_experiments_and_analysis_completed',
        'p1': {'completed': 2520, 'planned': 2520, 'invalid': 12, 'active_execution': str(RUN / 'p1_reader_replication/ACTIVE_EXECUTION.json'), 'receipt': str(RUN / 'p1_reader_replication/recovery_v2/FINISHED.json')},
        'p2': {'completed': 2520, 'planned': 2520, 'invalid': 9, 'receipt': str(RUN / 'p2_cf_fields/FINISHED.json')},
        'ai_review': {'completed': True, 'cases': 95, 'reviews': 2, 'human_annotation': False, 'receipt': str(RUN / 'human_review/AI_REVIEW_STATUS.json')},
        'independent_audit_passed': True, 'metric_mismatches': 0,
        'conclusions': str(report), 'evidence': str(R / 'completed_evidence.json'),
        'historical_failure_status_preserved': True,
        'original_global_server_log_reconciliation': False,
        'new_optional_experiments_started': False,
    }
    new_json(R / 'completion_status.json', status)
    new_json(RUN / 'STATUS.json', status)
    print(json.dumps({'report': str(report), 'claims': len(claims), 'status': status['status']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

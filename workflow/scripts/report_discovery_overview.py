#!/usr/bin/env python3
"""Build a compact research decision report from immutable experiment artifacts."""
import html
import json
from pathlib import Path

ROOT = Path('reports/discovery_v3')


def read(path):
    return json.loads(Path(path).read_text())


def table(rows, columns):
    result = '<table><thead><tr>' + ''.join('<th>'+html.escape(k)+'</th>' for k in columns) + '</tr></thead><tbody>'
    for row in rows:
        values = [row.get(k, '') for k in columns]
        result += '<tr>' + ''.join('<td>'+html.escape(f'{v:.4f}' if isinstance(v, float) else str(v))+'</td>' for v in values) + '</tr>'
    return result + '</tbody></table>'


def main():
    audit = read(ROOT/'llm/audit.json')
    assert audit['complete'] and audit['logical_new_reader_rows'] == 1920
    summaries = [r for r in read(ROOT/'llm/summary.json') if r['cohort'] == 'all']
    backend = [r for r in read(ROOT/'backend/summary.json') if r['cohort'] == 'all782' and r['stratum'] == 'all']
    wanted = {'cf_recentall_rating', 'content_source_a0', 'content_source_a1', 'sasrec_target_only_recent3',
              'sasrec_target_only_recentall', 'sasrec_stale1_timestamp_groups', 'rrf60_cf_sasrec'}
    backend = [r for r in backend if r['condition'] in wanted]
    claims = [
        {'direction': '文字记忆作为工具故障的冗余证据', 'verdict': '本轮不支持',
         'evidence': 'D1 的记忆恢复差中差均未通过多重比较校正；lag180 并未造成总体直接排序退化。wrong-user 是人工压力测试，不能推断实际故障率。',
         'next': '暂不扩展成主方法。若未来有真实状态更新日志，再研究同步失效和廉价状态修复基线。'},
        {'direction': '工具接口中顺序、分数、内容的交互', 'verdict': '目前最有信息量的机制方向，尚非新方法结论',
         'evidence': '追加等token控制中，7B AB真实候选描述NDCG 0.3622，占位0.2550，差值0.1072；post-scan 44项Holm p=0.0462。该配置的差异不能仅由总输入长度解释。正确描述相对错配描述的质量收益、跨reader及整体交互仍未确认。',
         'next': '在新的用户/模型上冻结顺序来源×分数来源×内容对齐矩阵；检验直接交互，比较零LLM排序及固定融合，避免把输出敏感性称为语义收益。'},
        {'direction': '近期证据与历史容量的区别', 'verdict': 'Amazon SASRec 上有证据；独立 MovieLens 全目录尚未确认',
         'evidence': '782 请求中 latest3−earliest3：采样 NDCG +0.2067，全目录 +0.0086；全目录 Holm24 p=0.0286。匹配已知事件数且不重叠子组仍有差异。SVD/content 没有同等稳定现象。',
         'next': 'MovieLens121用户全目录 latest3−earliest3 仅+0.0101，CI跨0；不能作为跨数据集主张。不把最近3条与完整历史点估计接近解释为已证明等价。'},
        {'direction': '负反馈是否应该变成类别排除规则', 'verdict': '观察到过度概括风险，尚无新算法证据',
         'evidence': '374 个有1–2分历史的请求中，296个也在同粗类别给过高分。64人96个预查询特征交互均未通过整体Holm。',
         'next': '若继续，应获取具体评论理由或方面级标签，检验事件级与类别级拒绝的差异，不能用低分品类代替用户约束。'},
    ]
    decision = {'scope': 'Exploratory discovery; old Amazon782/64 remain development data.',
                'logical_new_reader_rows': audit['logical_new_reader_rows'],
                'physical_new_reader_calls': audit['new_physical_reader_calls'],
                'directions': claims,
                'candidate_title': 'When Does Candidate Text Help? Separating Semantic Evidence from Ranking Priors in Tool-Augmented Recommendation',
                'title_status': 'Working question only; no established universal memory-efficiency or semantic-complementarity claim.',
                'next_confirmation': 'Freeze one primary interaction on disjoint users and an additional model family before inspecting outcomes; use full catalog retrieval diagnostics and zero-LLM baselines.'}
    (ROOT/'research_decision.json').write_text(json.dumps(decision, indent=2, ensure_ascii=False)+'\n')
    body = '''<!doctype html><meta charset="utf-8"><title>Discovery v3: evidence and scope</title>
    <style>body{max-width:1250px;margin:36px auto;padding:18px;font:15px/1.65 system-ui;color:#183042}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:13px}th,td{padding:8px;border-bottom:1px solid #d9e1e6;text-align:left;vertical-align:top}th{background:#edf2f6}pre{padding:16px;background:#eff3f6;white-space:pre-wrap}img{max-width:100%}a{color:#176fa3}</style>
    <h1>继续寻找创新方向：实验发现与论文范围</h1>
    <p>本轮完成43个离线状态/融合设置、12个新旧证据控制状态和两种LLM的21格机制主矩阵，并追加4格等token占位条件。共新增2,432条逻辑LLM结果，缓存去重后2,388次实际调用；新增reader输入2,005,182、输出145,668 tokens，新增writer调用为0。所有旧Amazon请求均属开发数据。另有121个独立MovieLens用户的28格后端pilot。</p>
    <p><strong>结论：</strong>不宜继续预设“文字与行为记忆普遍互补”。当前更值得推进的是候选内容与工具排名先验之间的交互，以及近期证据价值的后端依赖。已有结果支持问题的重要性，尚不能承诺通用收益或首创性。</p>'''
    body += table(claims, ['direction', 'verdict', 'evidence', 'next'])
    body += '<h2>固定候选下的LLM机制矩阵</h2><p>本轮系统是固定工具访问加LLM重排，没有学习自主工具调用策略；请求未包含真实采集的即时自然语言约束。交互目标是真实记录，但wrong状态、描述错配和占位条件是人工干预。下次交互预测不等同于满意度：目标可能是低评分，未观测候选也不是已验证的不喜欢。</p><p>D1 使用同一随机显示顺序，状态 clean/lag180/wrong × 无记忆/近期事实/摘要。D2 无个人文字记忆，A=SVD、B=SASRec，首字母为显示顺序来源、次字母为分数来源。不同实验的显示顺序不同，不能直接相减归因。</p>'
    body += table(summaries, ['reader','method','users','ndcg_at_10','recall_at_10','input_tokens','output_tokens','memory_build_tokens','memory_update_tokens'])
    body += '<p>工具返回进入输入的tokens已计入。摘要构建/更新成本为部署逻辑成本，旧摘要本轮复用；D1事实不调用writer。D2 omitted 平均输入391 tokens，aligned/permuted为939.109；全部输出61 tokens。不能把去掉内容的成本下降单独视为质量相同。</p>'
    body += '<p><a href="llm/results.html">完整LLM均值、CI、全部对比和成本</a> · <a href="llm/audit.json">执行审计</a> · <a href="semantic/frozen_llm_audit.json">独立重建审计</a> · <a href="semantic/frozen_llm_metrics_audit.json">4992项指标重算断言</a></p><img src="llm/figures/d2_semantic_effects.png" alt="Candidate metadata interventions">'
    follow = ROOT/'llm/metadata_interaction_followup.json'
    if follow.exists():
        body += '<h3>看完主矩阵后追加的直接交互检验</h3><p>以下属于post-scan独立8项检验，不纳入或替换原124项家族。7B删去描述相对于保留描述的crossed−matched差中差为−0.0730，95% CI [−0.1247,−0.0288]，Holm8 p=0.0172；描述错配的对应交互仍不确定。删去描述同时改变token长度，因此这仅支持接口内容条件的交互，不证明正确语义对齐的作用。</p><p><a href="llm/metadata_interaction_followup.json">全部8项交互</a> · <a href="llm/d1_secondary_baseline_challenges.json">文字记忆对直接工具的配对挑战</a></p>'
    body += '<h3>最后追加：等token占位</h3><p>512条新增结果均完成。候选ID、顺序、分数和每行在实际提示中的token贡献保持不变，将商品描述替成固定unknown占位；每请求完整chat输入与aligned逐个精确相等，平均939.109输入+61输出。裸描述token数受换行BPE边界影响，按实际提示内贡献匹配，不声称裸描述编码也完全相等。该条件是人工格式干预，不是自然元数据；它仍保留原描述长度线索，unknown也有语义，不能称完全无信息。</p><p><strong>本组唯一通过44项Holm的简单比较：</strong>7B AB真实描述NDCG=0.362225，占位=0.255049；padded−aligned=−0.107176，95% CI [−0.176984,−0.046414]，Holm44 p=0.046198。该特定配置的差异不能仅由总输入长度解释；这是在旧64人和先前突出配置上的事后诊断，需要新用户验证。</p><p>7B的crossed−matched在padded相对aligned时差中差为−0.0567，未校正95% CI [−0.0994,−0.0163]，但本次44项Holm p=0.4644；3B区间跨0。与omitted的对应交互也未得到校正后证据。等长控制尚不能将先前的交互提升为已证实的语义机制；真实描述错配实验也未确认正确对齐带来稳定质量收益。</p><p><a href="length_control/results.html">全部等长条件、简单效应和交互</a> · <a href="length_control/audit.json">逐请求等长及执行审计</a> · <a href="length_control/contrasts.json">完整44项比较</a></p>'
    body += '<h2>更大开发集与全目录边界</h2><p>782目标来自658用户；置信区间按用户聚类。sampled50含注入目标和49个随机负候选，与完整目录检索有很大难度差异。全目录是判断可部署性的必要边界。</p>'
    body += table(backend, ['condition','pool','targets','ndcg_at_10','recall_at_10'])
    body += '<p><a href="backend/results.html">完整43格离线报告及复跑命令</a> · <a href="backend/freshness_controls/contrasts.json">匹配新旧历史对比</a> · <a href="semantic/results.html">语义与用户组完整探索</a> · <a href="semantic/new_data_audit/results.html">独立数据盘点</a> · <a href="semantic/target_rating_sensitivity/results.html">按留出评分的事后诊断</a></p><p>64请求有48个高分目标、16个≤3分目标。仅看高分目标，7B加文字后的点估计仍低于对应直接工具；因此低评分目标不足以解释整体负结果。该诊断使用留出标签，只能解释评价边界，不能用来选择用户或部署路由。</p>'
    ml = ROOT/'movielens100k'
    if (ml/'DONE').exists():
        body += '<h2>独立 MovieLens pilot</h2><p>从原始100,000条1–5分评分重建时序协议；1998-01-01全局训练边界与稳定hash评估用户在模型拟合前冻结。121个评估用户全部排除协同训练；训练42,014条评分、414用户、warm目录1,453电影。目标是首个满足严格前缀≥5、singleton时点和warm条件的交互，可跳过不满足条件的时点，并非所有人的首未来交互。评分时间并非已核实的观看时间。</p><p>SASRec全目录latest3 NDCG=0.0776，earliest3=0.0675，差值CI [−0.0295,0.0504]；latest3相对stale1的CI也跨0。SVD的latest3=0.0964低于earliest3=0.1254。采样50池的一项Recall提升不能替代全目录复现。该外部pilot尚未确认Amazon中的近期证据现象；121用户的宽区间也不能证明效应不存在。signed反馈编码未见全目录稳定增益，但这只是固定后端的查询状态编码，不能推断负反馈无价值。</p><p><a href="movielens100k/results.html">全部28格、反馈比较及复跑命令</a> · <a href="movielens100k/verification.json">独立CPU核验</a> · <a href="movielens100k/protocol.json">评分前冻结的协议</a></p>'
    body += '<h2>下一轮可用的跨域数据</h2><p>Amazon23 Industrial_and_Scientific与Office_Products有10,901个原生共同用户；当前正反馈过滤版本的原生ASIN无交集，逐域原始metadata样本与processed ID逐字对齐。2021-01-01自然截止下，两方向分别有5,035与5,122个用户同时满足目标严格前缀、唯一首未来时点、可用来源历史；最终排除训练用户及warm资格后还需重算。仅为数据覆盖，不是新模型结果；属于同平台跨域。<a href="semantic/new_data_audit/native_id_verification.json">原ID及覆盖核验</a></p>'
    body += '<h2>相关工作与创新边界</h2><p><a href="https://arxiv.org/html/2601.22543">SCaLRec</a>研究过期语义状态及校准；<a href="https://arxiv.org/html/2605.07129">RRCM</a>研究协同和元数据双记忆访问；<a href="https://arxiv.org/html/2506.14086">InsertRank</a>已研究分数注入、归一化与顺序扰动。因此不能将这些宽泛概念作为创新点。可争取的贡献是带零LLM基线的因子归因和可复现边界；仍需独立复现。<a href="novelty.json">完整近邻文献审计</a></p>'
    body += '''<h2>可复跑命令</h2><p>在现有4卡pod的 /home/user/agent4rec 下执行；复用已冻结的真实数据、模型和旧基线，不新建pod。使用新输出目录保护原始结果。</p><pre>bash scripts/reproduce_discovery_v3.sh runs/discovery_v3_replication/llm
# 四个 shard/DONE.json 出现后：
PYTHONPATH=.vendor /home/user/.conda/envs/bias/bin/python scripts/report_discovery_v3.py --prepared runs/discovery_v3_replication/llm/prepared --run-dir runs/discovery_v3_replication/llm --output runs/discovery_v3_replication/report
# 对本轮原始产物独立重建审计：
/home/user/.conda/envs/bias/bin/python scripts/verify_discovery_v3_semantics.py
# 重新生成这份决策报告：
python scripts/report_discovery_overview.py</pre>
    <p>等token追加实验可独立复跑，仍在现有4卡pod的repo根目录；下述新目录须未使用。先prepare，再launch，等四个DONE.json后执行report：</p><pre>/home/user/.conda/envs/bias/bin/python scripts/prepare_discovery_length_control.py --source runs/discovery_v3/llm/prepared --output runs/discovery_v3/length_control_replication/prepared
bash scripts/launch_discovery_v3.sh runs/discovery_v3/length_control_replication
PYTHONPATH=.vendor /home/user/.conda/envs/bias/bin/python scripts/report_discovery_length_control.py --run-dir runs/discovery_v3/length_control_replication --baseline-report reports/discovery_v3/llm --output reports/discovery_v3/length_control_replication --bootstrap-replicates 4000</pre>
    <h2>下一篇短文应如何收窄</h2><p><em>When Does Candidate Text Help? Separating Semantic Evidence from Ranking Priors in Tool-Augmented Recommendation</em> 可作为待验证的问题型标题。先在不重叠用户及另一模型家族上固定一个主要交互；保留全目录检索、直接工具及固定融合基线。若交互不能复现，应保留为审计与负结果短文，不回填“普遍提升推荐质量或降低等质量成本”的结论。</p>'''
    (ROOT/'research_status.html').write_text(body)
    print(json.dumps({'report': str(ROOT/'research_status.html'), 'directions': len(claims), 'llm_rows': len(summaries)}))


if __name__ == '__main__':
    main()

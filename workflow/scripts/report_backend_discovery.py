#!/usr/bin/env python3
"""Readable, complete offline discovery report; no best-cell selection."""
import argparse,html,json
from pathlib import Path

def table(rows,cols):
    esc=lambda x:html.escape(f'{x:.5f}' if isinstance(x,float) else str(x))
    return '<table><tr>'+''.join('<th>'+esc(c)+'</th>' for c in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(r.get(c,''))+'</td>' for c in cols)+'</tr>' for r in rows)+'</table>'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/backend');a=p.parse_args();out=Path(a.output)
    read=lambda f:json.loads((out/f).read_text())
    summary=[r for r in read('summary.json') if r['cohort']=='all782' and r['stratum']=='all']
    contrasts=[r for r in read('contrasts.json') if r['cohort']=='all782' and r['stratum']=='all']
    fresh=[r for r in read('freshness_controls/contrasts.json') if r['cohort']=='all782' and r['stratum']=='all']
    priorities=[dict(priority=1,mechanism='When text conflicts with tool priors',test='Freeze candidate order source × score source × candidate text alignment, include direct stronger backend and fixed fusion. Use disjoint users.',boundary='RRF(SVD,SASRec) loses to SASRec on782; a reader beating the weak tool alone does not establish unique LLM value.'),
        dict(priority=2,mechanism='Fresh evidence versus stale sequence state',test='Only if pursuing a temporal mechanism: compare fresh facts with cheap backend state update and full fresh tool, preserving candidates.',boundary='Amazon SASRec recent vs earliest signal persists at matched lengths; MovieLens121 fullcatalog does not confirm it. Recency itself is established sequence-model behavior, not a novelty claim.'),
        dict(priority=3,mechanism='Source-history count imbalance',test='If cross-domain scope retained, freeze source-weight and per-domain mean baselines; test prequery moderation on new users.',boundary='Raw-sum content source history hurts at alpha1/2; semantic cosine does not establish a useful gate. Source mixing scan is exploratory and all alpha settings must remain visible.')]
    decision=dict(scope='Exploratory Amazon development scan, not heldout confirmation.',priorities=priorities,
        main_boundaries=['Recent3 and full history similar point estimates are not an equivalence test.','Freshness effects depend on backend and dataset.','Negative signed query weights do not improve all systems; next-review prediction is not satisfaction prediction.','Sampled50 target injection is much easier than fullcatalog retrieval.'],
        zero_llm_baselines_required=['fresh state direct backend','frozen stronger backend','fixed RRF/minmax fusion when two tool signals are visible'])
    (out/'research_priorities.json').write_text(json.dumps(decision,indent=2)+'\n')
    body='''<!doctype html><meta charset="utf-8"><title>Backend discovery v3</title><style>body{font:15px/1.65 system-ui;max-width:1250px;margin:40px auto;padding:16px;color:#183042}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}th,td{padding:7px;border-bottom:1px solid #dce3e7;text-align:left;vertical-align:top}th{background:#eef3f6}pre{white-space:pre-wrap;background:#eef3f6;padding:16px}</style><h1>后端机制扫描：全体结果与边界</h1>
    <p>同782个已观察开发目标、658用户；43个有限设置在计算新结果前登记。涵盖来源域权重、历史窗口、反馈权重、陈旧状态和固定排名融合。模型训练与评估队列不变，没有LLM调用。原validation/test标签均按开发分组报告，不能冒充新的独立测试。</p>
    <p>最清楚的信号是<strong>Amazon SASRec对近期证据的依赖</strong>，而非所有记忆模型都需要更多历史。额外新旧历史对照是在看到43格扫描后提出；匹配历史长度与去除空陈旧状态后仍有部分差异。独立MovieLens全目录pilot未确认这一跨数据集规律，详见<a href="../movielens100k/results.html">完整外部pilot及反例</a>。</p>
    <p>来源域加入的效果依赖后端：content直接累加来源历史会降低采样质量，强SASRec与弱SVD之间的固定RRF也可能降低强模型质量。不能从任一最佳权重或事后子组推导通用门控策略。主scan180项Holm；新鲜度后续24项另校正；子组仍为探索性。</p><h2>下一步机制优先级</h2>'''
    body+=table(priorities,['priority','mechanism','test','boundary'])
    body+='<h2>全部43状态均值</h2>'+table(summary,['condition','pool','targets','users','ndcg_at_10','recall_at_10'])
    body+='<h2>全部主扫描对比</h2>'+table(contrasts,['left','right','pool','ndcg_at_10_delta','ndcg_at_10_ci95','ndcg_at_10_p_holm_all_primary','recall_at_10_delta','recall_at_10_ci95','recall_at_10_p_holm_all_primary'])
    body+='<h2>扫描后追加的新鲜度控制</h2>'+table(fresh,['left','right','pool','ndcg_at_10_delta','ndcg_at_10_ci95','ndcg_at_10_p_holm_all_primary','recall_at_10_delta','recall_at_10_ci95','recall_at_10_p_holm_all_primary'])
    body+='''<h2>可信范围与复跑</h2><p>目标包含低评分下一条评论，不能解释为满意度。Amazon沿用全期5-core预处理及未定年元数据。warm目录来自严格截止前训练；所有评估用户排除协同训练；查询状态仅用严格前缀。所有窗口使用相同完整个人历史排除已见候选。SASRec最大50个已知item，过去时间并列按item ID排序，不将同刻事件当作先后预测标签。</p><p><a href="registered_grid.json">原扫描登记</a> · <a href="verification.json">169282项扫描核验</a> · <a href="freshness_controls/verification.json">新增状态CPU重算核验</a> · <a href="summary.csv">全部组均值CSV</a> · <a href="contrasts.csv">全部组比较CSV</a></p><pre>PY=/home/user/.conda/envs/bias/bin/python
OUT=reports/discovery_v3/backend_replication
$PY scripts/discover_backend_patterns.py --phase register --output "$OUT"
# 现有空闲GPU0或改--device cpu；长作业应在持久终端/nohup中运行
CUDA_VISIBLE_DEVICES=0 $PY scripts/discover_backend_patterns.py --phase run --output "$OUT" --device cuda:0
$PY scripts/verify_backend_patterns.py --output "$OUT"
$PY scripts/discover_freshness_controls.py --phase register --source-scan "$OUT" --output "$OUT/freshness_controls"
CUDA_VISIBLE_DEVICES=0 $PY scripts/discover_freshness_controls.py --phase run --source-scan "$OUT" --output "$OUT/freshness_controls" --device cuda:0
$PY scripts/verify_freshness_controls.py --output "$OUT/freshness_controls"
$PY scripts/report_backend_discovery.py --output "$OUT"</pre>'''
    (out/'results.html').write_text(body);print(out/'results.html')

if __name__=='__main__':main()

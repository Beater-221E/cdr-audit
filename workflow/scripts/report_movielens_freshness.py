#!/usr/bin/env python3
"""Render frozen pilot plus explicitly post-outcome feedback comparisons."""
import argparse,html,json,math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

def table(rows,cols):
    esc=lambda v:html.escape(f'{v:.5f}' if isinstance(v,float) else str(v))
    return '<table><tr>'+''.join('<th>'+esc(c)+'</th>' for c in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(r.get(c,''))+'</td>' for c in cols)+'</tr>' for r in rows)+'</table>'

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/movielens100k');a=p.parse_args();out=Path(a.output)
    read=lambda f:json.loads((out/f).read_text())
    protocol=dict(status='Post-outcome secondary contrasts; all feedback states were frozen and scored in original grid.',registered_utc=datetime.now(timezone.utc).isoformat(),
        comparisons=[dict(left=b+'_all_'+f,right=b+'_all_rating') for b in ['cf','content'] for f in ['ignore','signed']],
        family='All4 comparisons x2metrics=Holm8 separately per pool; no best configuration selection.',
        motivation='Parent requested full feedback-encoding summary after seeing freshness main contrasts; this is not a new prespecified confirmation.')
    if not (out/'feedback_followup_protocol.json').exists():(out/'feedback_followup_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    protocol=read('feedback_followup_protocol.json')
    saved=np.load(out/'metric_tensor.npz');data=saved['metrics'];names=saved['conditions'].tolist();ci={n:i for i,n in enumerate(names)}
    n=data.shape[1];weights=np.random.default_rng(20261107).multinomial(n,np.full(n,1/n),size=5000)/n
    rows=[]
    for comp in protocol['comparisons']:
        for pooli,pool in enumerate(['full_catalog','sampled50']):
            row=dict(**comp,pool=pool,users=n)
            for j,f in enumerate(['ndcg_at_10','recall_at_10']):
                d=data[ci[comp['left']],:,pooli,j]-data[ci[comp['right']],:,pooli,j];se=d.std(ddof=1)/np.sqrt(n)
                row[f+'_delta']=float(d.mean());row[f+'_ci95']=np.quantile(weights@d,[.025,.975]).tolist()
                row[f+'_p_unadjusted']=math.erfc(abs(float(d.mean()))/se/math.sqrt(2)) if se>0 else 1.
            rows.append(row)
    for pool in ['full_catalog','sampled50']:
        fam=[(r,f,r[f+'_p_unadjusted']) for r in rows if r['pool']==pool for f in ['ndcg_at_10','recall_at_10']];maximum=0.
        for rank,(r,f,pval) in enumerate(sorted(fam,key=lambda x:x[2])):
            maximum=max(maximum,min(1.,pval*(len(fam)-rank)));r[f+'_p_holm8']=maximum
    (out/'feedback_followup.json').write_text(json.dumps(rows,indent=2)+'\n')
    summary=[r for r in read('summary.json') if r['group']=='all'];primary=[r for r in summary if r['condition'].endswith('_rating') or r['condition'].startswith('sasrec')]
    feedback=[r for r in summary if '_all_' in r['condition']]
    contrasts=[r for r in read('contrasts.json') if r['group']=='all']
    body='''<!doctype html><meta charset="utf-8"><title>MovieLens100k freshness pilot</title><style>body{font:15px/1.6 system-ui;max-width:1200px;margin:40px auto;padding:16px;color:#183042}table{border-collapse:collapse;font-size:13px;width:100%;margin:20px 0}td,th{padding:7px;border-bottom:1px solid #dce3e7;text-align:left}th{background:#eef3f6}pre{white-space:pre-wrap;background:#eef3f6;padding:16px}</style><h1>MovieLens100k：独立的新鲜度边界检验</h1>
    <p>121用户/121目标；训练42,014条评分、414用户；warm目录1,453电影。1998-01-01 UTC训练截止与stable-hash留出用户在任何模型拟合前冻结。全部heldout用户排除训练；选择首个符合singleton时间戳、至少5条严格前缀、warm且未见目标的未来记录，可跳过不合资格的时点。评分时间不等于观看时间。</p>
    <p><strong>全目录主评估没有确认Amazon上的强新鲜度效应。</strong> SASRec近期3与早期3的NDCG差为+0.01014，95% CI [−0.02945,0.05038]；相对删除最新时间戳组的其余历史差为+0.02059，CI [−0.02308,0.06523]。SVD近期3的点估计低于早期3。该pilot未事先做功效设计，置信区间较宽，不能解释为各状态等价或证明没有效应。</p>
    <p>SASRec使用与Amazon相同64维/2层配置，独立重训，训练用户内部95目标选择20epoch（达到预定上限），随后重训全部10,380训练窗口。评估用户未参与选择。所有28个固定状态均报告，没有按外部结果选择模型或反馈方式。没有LLM调用。</p><h2>完整主要状态均值</h2>'''
    body+=table(primary,['condition','pool','users','ndcg_at_10','recall_at_10'])
    body+='<h2>预定主比较</h2><p>每个池分别6对比×2指标Holm12；fullcatalog为主，sampled50仅诊断。置信区间为5,000次成对用户bootstrap，未作同时区间校正。</p>'
    body+=table(contrasts,['left','right','pool','ndcg_at_10_delta','ndcg_at_10_ci95','ndcg_at_10_p_holm12','recall_at_10_delta','recall_at_10_ci95','recall_at_10_p_holm12'])
    body+='<h2>反馈编码：全部all历史设置</h2><p>rating使用rating/5正权重；ignore全部权重1；signed使用(rating−3)/2。训练SVD固定为原评分正权重，以下仅改变查询状态编码。SASRec忽略评分大小，因此没有这三种查询权重。低评分事件仍是合法预测目标；这不等同于检验用户满意度。</p>'
    body+=table(feedback,['condition','pool','users','ndcg_at_10','recall_at_10'])
    body+='<h2>看到主要结果后追加的完整反馈比较</h2><p>这些状态本身已预登记；下列ignore−rating、signed−rating的比较是事后提出。每池完整4对比×2指标Holm8，不挑最佳设置。</p>'
    body+=table(rows,['left','right','pool','ndcg_at_10_delta','ndcg_at_10_ci95','ndcg_at_10_p_holm8','recall_at_10_delta','recall_at_10_ci95','recall_at_10_p_holm8'])
    body+='''<h2>核验与复跑</h2><p><a href="protocol.json">评分前冻结协议</a> · <a href="verification.json">独立CPU重算核验</a> · <a href="summary.csv">全部状态/子组均值CSV</a> · <a href="contrasts.csv">完整主要比较CSV</a> · <a href="feedback_followup.json">完整事后反馈比较</a></p><p>在现有normal pod /home/user/agent4rec 执行；先确认GPU0空闲。下列使用新目录，不覆盖已完成结果。</p><pre>PY=/home/user/.conda/envs/bias/bin/python
OUT=reports/discovery_v3/movielens100k_replication
$PY scripts/discover_movielens_freshness.py --phase prepare --output "$OUT"
nohup bash scripts/run_movielens_freshness.sh "$OUT" &gt; "$OUT/process.log" 2&gt;&amp;1 &lt; /dev/null &amp;
# 等待 exit_status=0 和 DONE 后：
$PY scripts/verify_movielens_freshness.py --output "$OUT"
$PY scripts/report_movielens_freshness.py --output "$OUT"</pre>'''
    (out/'results.html').write_text(body)
    print(json.dumps(dict(report=str(out/'results.html'),feedback_means=feedback,feedback_contrasts=rows)))

if __name__=='__main__':main()

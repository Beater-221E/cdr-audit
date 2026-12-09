#!/usr/bin/env python3
"""Generate tables, clustered paired intervals and an exportable budget plot."""
import argparse
from datetime import datetime,timezone
from collections import defaultdict,Counter
import json
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'.vendor'))
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'.mplconfig'))
import numpy as np


def table(rows, fields):
    lines=['| '+' | '.join(fields)+' |','| '+' | '.join(['---']*len(fields))+' |']
    for row in rows:
        def cell(v): return f'{v:.4f}' if isinstance(v,float) else str(v)
        lines.append('| '+' | '.join(cell(row.get(k,'')) for k in fields)+' |')
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--prepared',default='runs/prepared');a=p.parse_args()
    run=Path(a.run); prep=Path(a.prepared)
    rows=json.loads((run/'results.json').read_text());summary=json.loads((run/'summary.json').read_text())
    requests=json.loads((prep/'requests.json').read_text());manifest=json.loads((prep/'manifest.json').read_text())
    qmap={q['id']:q for q in requests}
    config=json.loads((run/'config.json').read_text())
    budgets=sorted({r['budget'] for r in rows if r['budget']})
    cutoff=datetime.fromtimestamp(manifest['global_cutoff_timestamp'],timezone.utc).strftime('%Y-%m-%d UTC')
    candidate_count=manifest['candidate_size']
    main_budget=min(budgets) if budgets else 0
    model_info=(config.get('llm') or {}).get('download_provenance',{})
    # Cluster source-history deltas by person; the paired settings are not independent.
    clusters=defaultdict(lambda:defaultdict(list)); grouped=defaultdict(dict)
    for row in rows:grouped[(row['method'],row['budget'],row['pair_id'])][row['setting']]=row
    for (method,budget,pair),settings in grouped.items():
        if set(settings)!={'target_only','cross_domain'}:continue
        user=qmap[settings['target_only']['request_id']]['user_id']
        for metric in ('ndcg_at_10','recall_at_10'):
            clusters[(method,budget,metric)][user].append(settings['cross_domain'][metric]-settings['target_only'][metric])
    rng=np.random.default_rng(2026);intervals=[]
    for (method,budget,metric),users in clusters.items():
        values=list(users.values());point=np.mean([x for v in values for x in v]);samples=[]
        for _ in range(2000):samples.append(np.mean([x for i in rng.integers(0,len(values),len(values)) for x in values[i]]))
        intervals.append(dict(method=method,budget=budget,metric=metric,cross_minus_target=float(point),ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),independent_users=len(values)))
    (run/'paired_intervals.json').write_text(json.dumps(intervals,indent=2))
    calls=[json.loads(line) for line in (run/'calls.jsonl').read_text().splitlines()] if (run/'calls.jsonl').exists() else []
    cost={stage:{'calls':sum(c['stage']==stage for c in calls),'input_tokens':sum(c['input_tokens'] for c in calls if c['stage']==stage),'output_tokens':sum(c['output_tokens'] for c in calls if c['stage']==stage)} for stage in ('build','update','query')}
    (run/'physical_costs.json').write_text(json.dumps(cost,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,setting in zip(axes,('target_only','cross_domain')):
        by_method=defaultdict(list)
        for s in summary:
            if s['setting']==setting:by_method[s['method']].append(s)
        for method,points in by_method.items():
            # Infeasible queries are not plotted as completed-budget measurements.
            valid=[v for v in points if all(not r['status'].startswith('budget_infeasible') for r in rows if r['method']==method and r['budget']==v['budget'] and r['setting']==setting)]
            valid.sort(key=lambda x:x['total_query_tokens'])
            if valid:ax.plot([v['total_query_tokens'] for v in valid],[v['ndcg_at_10'] for v in valid],'-o',label=method,alpha=.8)
        ax.set(title=setting,xlabel='Measured input + output tokens / request',ylabel='Sampled NDCG@10');ax.grid(alpha=.25)
    axes[-1].legend(fontsize=7,loc='best');fig.suptitle(f'Pilot: {len(requests)//2} targets, {candidate_count} candidates; budgets {budgets}')
    fig.tight_layout();fig.savefig(run/'quality_tokens.png',dpi=180);fig.savefig(run/'quality_tokens.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    for ax,setting in zip(axes,('target_only','cross_domain')):
        for method in sorted({v['method'] for v in summary}):
            points=sorted([v for v in summary if v['setting']==setting and v['method']==method],key=lambda v:v['budget'])
            if not points:continue
            if points[0]['budget']==0:
                ax.plot(budgets,[points[0]['ndcg_at_10']]*len(budgets),'--',label=method,alpha=.8)
            else:
                ax.plot([v['budget'] for v in points],[v['ndcg_at_10'] for v in points],'-o',label=method,alpha=.8)
        ax.set(title=setting,xlabel='Total query input + output token cap',ylabel='Sampled NDCG@10')
        ax.set_xticks(budgets);ax.grid(alpha=.25)
    axes[-1].legend(fontsize=7,loc='best')
    fig.suptitle('Quality under matched query budgets; construction/update costs separate')
    fig.tight_layout();fig.savefig(run/'quality_budget.png',dpi=180);fig.savefig(run/'quality_budget.pdf');plt.close(fig)
    core=[s for s in summary if s['method'] in ('cf_direct','llm_summary','agent_summary_cf') and s['budget'] in (0,main_budget)]
    history=json.loads((run/'by_history.json').read_text())
    corehist=[s for s in history if s['method'] in ('cf_direct','llm_summary','agent_summary_cf') and s['budget'] in (0,main_budget)]
    fields=['method','setting','budget','n','ndcg_at_10','recall_at_10','input_tokens','output_tokens','valid_ranking']
    text='# 真实数据小样本实验记录\n\n'
    text+=f"数据为 Amazon14 Beauty/Toys，同平台跨域；真实共享用户 {manifest['genuine_shared_users']} 人。正式 seed={manifest['seed']}，{len(requests)//2} 个目标 × 两种历史设置，共 {len(requests)} 个请求；固定候选池 {candidate_count}。CF 训练 {manifest['n_train_events']} 条事件，截止时间 {cutoff}，全部排除评测用户。目标是下一次 review，未将低评分虚构为喜欢。\n\n"
    text+=f"所有 LLM 条件使用同一模型：{model_info.get('model_id',config.get('model_path'))}，固定 commit {model_info.get('resolved_commit','unknown')}。解码为 greedy。\n\n"
    text+='## 三组主对照\n\n'+table(core,fields)+'\n\n每条件失败的生成保留在分母中；不补入 CF 推荐，不将缺失输出当作成功。valid_ranking 是得到 10 个合法唯一 ID 的比例。\n\n'
    text+='## 本次结果解读\n\n'
    for setting in ('target_only','cross_domain'):
        condition={v['method']:v for v in summary if v['setting']==setting and v['budget'] in (0,main_budget)}
        if {'llm_summary','agent_summary_cf','cf_direct'} <= set(condition):
            plain,agent,direct=(condition[k] for k in ('llm_summary','agent_summary_cf','cf_direct'))
            saving=1-agent['total_query_tokens']/plain['total_query_tokens']
            text+=f"{setting}：Agent＋摘要＋CF 比摘要组查询 token 少 {saving:.1%}，NDCG 点估计差为 {agent['ndcg_at_10']-plain['ndcg_at_10']:+.4f}；CF 直排相对该 Agent 的 NDCG 差为 {direct['ndcg_at_10']-agent['ndcg_at_10']:+.4f}。\n\n"
        if {'content_direct','cf_direct'} <= set(condition):
            text+=f"同设置内容直排 NDCG={condition['content_direct']['ndcg_at_10']:.4f}，CF 直排 NDCG={condition['cf_direct']['ndcg_at_10']:.4f}。这些对照不能支持把工具收益唯一归因于协同信号。\n\n"
    text+='本次支持继续研究工具压缩候选带来的成本变化，但不构成质量等价检验。Agent 的额外重排和文字记忆的互补价值仍需更大样本及即时自然语言约束组验证；短历史组样本不足以回答稳定性问题。\n\n'
    text+='## 记忆构建与更新成本\n\n'+table(core,['method','setting','build_input_tokens','build_output_tokens','update_input_tokens','update_output_tokens'])+'\n\n构建和更新是一次离线回放：先总结除最后时间批次外的历史，再加入最后一个历史批次。此表按单个记忆状态计算；摊销到 Q 次查询为 (build+update)/Q + query。摘要供多预算和多方法复用。\n\n'
    text+='## 按目标域历史长度分组\n\n'+table(corehist,['method','setting','history_bin','n','ndcg_at_10','recall_at_10','total_query_tokens'])+'\n\n这是经过完整时间段 5-core 筛选的数据中的短历史子集，不等同于无筛选的新用户冷启动。样本很小，分组数字仅用于检查趋势。\n\n'
    text+='## 全部对照\n\n'+table(summary,fields)+'\n\n'
    text+='## 跨域配对差异与不确定性\n\n'+table([v for v in intervals if v['method'] in ('cf_direct','llm_summary','agent_summary_cf') and v['budget'] in (0,main_budget)],['method','budget','metric','cross_minus_target','ci_low','ci_high','independent_users'])+'\n\n95% bootstrap 区间按用户聚类（2000 次）；小样本区间不构成等价性检验，也不能证明相近质量。\n\n'
    text+='## Token 账本\n\n每条结果按该条件完整逻辑执行统计精确 tokenizer token；缓存命中的相同调用使用首次实际调用记录，不重复推理。工具结果及重复上下文已包括在第二次输入中，tool_return_payload_tokens 只是其中一部分，不应再次相加。输出 token 包含 EOS。\n\n本次物理执行成本：\n\n'+table([dict(stage=k,**v) for k,v in cost.items()],['stage','calls','input_tokens','output_tokens'])+'\n\n'
    text+='## 解释边界\n\n解析统一接受完整、无歧义的未加引号候选别名列表（例如 [C01, C02]），只修正格式识别，不补候选或改动顺序。原严格 JSON 解析结果保存在 results_strict.json，修改规则及 parser hash 见 parsing_provenance.json；prompt 和实际 token 始终不变。\n\n主比较是整套记忆访问方式：CF 另外使用了多用户协同先验，工具压缩也降低了进入 LLM 的候选数（固定候选全集到工具前 20）。CF direct 与 Agent 的差异才反映这里的重排贡献。content_direct/agent_summary_content 使用同接口 TF-IDF/LSA 内容 embedding，无协同交互训练；它不是经过大型语义模型编码的强内容基线。Agent 是固定单工具、两次模型调用的受控流程，不能据此主张自主规划收益。\n\n固定预算是整次查询输入+输出的硬上限，构建/更新单列。不同预算若产生完全相同的可见上下文，其点重合；不能把未用完的预算解释为在所有预算下有优势。本 pilot 50 候选的随机排序期望 Recall@10=0.20；这里不是全目录检索。\n\n所有时间边界、候选、用户状态测试见 tests/test_protocol.py。metadata 没有历史版本；全时期 5-core 过滤带来队列选择限制。首轮 0.5B 格式失败结果保留在 runs/pilot_core，仅为诊断，不与本轮混用。\n\n下一步：扩大真实共享用户数量与多随机种子；用独立验证请求固定摘要、检索和 Agent 超参数；增加更强内容 embedding 及原始未全时期过滤数据；按查询次数报告记忆摊销；增加约束请求与真实增量更新回放，再检验质量等价或固定预算收益。\n'
    (run/'REPORT.md').write_text(text)
    print(table(core,fields));print('Physical costs:',cost)

if __name__=='__main__':main()

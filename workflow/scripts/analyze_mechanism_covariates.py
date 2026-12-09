#!/usr/bin/env python3
"""CPU-only, post-hoc covariate audit of the frozen attribution development sample.

Never selects memories/candidates or modifies the sample. Target ratings are read
only after the request and result artifacts have been frozen. Automatic memory
checks measure lexical retention, not semantic faithfulness or hallucinations.
"""
import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def norm(value):
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9 ]', ' ', value.lower())).strip()


def distribution(values):
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), min=float(a.min()),
                median=float(np.median(a)), max=float(a.max()),
                q25=float(np.quantile(a, .25)), q75=float(np.quantile(a, .75)))


def paired_ci(values, seed=1106, reps=10000):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {'n': 0, 'mean': None, 'ci95': None}
    rng = np.random.default_rng(seed)
    means = np.mean(a[rng.integers(0, len(a), (reps, len(a)))], axis=1)
    return {'n': len(a), 'mean': float(a.mean()),
            'ci95': np.quantile(means, [.025, .975]).tolist()}


def difference_ci(first, second, seed=1106, reps=10000):
    """Difference of paired treatment effects in two disjoint user strata."""
    first, second = np.asarray(first), np.asarray(second)
    rng = np.random.default_rng(seed)
    means_a = first[rng.integers(0,len(first),(reps,len(first)))].mean(axis=1)
    means_b = second[rng.integers(0,len(second),(reps,len(second)))].mean(axis=1)
    return {'n_positive':len(first), 'n_nonpositive':len(second),
            'mean':float(first.mean()-second.mean()),
            'ci95':np.quantile(means_a-means_b,[.025,.975]).tolist()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', default='runs/attribution_v1/prepared')
    p.add_argument('--results', default='runs/attribution_v1')
    p.add_argument('--study', default='runs/study/prepared')
    p.add_argument('--data', default='../llm4rec-bias-Integrated/data/processed/amazon14')
    p.add_argument('--output', default='reports/mechanism_v2/covariates')
    p.add_argument('--e3-results', help='Optional complete E3 run directory; refuses partial shards')
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    requests = load(Path(a.prepared) / 'requests.json')
    controls = {c['request_id']: c for c in load(Path(a.prepared) / 'controls.json')}
    items = load(Path(a.study) / 'items.json')
    train = load(Path(a.study) / 'train_events.json')
    tool = np.load(Path(a.study) / 'cf.npz', allow_pickle=False)
    catalog = set(tool['item_ids'].tolist())
    assert catalog == {e['item_id'] for e in train}
    assert len(requests) == len({q['user_id'] for q in requests}) == 64
    target_keys = {(q['user_id'], q['target_id'], q['target_timestamp']) for q in requests}
    target_ratings = {}
    source_files = []
    for domain in sorted({q['target_domain'] for q in requests}):
        path = Path(a.data) / domain / 'interactions.jsonl'
        source_files.append(str(path))
        with path.open() as f:
            for line in f:
                e = json.loads(line)
                key = (e['user_id'], domain + '|' + e['item_id'], e['timestamp'])
                if key in target_keys:
                    assert key not in target_ratings, ('Ambiguous exact source target', key)
                    target_ratings[key] = float(e['rating'])
    assert set(target_ratings) == target_keys

    rows = []
    for q in requests:
        h = q['history']
        assert all(e['timestamp'] < q['target_timestamp'] for e in h)
        assert q['target_id'] not in {e['item_id'] for e in h}
        summary = controls[q['id']]['texts']['correct']
        normalized = ' ' + norm(summary) + ' '
        covered = [e for e in h if e['item_id'] in catalog]
        ratings = [float(e['rating']) for e in h]
        brands = sorted({norm(items[e['item_id']].get('brand', '')) for e in h}
                        - {''})
        retained = [b for b in brands if ' ' + b + ' ' in normalized]
        exact_titles = [e['item_id'] for e in h
                        if norm(items[e['item_id']].get('title', ''))
                        and ' ' + norm(items[e['item_id']]['title']) + ' ' in normalized]
        latest = max(h, key=lambda e: (e['timestamp'], e['item_id']))
        low = [e for e in covered if float(e['rating']) <= 2]
        mass = sum(float(e['rating']) / 5 for e in covered)
        row = dict(request_id=q['id'], user_id=q['user_id'], domain=q['target_domain'],
                   history_length=len(h), history_bin='1-4' if len(h) <= 4 else '5+',
                   cf_covered_events=len(covered), cf_oov_events=len(h)-len(covered),
                   cf_coverage=len(covered)/len(h),
                   cf_covered_weight_mass=mass,
                   low_rating_history_count=sum(r <= 2 for r in ratings),
                   neutral_rating_history_count=sum(r == 3 for r in ratings),
                   positive_rating_history_count=sum(r >= 4 for r in ratings),
                   cf_low_rating_positive_weight_mass=sum(float(e['rating'])/5 for e in low),
                   cf_low_rating_weight_fraction=(sum(float(e['rating'])/5 for e in low)/mass if mass else 0),
                   history_mean_rating=float(np.mean(ratings)),
                   history_recency_days=(q['target_timestamp']-latest['timestamp'])/86400,
                   history_span_days=(max(e['timestamp'] for e in h)-min(e['timestamp'] for e in h))/86400,
                   summary_payload_tokens=controls[q['id']]['memory_tokens']['correct'],
                   history_distinct_nonempty_brands=len(brands),
                   summary_exact_history_brands=len(retained),
                   summary_brand_retention=(len(retained)/len(brands) if brands else None),
                   summary_exact_history_titles=len(exact_titles),
                   summary_contains_rating_syntax=bool(re.search(r'\b[1-5](?:\.0)?\s*(?:/\s*5|out of 5|stars?)\b', summary, re.I)),
                   summary_contains_negative_lexeme=bool(re.search(r'\b(?:dislike\w*|avoid\w*|negative|poor|low[- ]rated|not like|unhappy|dissatisf\w*)\b', summary, re.I)),
                   target_rating=target_ratings[(q['user_id'], q['target_id'], q['target_timestamp'])],
                   target_positive=target_ratings[(q['user_id'], q['target_id'], q['target_timestamp'])] >= 4,
                   summary=summary,
                   history_facts=[{'item_id':e['item_id'], 'title':items[e['item_id']]['title'],
                                   'brand':items[e['item_id']].get('brand',''),
                                   'rating':e['rating'], 'timestamp':e['timestamp'],
                                   'cf_covered':e['item_id'] in catalog} for e in h])
        rows.append(row)
    by_id = {r['request_id']: r for r in rows}
    result_rows = []
    result_files = sorted(Path(a.results).glob('qwen*/shard_*/results.json'))
    for path in result_files:
        result_rows.extend(load(path))
    assert len(result_rows) == 1280
    index = {(r['reader'], r['request_id'], r['method']): r for r in result_rows}
    assert len(index) == len(result_rows)
    direct = {r['request_id']:r for r in load(Path(a.prepared)/'direct_results.json')}

    # All fixed binary partitions below are reported, including empty groups.
    # These are exploratory pre-query factors, not trained or validated routing rules.
    groups = [('all', 'all', lambda r: True),
              ('prequery_domain', 'Beauty', lambda r:r['domain']=='Beauty'),
              ('prequery_domain', 'Toys_and_Games', lambda r:r['domain']=='Toys_and_Games'),
              ('prequery_history', '1-4', lambda r:r['history_length']<=4),
              ('prequery_history', '5+', lambda r:r['history_length']>=5),
              ('prequery_low_rating', 'any_1_or_2', lambda r:r['low_rating_history_count']>0),
              ('prequery_low_rating', 'none_1_or_2', lambda r:r['low_rating_history_count']==0),
              ('prequery_cf_coverage', 'has_oov', lambda r:r['cf_oov_events']>0),
              ('prequery_cf_coverage', 'all_covered', lambda r:r['cf_oov_events']==0),
              ('outcome_sensitivity_NOT_ROUTING', 'target_rating_ge4', lambda r:r['target_rating']>=4),
              ('outcome_sensitivity_NOT_ROUTING', 'target_rating_le3', lambda r:r['target_rating']<=3)]
    contrasts = []
    for reader in sorted({r['reader'] for r in result_rows}):
        for family, name, predicate in groups:
            subset = [r for r in rows if predicate(r)]
            for metric in ('ndcg_at_10', 'recall_at_10'):
                correct = [index[(reader,r['request_id'],'cf_minmax_correct')][metric] for r in subset]
                none = [index[(reader,r['request_id'],'cf_minmax_none')][metric] for r in subset]
                delta = np.asarray(correct)-np.asarray(none)
                contrasts.append(dict(reader=reader, family=family, group=name, metric=metric,
                                      correct_mean=float(np.mean(correct)) if correct else None,
                                      none_mean=float(np.mean(none)) if none else None,
                                      direct_cf_mean=float(np.mean([direct[r['request_id']][metric] for r in subset])) if subset else None,
                                      **paired_ci(delta)))
        for r in rows:
            for metric in ('ndcg_at_10','recall_at_10'):
                r[reader+'_correct_minus_none_'+metric] = (index[(reader,r['request_id'],'cf_minmax_correct')][metric]
                                                          -index[(reader,r['request_id'],'cf_minmax_none')][metric])

    interactions=[]
    for reader in sorted({r['reader'] for r in result_rows}):
        for metric in ('ndcg_at_10','recall_at_10'):
            key=reader+'_correct_minus_none_'+metric
            interactions.append(dict(reader=reader,metric=metric,
                estimand='(correct-none for rating>=4) minus (correct-none for rating<=3)',
                scope='Post-hoc outcome-defined sensitivity, not routing or a causal moderation claim',
                **difference_ci([r[key] for r in rows if r['target_rating']>=4],
                                [r[key] for r in rows if r['target_rating']<=3])))
    stats = dict(scope='Post-hoc development audit; no new predictions or confirmatory tests',
                 users=64, target_rating_exact_source_matches=len(target_ratings),
                 source_lookup='exact user_id + domain/item_id + timestamp, no target reselection',
                 history_rating_counts=dict(sorted(Counter(e['rating'] for q in requests for e in q['history']).items())),
                 target_rating_counts=dict(sorted(Counter(r['target_rating'] for r in rows).items())),
                 train_rating_counts=dict(sorted(Counter(e['rating'] for e in train).items())),
                 users_with_any_oov=sum(r['cf_oov_events']>0 for r in rows),
                 users_with_any_low_rating=sum(r['low_rating_history_count']>0 for r in rows),
                 users_with_low_rating_and_no_negative_lexeme=sum(r['low_rating_history_count']>0 and not r['summary_contains_negative_lexeme'] for r in rows),
                 users_with_any_exact_brand_retained=sum(r['summary_exact_history_brands']>0 for r in rows),
                 users_with_any_exact_full_title_retained=sum(r['summary_exact_history_titles']>0 for r in rows),
                 distributions={k:distribution([r[k] for r in rows]) for k in ('history_length','cf_coverage','cf_oov_events','history_mean_rating','history_recency_days','history_span_days','summary_payload_tokens','history_distinct_nonempty_brands','summary_exact_history_brands','cf_low_rating_weight_fraction')},
                 cf_semantics='Both training matrix and user state weight each observed event by rating/5; 1-2 star feedback has positive coefficients, not signed dislike. OOV events add no embedding and still enter the averaging denominator. This is an implicit interaction projection, not an explicit preference/dislike model.',
                 target_semantics='The label is the next observed review, including neutral/negative reviews. Target rating is unknown at query time. Positive-target subsets change the evaluation population and cannot be used to select memories, candidates or routing.',
                 lexical_audit_limit='Exact normalized brand/full-title retention and negative lexeme/rating syntax are proxies only. Missing exact matches may be paraphrases; a negative word may describe an unsupported claim. No semantic fidelity or hallucination rate is estimated.',
                 statistics='10,000 user-paired percentile bootstrap draws; all groups reported; no p-values and no selection of significant subgroups. Intervals are exploratory and not familywise adjusted.')
    dump(out/'summary.json',stats)
    dump(out/'per_user.json',rows)
    dump(out/'posthoc_contrasts.json',contrasts)
    dump(out/'target_rating_interactions.json',interactions)
    with (out/'per_user.csv').open('w', newline='') as f:
        columns=[k for k in rows[0] if k not in ('history_facts','summary')]
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        writer.writerows({k:r[k] for k in columns} for r in rows)
    with (out/'posthoc_contrasts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(contrasts[0]));writer.writeheader();writer.writerows(contrasts)
    inputs=[str(Path(a.prepared)/f) for f in ('requests.json','controls.json','direct_results.json')]
    inputs += [str(p) for p in result_files]+[str(Path(a.study)/'cf.npz')]+source_files
    dump(out/'manifest.json',{'script':str(Path(__file__)),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_sha256':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs},
        'frozen_sample_preserved':True, 'target_labels_used_only_for_posthoc_outcome_sensitivity':True,
        'no_gpu_or_new_llm_calls':True})

    def pct(v):return f'{100*v:.1f}%'
    def cell(v):return '—' if v is None else f'{v:.4f}'
    table=[]
    for c in contrasts:
        if c['metric']=='ndcg_at_10':
            ci=c['ci95'];interval='—' if ci is None else f'[{ci[0]:.4f}, {ci[1]:.4f}]'
            table.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in (c['reader'],c['family'],c['group'],c['n'],cell(c['correct_mean']),cell(c['none_mean']),cell(c['direct_cf_mean']),cell(c['mean']),interval))+'</tr>')
    report=f'''<!doctype html><meta charset="utf-8"><title>Frozen development covariate audit</title>
<style>body{{max-width:1250px;margin:30px auto;font:16px/1.55 system-ui;padding:20px}}table{{border-collapse:collapse;font-size:13px}}td,th{{padding:6px;border:1px solid #bbb}}code{{background:#eee}}h1,h2{{line-height:1.25}}</style>
<h1>当前论文主张的机制审计：64 位冻结开发用户</h1>
<p>2026-11-06 America/Los_Angeles。只读分析；没有新 GPU、LLM 调用、用户选择或候选变更。以下异质性均为事后探索，不是确认性证据。</p>
<h2>目标与“偏好”的语义差距</h2>
<p>64 个目标均通过原始处理数据中的 user、item、timestamp 精确唯一匹配。目标评分分布：<code>{html.escape(json.dumps(stats['target_rating_counts']))}</code>。
{sum(r['target_positive'] for r in rows)}/64 个目标评分 ≥4；其余是下一次发生的中性或负面评论，不能自动解释为用户想要的推荐。
正反馈子集只作为结果敏感性，不能据此挑选记忆、候选或路由。</p>
<h2>工具和历史信号</h2><p>{stats['users_with_any_oov']}/64 位用户存在 CF 目录外历史事件；平均历史覆盖率为 {pct(stats['distributions']['cf_coverage']['mean'])}。
{stats['users_with_any_low_rating']}/64 位用户历史含 1–2 星反馈。CF 训练和状态均使用 rating/5，低分事件仍被赋予正系数。正系数不保证对每个候选的内积贡献为正，但它没有显式编码 dislike 符号。
OOV 只影响平均状态的公共尺度和信息缺失；当前 shortlist min-max 显示已经消去正公共尺度，不能把它当作现有呈现差异的解释。</p>
<h2>摘要自动审计的边界</h2><p>{stats['users_with_any_exact_brand_retained']}/64 份摘要保留至少一个完整品牌词项，{stats['users_with_any_exact_full_title_retained']}/64 保留至少一个完整商品标题。
历史含低分但摘要没有预设负面词项的用户有 {stats['users_with_low_rating_and_no_negative_lexeme']} 位。
这些是可复查的词项保留代理，绝不是摘要错误率或偏好忠实度；同义改写、别名、否定和品牌通用词都需要人工审查。
<a href="per_user.json">逐用户摘要和历史事实</a>可用于后续盲评；人工审查应隐藏目标和模型成绩。</p>
<h2>正确摘要减无摘要：完整的探索性分组</h2><p>固定 CF 顺序、分数、候选；指标 NDCG@10。每用户配对 10,000 次 bootstrap，95% 区间未做多重比较调整。不能以某个子组区间为依据宣称发现适用人群；目标评分组尤其不是预查询可见变量。</p>
<table><tr><th>Reader</th><th>分组性质</th><th>组</th><th>N</th><th>正确摘要</th><th>无摘要</th><th>直接 CF</th><th>差值</th><th>95% CI</th></tr>{''.join(table)}</table>
<p>另直接检验两个目标评分组的效果差，而非比较它们是否分别“显著”：<code>{html.escape(json.dumps([c for c in interactions if c['metric']=='ndcg_at_10'], ensure_ascii=False))}</code>。
每组独立重采样用户，再对组内配对效应作差。该结果依然是未校正多重比较的事后敏感性；OOV 组仅一人，不能从其退化 bootstrap 区间推断总体。</p>
<h2>如何影响论文主张</h2><p>本分析只检验现有负结果能否被样本目标语义、工具状态或粗糙文本损失解释。它不能证明新的方法收益。
若正反馈目标中的摘要效果仍无清晰增益，next-review/positive-preference 错位就不是足以挽救原主张的唯一解释。
若事实片段随后优于抽象摘要，还需同事件、同预算、同 reader 的受控干预才可归因于压缩损失。用户群差异必须在未见用户上确认。</p>
<p><a href="summary.json">完整分布</a> · <a href="posthoc_contrasts.json">NDCG/Recall 全部分组</a> · <a href="manifest.json">输入哈希及复跑来源</a></p>
<pre>python scripts/analyze_mechanism_covariates.py</pre>'''
    (out/'results.html').write_text(report)
    if a.e3_results:
        e3paths=sorted(Path(a.e3_results).glob('qwen*/shard_*/results.json'))
        assert len(e3paths)==4 and all((p.parent/'DONE.json').exists() for p in e3paths)
        e3rows=[r for path in e3paths for r in load(path)]
        assert len(e3rows)==896
        e3index=dict(index)
        for row in e3rows:
            key=(row['reader'],row['request_id'],row['method'])
            assert key not in e3index
            e3index[key]=row
        selected_groups=[g for g in groups if g[0] in ('all','prequery_low_rating','outcome_sensitivity_NOT_ROUTING')]
        comparisons=[('retrieved_facts128','cf_minmax_none'),
                     ('retrieved_facts128','wrong_retrieved_facts128'),
                     ('retrieved_summary128','retrieved_facts128'),
                     ('retrieved_prose128','retrieved_facts128')]
        e3contrasts=[]
        e3interactions=[]
        for reader in sorted({r['reader'] for r in e3rows}):
            for lhs,rhs in comparisons:
                for metric in ('ndcg_at_10','recall_at_10'):
                    effects={r['request_id']:e3index[(reader,r['request_id'],lhs)][metric]
                             -e3index[(reader,r['request_id'],rhs)][metric] for r in rows}
                    for family,name,predicate in selected_groups:
                        subset=[r for r in rows if predicate(r)]
                        e3contrasts.append(dict(reader=reader,a=lhs,b=rhs,metric=metric,
                            family=family,group=name,
                            a_mean=float(np.mean([e3index[(reader,r['request_id'],lhs)][metric] for r in subset])),
                            b_mean=float(np.mean([e3index[(reader,r['request_id'],rhs)][metric] for r in subset])),
                            **paired_ci([effects[r['request_id']] for r in subset])))
                    for family,predicate in [('outcome_target_rating_ge4',lambda r:r['target_rating']>=4),
                                             ('prequery_any_rating_le2',lambda r:r['low_rating_history_count']>0)]:
                        e3interactions.append(dict(reader=reader,a=lhs,b=rhs,metric=metric,
                            modifier=family,estimand='effect in named group minus effect in complement',
                            **difference_ci([effects[r['request_id']] for r in rows if predicate(r)],
                                            [effects[r['request_id']] for r in rows if not predicate(r)])))
        # n_positive / n_nonpositive in the shared helper mean named group / its
        # complement here; rename to avoid implying that low-rating history is an outcome.
        for r in e3interactions:
            r['n_named_group']=r.pop('n_positive');r['n_complement']=r.pop('n_nonpositive')
        dump(out/'e3_posthoc_contrasts.json',e3contrasts)
        dump(out/'e3_posthoc_interactions.json',e3interactions)
        dump(out/'e3_posthoc_manifest.json',{'scope':'Post-hoc development sensitivity; no selection/routing/confirmatory claim',
            'comparison_list_specified_before_reading_E3_outputs':True,
            'source_files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in e3paths},
            'users':64,'new_rows':896,'bootstrap_replicates':10000,
            'multiplicity':'No correction. Report every specified group and interaction; all intervals exploratory.',
            'target_rating_caution':'Target ratings are outcome labels unavailable to the agent. No sample/memory/candidate changes.',
            'prequery_caution':'Historical low ratings are visible, but this small reused cohort cannot validate a routing rule.'})
        rendered=[]
        for c in e3contrasts:
            if c['metric']=='ndcg_at_10':
                rendered.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in
                    (c['reader'],c['a'],c['b'],c['family'],c['group'],c['n'],cell(c['mean']),
                     '['+', '.join(cell(v) for v in c['ci95'])+']'))+'</tr>')
        (out/'e3_sensitivity.html').write_text('<!doctype html><meta charset="utf-8"><title>E3 post-hoc sensitivity</title>'
            '<style>body{font:15px/1.5 system-ui;max-width:1300px;margin:30px auto}td,th{padding:6px;border:1px solid #ccc}table{border-collapse:collapse;font-size:12px}</style>'
            '<h1>E3 机制对照的完整事后敏感性</h1><p>64位已观察开发用户，所有四个机制对照与目标评分/历史低反馈分组均报告。'
            '目标评分不是预查询变量，不能用于检索、路由或样本重选。10,000次用户配对bootstrap，未做多重比较校正；不得按显著性挑分组。</p>'
            '<table><tr><th>Reader</th><th>A</th><th>B</th><th>分组性质</th><th>组</th><th>N</th><th>ΔNDCG</th><th>95% CI</th></tr>'
            +''.join(rendered)+'</table><p><a href="e3_posthoc_interactions.json">直接估计效果差之差</a> · '
            '<a href="e3_posthoc_contrasts.json">完整 NDCG/Recall 对照</a> · <a href="e3_posthoc_manifest.json">范围与哈希</a></p>')
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    print('MAIN AND POSITIVE-TARGET NDCG CONTRASTS')
    print(json.dumps([c for c in contrasts if c['metric']=='ndcg_at_10' and c['family'] in ('all','outcome_sensitivity_NOT_ROUTING')],indent=2))
    print('OUTCOME-DEFINED INTERACTIONS',json.dumps(interactions,indent=2))


if __name__ == '__main__':
    main()

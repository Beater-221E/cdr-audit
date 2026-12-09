#!/usr/bin/env python3
"""Render the completed frozen feasibility result; never run an experiment."""
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'runs/history_budget_v1/feasibility'
    done = json.loads((source / 'DONE.json').read_text())
    for name, expected in done['output_sha256'].items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('Frozen output changed: ' + name)
    data = json.loads((source / 'feasibility.json').read_text())
    out = ROOT / 'reports/history_budget_v1'
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / 'feasibility.html'
    if html_path.exists():
        raise FileExistsError('Never overwrite a report')
    curves = data['development_curves']
    budgets = sorted(int(k) for k in curves)
    table = ''.join('<tr><td>%d</td><td>%.6f</td><td>%.6f</td><td>%d/%d</td><td>%s</td></tr>'
                    % (k, curves[str(k)]['a_ndcg'], curves[str(k)]['b_ndcg'],
                       curves[str(k)]['covered_users'], curves[str(k)]['users'],
                       curves[str(k)]['alpha']) for k in budgets)
    gates = ''.join('<li>%s：%s</li>' % (html.escape(k), 'PASS' if v else 'FAIL')
                    for k,v in data['gates'].items())
    gain = data['baseline_history_gain']
    body = f'''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>历史需求实验：开发可行性检查</title>
<style>body{{max-width:1100px;margin:36px auto;padding:0 20px;font:16px/1.65 system-ui;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:right}}
img{{width:100%}}code{{background:#eee;padding:3px}}</style>
<h1>旧记忆能否减少新领域所需历史：开发可行性检查</h1>
<p>状态：<strong>{html.escape(data['status'])}</strong>。开发用户 {data['development_users']} 人；
独立确认候选 {data['fresh_confirmation_candidates']} 人。确认目标评分 {data['confirmation_targets_scored']} 次，LLM 调用 {data['llm_calls']} 次。</p>
<p>这是模拟可见历史预算。源域记录固定，目标域可见记录为 0/1/2/4 条。两种直接方法的自然 top50 并集提供候选，未注入真实目标，未按命中筛用户。</p>
<table><tr><th>目标历史</th><th>A NDCG@10</th><th>B NDCG@10</th><th>候选覆盖用户</th><th>开发选择 α</th></tr>{table}</table>
<p>预先指定以开发集 4 条历史质量选择直接参考方法：{data['selected_direct_reference']}。
1→4 条历史的 NDCG 增量为 {gain['mean']:.6f}，探索性规划区间为 [{gain['ci95'][0]:.6f}, {gain['ci95'][1]:.6f}]。
允许质量损失设为开发参考质量的 10%：{data['noninferiority_margin_absolute_ndcg']:.6f}。10% 是本实验的设计选择。</p>
<ul>{gates}</ul>
<p>基于直接方法方差的样本规划代理值：{data['planning']['required_users_proxy']} 人；当前可用 {data['planning']['available_users']} 人。
这一估算不是 LLM 四项联合检验的功效保证。开发集和确认候选的领域构成不同；开发区间未校正选择 α 和参考方法的乐观性。</p>
<p>若门槛失败，停止于这一阶段，不启动 LLM 确认实验。这里的失败不能解释为文字记忆无效，也不能外推为所有跨域方法无效。</p>
<p>原始冻结结果：<code>runs/history_budget_v1/feasibility/feasibility.json</code>；选择、协议、开发逐用户分数和 SHA256 均位于同目录。旧实验保持不变。</p>
</html>'''
    with html_path.open('x') as stream:
        stream.write(body)
    print(str(html_path))


if __name__ == '__main__':
    main()

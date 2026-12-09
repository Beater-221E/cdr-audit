#!/usr/bin/env python3
"""Standalone descriptive figure for the completed, exploratory v10 pilot."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/feature_salience_v10/pilot'
r = json.loads((OUT / 'results.json').read_text())
contrasts = {c['id']: c for c in r['feature_contrasts']}
ids = ['repetition_D', 'primary_D_ln2', 'exploratory_D_ln10']
labels = ['Repeat existing terms', 'Attention odds x2 (primary)', 'Attention odds x10 (exploratory)']
intervals = [contrasts[key]['pipeline']['ci95'] for key in ids]
left = min(0.0, min(i[0] for i in intervals))
right = max(0.0, max(i[1] for i in intervals))
width = max(right - left, 1e-5)
fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
for y, (key, label) in enumerate(zip(ids, labels)):
    c = contrasts[key]['pipeline']
    mean = c['mean']; low, high = c['ci95']
    color = '#1c6090' if 'primary' in key else '#697786'
    ax.plot([low, high], [y, y], color=color, linewidth=2)
    ax.scatter([mean], [y], color=color, s=45, zorder=3)
    ax.text(high + width * .025, y, f'{mean:+.5f}', va='center', fontsize=10)
ax.axvline(0, color='#a43f32', linewidth=1, linestyle='--')
ax.set_yticks(range(3), labels)
ax.invert_yaxis()
ax.set_ylim(2.6, -.6)
ax.set_xlim(left - width * .08, right + width * .22)
ax.set_xlabel('Paired feature-direction effect D (discounted exposure per candidate)')
ax.set_title('Same visible facts: no clear effect at the primary attention dose', loc='left', fontsize=12)
ax.spines[['top', 'right']].set_visible(False)
fig.text(.04, -.06, '16 selected development users; user bootstrap 95% intervals.\nAttention-head selection was fixed, not profiled. Positive D means A/B-specific movement, not recommendation quality.', fontsize=9)
for ext in ['png', 'pdf']:
    fig.savefig(OUT / ('feature_direction.' + ext), dpi=180, bbox_inches='tight')
print(str(OUT / 'feature_direction.png'))

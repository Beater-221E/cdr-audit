#!/usr/bin/env python3
"""Scientific figures from retained audit tables; no model calls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/memory_mechanism_v1'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
p=pd.read_csv(OUT/'process_table.csv');s=pd.read_csv(OUT/'swap_summary.csv');io=p[p.cohort=='IO']
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
d=pd.read_csv(OUT/'decomposition.csv')
colors=['#267a64','#3988bd','#bf5a4f']
for j,cohort in enumerate(['IO','CV']):
    a=d[d.cohort==cohort].set_index('group').loc[['common_hit','gained','lost']]
    axs[0].bar(np.arange(3)+(j-.5)*.36,a.full_cohort_ndcg_contribution,width=.34,label=cohort,color=['#356a96','#b78135'][j])
axs[0].set_xticks(range(3),['Both hit: rank','Gained hits','Lost hits']);axs[0].axhline(0,color='black',lw=.7);axs[0].set_ylabel('Contribution to mean NDCG difference');axs[0].set_title('A. Exact decomposition: summary − facts');axs[0].legend()
r=pd.read_csv(OUT/'risk_sets.csv').query("cohort=='IO' and event=='loss_given_LF_hit'").sort_values('cf_hit',ascending=False)
y=r.estimate.to_numpy()*100;lo=r.ci_low.to_numpy()*100;hi=r.ci_high.to_numpy()*100
axs[1].bar(range(2),y,color=['#356a96','#b78135']);axs[1].errorbar(range(2),y,yerr=[y-lo,hi-y],fmt='none',color='black',capsize=4)
axs[1].set_xticks(range(2),['CF hit: 15 / 314','CF miss: 9 / 18']);axs[1].set_ylabel('Lost among facts hits (%)');axs[1].set_ylim(0,85);axs[1].set_title('B. IO conditional risk, 95% bootstrap CI')
fig.savefig(OUT/'target_loss_paths.pdf');fig.savefig(OUT/'target_loss_paths.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout='constrained');groups=['lost','gained','unchanged'];labels=[f'{g}\n(n={len(io[io.case_group==g])})' for g in groups]
for ax,features,title,ylabel in [(axs[0],['target_dense_rank_F','target_dense_rank_M'],'A. Target dense rank','Candidate rank (lower is better)'),
                                (axs[1],['target_margin10_F','target_margin10_M'],'B. Target minus 10th competitor','Cosine margin (higher is better)')]:
    for j,feat in enumerate(features):
        data=[io.loc[io.case_group==g,feat].dropna() for g in groups]
        boxes=ax.boxplot(data,positions=np.arange(3)+(j-.5)*.32,widths=.27,patch_artist=True,showfliers=False,manage_ticks=False)
        for box in boxes['boxes']:box.set_facecolor(['#8cb2d0','#d8b37a'][j])
    ax.set_xticks(range(3),labels);ax.set_title(title);ax.set_ylabel(ylabel)
axs[1].axhline(0,lw=.7,color='black')
from matplotlib.patches import Patch
axs[0].legend(handles=[Patch(facecolor='#8cb2d0',label='Facts'),Patch(facecolor='#d8b37a',label='Summary')],loc='upper right')
ss=s[(s.cohort=='IO')&(s.n_swap_in>0)].copy();ss['relative_delta']=ss.in_sim_to_M_mean-ss.in_sim_to_F_mean-ss.out_sim_to_M_mean+ss.out_sim_to_F_mean
axs[2].boxplot([ss.loc[ss.case_group==g,'relative_delta'].dropna() for g in groups],showfliers=False)
axs[2].set_xticks([1,2,3],[f'{g}\n(n={len(ss[ss.case_group==g])})' for g in groups]);axs[2].axhline(0,lw=.7,color='black');axs[2].set_title('C. Relative M affinity: entering − leaving');axs[2].set_ylabel('(sim M − sim F) difference')
fig.suptitle('IO only; outcome-selected descriptive groups, not causal mediation. CV cache unavailable.',fontsize=11)
fig.savefig(OUT/'similarity_distributions.pdf');fig.savefig(OUT/'similarity_distributions.png',dpi=180);plt.close(fig)
(OUT/'figure_notes.json').write_text(json.dumps({'model_calls':0,'figures':['target_loss_paths','similarity_distributions'],'boxes':'median, IQR, 1.5-IQR whiskers; outliers hidden only in display; all users retained in tables','risk_intervals':'10000 donor-component bootstrap, target-domain strata, seed 20261111','CV_semantics':'not plotted: no retained F/M cache, not zero similarity'},indent=2)+'\n')
print('Four scientific figure files written.')

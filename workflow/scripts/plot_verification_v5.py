#!/usr/bin/env python3
"""Publication figure from completed and audited confirmation results only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.vendor'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.report_verification_v5 import summary_stats

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',default='reports/verification_v5/results');a=p.parse_args()
    root=Path(a.results);read=lambda n:json.loads((root/n).read_text())
    assert read('audit.json')['status']=='passed'
    rows=read('logical_results.json');primary=read('primary.json');secondary=read('secondary.json');summ=read('summary.json')
    by={(r['reader'],r['method'],r['request_id']):r for r in rows};ids=sorted({r['request_id'] for r in rows});assert len(ids)==800
    def vec(reader,pair,mode):return np.array([by[reader,f'v5_{pair}_{mode}',i]['ndcg_at_10'] for i in ids])
    fig,axs=plt.subplots(1,2,figsize=(11.4,4.1),gridspec_kw={'width_ratios':[1.18,1]})
    for j,pair in enumerate(('AA','AB','BA','BB')):
        values=[vec('qwen7b',pair,'aligned'),np.mean([vec('qwen7b',pair,'permuted_'+str(s)) for s in (1701,1702,1703)],axis=0)]
        for offset,v,label,color in zip((-.13,.13),values,('Aligned','Permuted (3-seed mean)'),('#2c6da4','#c97a3d')):
            st=summary_stats(v,'figure'+pair+label,20000)
            axs[0].errorbar(j+offset,st['mean'],yerr=[[st['mean']-st['ci_low']],[st['ci_high']-st['mean']]],fmt='o',capsize=3,color=color,label=label if j==0 else None)
    for name,label,color,style in [('rrf60_visible20','RRF60 (zero LLM tokens)','#555555','--'),('sasrec_visible20','SASRec on same 20','#8a8a8a',':')]:
        r=next(r for r in summ if r['reader']=='direct' and r['method']==name and r['cohort']=='all')
        axs[0].axhline(r['ndcg_at_10'],color=color,ls=style,lw=1.2,label=label)
    axs[0].set_xticks(range(4),['AA','AB','BA','BB']);axs[0].set_xlabel('Displayed order source / numeric score source')
    axs[0].set_ylabel('NDCG@10');axs[0].set_title('(a) Qwen2.5-7B: candidate-text alignment',fontsize=11)
    axs[0].legend(fontsize=8,loc='best',framealpha=.8)
    effects=[primary[0],primary[1],next(r for r in secondary if r['reader']=='vicuna7b' and r['contrast']=='H1_AB_alignment' and r['metric']=='ndcg_at_10')]
    labels=['Qwen: AB aligned − permuted','Qwen: alignment × source interaction','Vicuna: AB aligned − permuted']
    for j,(r,label) in enumerate(zip(effects,labels)):
        c='#2c6da4' if j<2 else '#6e8054';mean=r['mean']
        axs[1].errorbar(mean,2-j,xerr=[[mean-r['ci_low']],[r['ci_high']-mean]],fmt='o',capsize=4,color=c)
        if 'p_holm' in r:label+='\nHolm p='+f"{r['p_holm']:.4f}"
        labels[j]=label
    axs[1].axvline(0,color='#777777',lw=1,ls='--');axs[1].set_yticks([2,1,0],labels,fontsize=8)
    axs[1].set_ylim(-.6,2.6);axs[1].set_xlabel('Paired Δ NDCG@10 (95% bootstrap CI)');axs[1].set_title('(b) Frozen primary tests and replication',fontsize=11)
    for ax in axs:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
    fig.text(.5,.015,'800 new users; target absent from CF20 remains zero. A = SVD, B = SASRec. Vicuna is secondary. CIs are unadjusted.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(root/'verification_effects.png',dpi=180);fig.savefig(root/'verification_effects.pdf');plt.close(fig)
    print(root/'verification_effects.pdf')

if __name__=='__main__':main()

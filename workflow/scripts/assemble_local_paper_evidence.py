#!/usr/bin/env python3
"""Export only completed v7/v8 statistics; no model calls or statistical resampling."""
from __future__ import annotations
import argparse
import base64
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V7_RUN = ROOT/'runs/evidence_coverage_v7/local_qwen7b_v1_epoch2'
V8_RUN = ROOT/'runs/evidence_complement_v8/local_qwen7b_v1'
V7_RESULT = ROOT/'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/results.json'
V8_RESULT = V8_RUN/'report/results.json'
EXPECTED = {'v7':'6e6b4827fd4aded977ba1dbc431b361dcc30440a489d6bc2d2e5b6bf238c4020',
            'v8':'c284545f50f4feffd2be582a676ef794713d46872287c1f527e75c570dc230aa'}
METHODS = {'v7':['direct_full','direct_masked','full_none','full_facts','full_summary','masked_none','masked_facts','masked_summary'],
           'v8':['direct_TA','direct_full','direct_cf_content_full','TA_none','TA_relevance','TA_mmr','TA_coverage_relevance','TA_coverage_summary']}
LABELS = {'direct_full':'Direct CF, full','direct_masked':'Direct CF, masked','full_none':'Full tool + no text',
          'full_facts':'Full tool + facts','full_summary':'Full tool + summary','masked_none':'Masked tool + no text',
          'masked_facts':'Masked tool + facts','masked_summary':'Masked tool + summary','direct_TA':'Direct CF, TA',
          'direct_cf_content_full':'Full CF/content fusion','TA_none':'TA reader + no text','TA_relevance':'TA + relevance facts',
          'TA_mmr':'TA + MMR facts','TA_coverage_relevance':'TA + coverage facts','TA_coverage_summary':'TA + coverage summary'}


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def verified_reports():
    records = {}
    for study, path, markers, hashkeys, status in [
        ('v7',V7_RESULT,[V7_RUN/'SCIENTIFIC_DONE.json',V7_RUN/'report_recovery_v1/DONE.json'],
         ['report_sha256','report_sha256'],'valid_completed_independent_local_replication'),
        ('v8',V8_RESULT,[V8_RUN/'SCIENTIFIC_DONE.json',V8_RUN/'report/DONE.json'],
         ['report_sha256','results_sha256'],'complete_valid')]:
        actual = sha(path)
        if actual != EXPECTED[study]: raise ValueError(study+' final result differs from reviewed hash')
        done = [read(p) for p in markers]
        if any(d['status']!=status or d[k]!=actual for d,k in zip(done,hashkeys)):
            raise ValueError(study+' completion marker/status/hash mismatch')
        records[study] = dict(result=read(path), provenance=dict(result=str(path),result_sha256=actual,
            markers=[dict(path=str(p),sha256=sha(p),status=d['status']) for p,d in zip(markers,done)]))
    a,b=records['v7']['result'],records['v8']['result']
    if a['status']!='complete_independent_local_fixed_n_confirmation_analysis' or b['status']!='complete_valid':
        raise ValueError('Scientific analysis is not complete')
    if a['users']!=2000 or b['users']!=563 or a['provider_identity']!=b['local_execution']['provider_identity']:
        raise ValueError('Unexpected cohort or model identity')
    if a['physical_confirmation_cost']['unknown_usage_attempts']!=0:
        raise ValueError('v7 unknown physical usage remains')
    if any(v['unknown_cost_attempts']!=0 for v in b['physical_cost']['phases'].values()):
        raise ValueError('v8 unknown physical usage remains')
    return records


def number(row, key):
    value=row[key]
    if not isinstance(value,(float,int)) or not math.isfinite(value) or value<0:
        raise ValueError('Missing or invalid measured numeric field: '+key)
    return value


def method_rows(records):
    output=[]
    tokens=['input_tokens','output_tokens','writer_input_tokens','writer_output_tokens']
    for study in ('v7','v8'):
        raw=records[study]['result']['method_summary']
        lookup={row['method']:row for row in raw}
        if len(lookup)!=len(raw): raise ValueError('Duplicate method key')
        for method in METHODS[study]:
            source=lookup[method]
            row=dict(study=study,method=method,label=LABELS[method],users=source['users'],
                ndcg_at_10=number(source,'ndcg_at_10'),recall_at_10=number(source,'recall_at_10'))
            if source['users']!=records[study]['result']['users']: raise ValueError('Main method cohort differs')
            for name in tokens:
                key=name+'_mean_all_requests' if study=='v7' else 'mean_'+name
                unknown=name+'_unknown_rows' if study=='v7' else 'unknown_'+name+'_rows'
                if number(source,unknown)!=0: raise ValueError('Unknown per-method cost')
                if study=='v8' and number(source,'unknown_attempt_'+name+'_rows')!=0:
                    raise ValueError('Unknown attempt cost')
                row[name]=number(source,key)
            if method.startswith('direct_') and any(row[k]!=0 for k in tokens):
                raise ValueError('Direct backend unexpectedly contains LLM tokens')
            if study=='v7':
                row['invalid_reader_outputs']=source['invalid_reader_outputs']
                row['unavailable_writers']=source['unavailable_writers']
            else:
                row['valid_fraction']=source['valid_fraction']
            row['query_tokens']=row['input_tokens']+row['output_tokens']
            row['build_tokens']=row['writer_input_tokens']+row['writer_output_tokens']
            output.append(row)
    return output


def contrast_rows(records):
    output=[]
    v7=records['v7']['result']
    for family,rows in [('primary',v7['primary_tests']),('exploratory',v7['exploratory_contrasts']),('auxiliary',v7['auxiliary']['contrasts'])]:
        for source in rows:
            lo,hi=source['ci95_marginal']
            output.append(dict(study='v7',family=family,contrast=source['id'],users=source['users'],metric=source['metric'],
                estimate=source['estimate'],ci95_low=lo,ci95_high=hi,p=source.get('p_two_sided'),holm_p=source.get('p_holm'),
                positive_corrected=source.get('positive_and_holm_significant'),confirmatory=source['confirmatory'],
                common_valid_sensitivity=source['common_valid_sensitivity']))
    for source in records['v8']['result']['contrasts']:
        lo,hi=source['ci95']
        output.append(dict(study='v8',family=source['family'],contrast=source['contrast'],users=source['users'],metric=source['metric'],
            estimate=source['mean'],ci95_low=lo,ci95_high=hi,p=source['p'],holm_p=source['holm_p'],
            positive_corrected=source['positive_corrected'],confirmatory=True,
            common_valid_sensitivity=source['common_valid_sensitivity']))
    if len({(r['study'],r['family'],r['contrast']) for r in output})!=len(output):
        raise ValueError('Duplicate contrast')
    return output


def export_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def tex_escape(value):
    return str(value).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')


def tables(methods, contrasts):
    lines=[r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{llrrrrrrr}',r'\toprule',
        r'Study & Method & $n$ & NDCG@10 & Recall@10 & Query in & Query out & Build in & Build out \\',r'\midrule']
    for i,row in enumerate(methods):
        if i==8: lines.append(r'\midrule')
        cells=[row['study'].upper(),row['label'],str(row['users']),f"{row['ndcg_at_10']:.4f}",f"{row['recall_at_10']:.4f}"]
        cells += [f'{row[k]:.1f}' for k in ('input_tokens','output_tokens','writer_input_tokens','writer_output_tokens')]
        lines.append(' & '.join(tex_escape(c) for c in cells)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',
        r'\caption{Completed local-model results. Query and construction costs are actual mean input/output tokens per request; tool results are included in query input. Direct backends use zero LLM tokens but consume compute. Users repeat across methods and are not added across rows. Studies use distinct cohorts.}',
        r'\label{tab:mainresults}',r'\end{table*}',r'',r'\begin{table*}[t]',r'\centering\small',r'\begin{tabular}{llrrr}',r'\toprule',
        r'Study & Prespecified contrast & $\Delta$NDCG@10 & Marginal 95\% CI & Holm $p$ \\',r'\midrule']
    selected=[('v7','P1'),('v7','P2'),('v8','C'),('v8','G'),('v8','coverage_vs_relevance'),('v8','coverage_vs_full_content_fusion')]
    lookup={(row['study'],row['contrast']):row for row in contrasts}
    labels={'P1':'P1: coverage interaction','P2':'P2: text gain under masking','C':'C: same-fact coverage interaction','G':'G: omitted-fact gain',
            'coverage_vs_relevance':'Coverage minus relevance','coverage_vs_full_content_fusion':'Coverage minus full CF/content fusion'}
    for key in selected:
        row=lookup[key]
        lines.append(' & '.join([row['study'].upper(),tex_escape(labels[row['contrast']]),f"{row['estimate']:+.4f}",
            f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]",f"{row['holm_p']:.4f}"])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\caption{Frozen paired user-level contrasts. CIs are marginal, not simultaneous. Two-sided Holm adjustment is applied within each prespecified family. Positive text increments do not by themselves establish coverage specificity or superiority to a backend.}',r'\label{tab:primarycontrasts}',r'\end{table*}']
    return '\n'.join(lines)+'\n'


def figures(folder, methods, contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    folder.mkdir(parents=True,exist_ok=True)
    lookup={(row['study'],row['contrast']):row for row in contrasts}
    wanted=[('v7','P1'),('v7','P2'),('v8','C'),('v8','G')]
    names=['V7 P1: coverage interaction','V7 P2: text gain under masking','V8 C: same-fact interaction','V8 G: omitted-fact gain']
    fig,ax=plt.subplots(figsize=(10.8,4.3))
    for y,key in enumerate(wanted):
        row=lookup[key];mean=row['estimate'];color='#18735d' if row['positive_corrected'] else '#385d8a'
        ax.errorbar(mean,y,xerr=[[mean-row['ci95_low']],[row['ci95_high']-mean]],fmt='o',markersize=7,
            color=color,ecolor=color,capsize=5,elinewidth=2)
        ax.text(.042,y,f"{mean:+.4f}; Holm p={row['holm_p']:.4f}",va='center',fontsize=10)
    ax.axvline(0,color='#6a6a6a',linestyle='--',linewidth=1)
    ax.set_yticks(range(4),names);ax.invert_yaxis();ax.set_xlim(-.015,.079)
    ax.set_xticks([-.01,0,.01,.02,.03,.04]);ax.set_xlabel('Difference in NDCG@10')
    ax.set_title('Text gains and coverage-specific interactions',loc='left',fontweight='bold',pad=18)
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.text(.02,.02,'Paired domain-stratified user bootstrap; marginal 95% CIs. Holm p-values retain the original test families.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.06,1,1))
    for ext in ('png','pdf'):fig.savefig(folder/f'primary_contrasts.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    lookup={(row['study'],row['method']):row for row in methods}
    ids=['direct_TA','TA_none','TA_coverage_relevance','TA_relevance']
    labels=['Direct CF\n(same TA state)','Reader\nwithout text','Reader +\ncoverage facts','Reader +\nrelevance facts']
    values=[lookup['v8',key]['ndcg_at_10'] for key in ids]
    fig,ax=plt.subplots(figsize=(8.3,4.7))
    bars=ax.bar(range(4),values,width=.64,color=['#33475b','#9caebf','#477ca8','#76a1bd'])
    ax.bar_label(bars,labels=[f'{value:.4f}' for value in values],padding=5,fontsize=11)
    ax.set_xticks(range(4),labels);ax.set_ylim(0,max(values)*1.2);ax.set_ylabel('Mean NDCG@10')
    ax.set_title('Improving the reader differs from improving the tool',loc='left',fontweight='bold',pad=16)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.text(.02,.02,'V8: 563 users, fixed sampled-50 candidates. Descriptive means only; no uncertainty bars or new significance test.',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.07,1,1))
    for ext in ('png','pdf'):fig.savefig(folder/f'v8_same_state_means.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    return {name:str(folder/name) for name in ['primary_contrasts.png','primary_contrasts.pdf','v8_same_state_means.png','v8_same_state_means.pdf']}


def review_data(records, methods, contrasts):
    a,b=records['v7']['result'],records['v8']['result']
    return dict(schema='local-paper-claim-review-1',status='verified_completed_evidence',
        created_utc=datetime.now(timezone.utc).isoformat(),exporter_sha256=sha(Path(__file__)),
        verified_sources={k:v['provenance'] for k,v in records.items()},cohorts={'v7':2000,'v8':563},
        no_new_model_calls=True,no_new_bootstrap_or_hypothesis_tests=True,unknown_token_usage=0,
        repeated_method_rows_are_not_additional_users=True,
        gates={'v7':a['claim_gates'],'v8':b['gates']},
        supported=['Text facts improve the no-memory reader in the prespecified masked/omitted conditions (P2 and G).',
            'Neither study establishes a coverage-specific increment: P1 and C intervals cross zero.',
            'The V8 coverage policy does not establish superiority over ordinary retrieval/MMR; full CF/content fusion is better in the prespecified two-sided corrected comparison.'],
        boundaries=['Nonsignificance is not equivalence or absence of information value.',
            'The direct-TA versus reader chart is descriptive; no new significance test or internal mechanism is inferred.',
            'Zero LLM tokens for direct backends does not mean zero compute.',
            'Summary construction is charged separately; no unmeasured update or lifetime amortization claim.',
            'No candidate-compression, cross-domain-transfer or general cold-start claim.',
            'Marginal CIs are not multiplicity-adjusted intervals; Holm correction applies to p-values within frozen families.',
            'No first-ever novelty claim is inferred from these experiments.'],
        main_methods=methods,contrasts=contrasts,
        cost={'v7_confirmation':a['physical_confirmation_cost'],'v7_all_unique':read(V7_RUN/'SCIENTIFIC_DONE.json')['cost_audit'],
              'v8':b['physical_cost'],'v8_local':b['local_execution']})


def review_html(review, image_paths):
    def table(rows,columns):
        head='<tr>'+''.join('<th>'+html.escape(label)+'</th>' for key,label in columns)+'</tr>'
        body=''
        for row in rows:
            values=[]
            for key,label in columns:
                value=row.get(key)
                if isinstance(value,float):value=f'{value:.4f}'
                values.append('<td>'+html.escape('' if value is None else str(value))+'</td>')
            body+='<tr>'+''.join(values)+'</tr>'
        return '<div class="scroll"><table>'+head+body+'</table></div>'
    out=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Local recommendation-memory evidence review</title>',
        '<style>body{font:16px/1.5 system-ui,sans-serif;max-width:1120px;margin:35px auto;padding:0 18px;color:#243443}h1{line-height:1.2}h2{margin-top:32px}.note{background:#edf3f8;padding:16px;border-left:4px solid #477ca8}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{padding:8px;border-bottom:1px solid #d5dde5;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:100%;height:auto}code{word-break:break-all;font-size:12px}</style><body>',
        '<h1>Text helps a reader; coverage specificity remains unestablished</h1>',
        '<p class="note">Two completed local Qwen2.5-7B-Instruct studies: V7, 2,000 users; V8, 563 users. Both completion markers and exact report hashes passed. This export runs no new inference, bootstrap or hypothesis test.</p>',
        '<ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in review['supported'])+'</ul>']
    for name in ('primary_contrasts.png','v8_same_state_means.png'):
        data=base64.b64encode(Path(image_paths[name]).read_bytes()).decode()
        out.append('<img alt="'+html.escape(name)+'" src="data:image/png;base64,'+data+'">')
    out += ['<h2>Quality and measured per-request tokens</h2>',table(review['main_methods'],[(k,label) for k,label in
        [('study','Study'),('label','Method'),('users','n'),('ndcg_at_10','NDCG@10'),('recall_at_10','Recall@10'),
         ('input_tokens','Query in'),('output_tokens','Query out'),('writer_input_tokens','Build in'),('writer_output_tokens','Build out')]]),
        '<h2>All exported contrasts</h2>',table(review['contrasts'],[(k,label) for k,label in
        [('study','Study'),('family','Family'),('contrast','Contrast'),('estimate','Estimate'),('ci95_low','95% low'),('ci95_high','95% high'),('holm_p','Holm p')]]),
        '<p>Blank p-values denote exploratory contrasts for which the source report did not supply a corrected test. They are not zero.</p>',
        '<h2>Interpretation limits</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in review['boundaries'])+'</ul>',
        '<h2>Verified source hashes</h2>']
    for study,source in review['verified_sources'].items():
        out.append('<p>'+study.upper()+': <code>'+html.escape(source['result'])+'</code><br><code>'+source['result_sha256']+'</code></p>')
    out.append('</body></html>')
    return '\n'.join(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'paper/local_v7_v8')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if importlib.util.find_spec('matplotlib') is None:
        plotting_python=ROOT.parent/'.conda/envs/torch/bin/python'
        if not plotting_python.exists() or plotting_python.resolve()==Path(sys.executable).resolve():
            raise RuntimeError('matplotlib unavailable; use an existing plotting environment')
        raise SystemExit(subprocess.run([str(plotting_python),'-B',str(Path(__file__).resolve()),*sys.argv[1:]],check=False).returncode)
    protected={p:sha(p) for p in [out/'main.tex',out/'results.tex',out/'related_work.tex'] if p.exists()}
    records=verified_reports();methods=method_rows(records);contrasts=contrast_rows(records)
    image_paths={}
    review=review_data(records,methods,contrasts)
    evidence=dict(schema='local-paper-evidence-1',created_utc=review['created_utc'],exporter_sha256=review['exporter_sha256'],
        provenance=review['verified_sources'],main_methods=methods,contrasts=contrasts,
        full_results={k:v['result'] for k,v in records.items()},figure_paths=image_paths,
        accounting='Methods are paired conditions, not new users. Direct aliases excluded from the selected table. Logical token costs are not summed as physical experiment billing.')
    write(out/'evidence.json',evidence)
    export_csv(out/'method_results.csv',methods);export_csv(out/'contrast_results.csv',contrasts)
    (out/'evidence_tables.tex').write_text(tables(methods,contrasts))
    report_dir=ROOT/'reports';report_dir.mkdir(exist_ok=True)
    write(report_dir/'local_paper_claim_review.json',review)
    image_paths=figures(out/'figures',methods,contrasts)
    evidence['figure_paths']=image_paths
    write(out/'evidence.json',evidence)
    (report_dir/'local_paper_claim_review.html').write_text(review_html(review,image_paths))
    if any(sha(p)!=value for p,value in protected.items()):raise AssertionError('Manuscript changed during export')
    for study,path in [('v7',V7_RESULT),('v8',V8_RESULT)]:
        if sha(path)!=EXPECTED[study]:raise AssertionError('Source report changed during export')
    print(json.dumps(dict(status='exported_verified_final_evidence',method_rows=len(methods),contrast_rows=len(contrasts),
        unknown_usage=0,new_model_calls=0,new_statistical_resampling=0,output=str(out),review=str(report_dir/'local_paper_claim_review.html'),figures=image_paths)),flush=True)


if __name__=='__main__':main()

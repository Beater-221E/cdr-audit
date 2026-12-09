#!/usr/bin/env python3
"""Read-only local asset audit; counts real IDs, duplicate events and calendar support."""
import argparse,ast,hashlib,html,json
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np


def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def iso(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
def cutoff(s):return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def scan(path,raw_format=None,cutoffs=()):
    users=set();items=set();times=[];ratings=Counter();events=Counter();by_user=defaultdict(list)
    splits=Counter();rating_missing=0
    for line in Path(path).open(encoding='latin-1' if raw_format else 'utf-8'):
        if raw_format:
            row=line.rstrip().split('::' if raw_format=='ml1m' else '\t')
            u,i,r,t=row;u,i=str(u),str(i);r,t=float(r),int(t)
        else:
            row=json.loads(line);u,i=str(row['user_id']),str(row['item_id']);t=int(row['timestamp'])
            r=float(row['rating']) if 'rating' in row else None;splits[row.get('split','missing')]+=1
        users.add(u);items.add(i);times.append(t);events[(u,i,t)]+=1;by_user[u].append((t,i,r))
        if r is None:rating_missing+=1
        else:ratings[str(r)]+=1
    for rows in by_user.values():rows.sort(key=lambda r:(r[0],r[1]))
    summary={'path':str(path),'events':len(times),'users':len(users),'items':len(items),
             'user_id_all_numeric':all(u.isdecimal() for u in users),
             'user_id_length_counts':dict(Counter(map(len,users))),
             'rating_counts':dict(ratings),'rating_missing':rating_missing,'split_counts':dict(splits),
             'duplicate_user_item_time_extra_rows':sum(v-1 for v in events.values()),
             'min_timestamp':min(times),'max_timestamp':max(times),
             'timestamp_quantiles':{str(q):int(np.quantile(times,q)) for q in [.1,.5,.8,.9]},
             'dates_are_calendar_plausible':min(times)>315532800 and max(times)<2051222400}
    if summary['dates_are_calendar_plausible']:
        summary['min_utc']=iso(min(times));summary['max_utc']=iso(max(times))
        summary['quantile_utc']={q:iso(t) for q,t in summary['timestamp_quantiles'].items()}
    calendar=[]
    for date in cutoffs:
        cut=cutoff(date);pre=post=both=unique=positive=warm=0;catalog_pre=set()
        for t,i,_ in (e for rows in by_user.values() for e in rows):
            if t<cut:pre+=1;catalog_pre.add(i)
            else:post+=1
        for rows in by_user.values():
            before=[r for r in rows if r[0]<cut];after=[r for r in rows if r[0]>=cut]
            if before and after:
                both+=1;first=after[0][0];block=[r for r in after if r[0]==first]
                if len(block)==1:
                    unique+=1;positive+=block[0][2] is not None and block[0][2]>=4
                    warm+=block[0][1] in catalog_pre
        calendar.append({'cutoff_utc':date+'T00:00:00Z','pre_events':pre,'post_events':post,
            'users_with_prefix_and_future':both,'unique_first_future_timestamp_users':unique,
            'unique_first_target_rating_ge4':positive,'unique_first_target_in_pre_catalog':warm,
            'caveat':'Catalog presence here precedes evaluation-user exclusion; final cohort must recompute warm coverage after exclusion.'})
    summary['calendar_cutoff_candidates']=calendar
    return summary,users,items,events,by_user


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='../llm4rec-bias-Integrated/data');p.add_argument('--output',default='reports/discovery_v3/semantic/new_data_audit');a=p.parse_args()
    data=Path(a.data);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    specs=[('amazon23/Industrial_and_Scientific',['2020-01-01','2021-01-01','2022-01-01']),
           ('amazon23/Office_Products',['2020-01-01','2021-01-01','2022-01-01'])]
    datasets=[];amz=[]
    for name,cuts in specs:
        root=data/'processed'/name
        result=scan(root/'interactions.jsonl',cutoffs=cuts);summary=result[0]
        summary['dataset']=name;summary['processing_stats']=json.loads((root/'stats.json').read_text())
        meta=json.loads((root/'item_meta.json').read_text())
        summary['metadata_items']=len(meta);summary['events_catalog_has_metadata']=len(result[2]&set(meta))/len(result[2])
        summary['metadata_nonempty_fields']={field:sum(bool(str(v.get(field,'')).strip()) for v in meta.values()) for field in ['title','categories','brand','description']}
        del meta;datasets.append(summary);amz.append(result);print('scanned',name,flush=True)
    _,ua,ia,ea,ha=amz[0];_,ub,ib,eb,hb=amz[1]
    shared_users=ua&ub;shared_items=ia&ib;shared_events=set(ea)&set(eb)
    shared_event_users={u for u,i,t in shared_events};shared_pairs={(u,i) for u,i,t in ea}&{(u,i) for u,i,t in eb}
    distinct_both=0;only_shared_items=0;source_exclusive_counts=[]
    for user in shared_users:
        ai={i for t,i,r in ha[user]};bi={i for t,i,r in hb[user]}
        distinct_both+=bool(ai-bi) and bool(bi-ai)
        only_shared_items+=ai==bi
        source_exclusive_counts.append((len(ai-bi),len(bi-ai)))
    cross={'dataset_pair':[x[0] for x in specs],'shared_original_user_ids':len(shared_users),
        'shared_original_item_ids':len(shared_items),'shared_user_item_pairs':len(shared_pairs),
        'shared_exact_user_item_time_keys':len(shared_events),
        'shared_exact_event_rows_counted_with_min_multiplicity':sum(min(ea[k],eb[k]) for k in shared_events),
        'shared_users_with_exact_duplicated_event':len(shared_event_users),
        'shared_users_with_domain_exclusive_items_on_both_sides':distinct_both,
        'shared_users_with_identical_item_sets':only_shared_items,
        'id_check':'Both processed domains retain long alphanumeric native Amazon23 IDs. Shared IDs are not local numeric remappings. Source loader implementation is recorded separately.',
        'interpretation':'Same-platform overlapping categories, not cross-platform. Exact duplicated reviews are repeated evidence, not cross-domain transfer. Source-only histories must deduplicate global ASIN+user+timestamp and enforce strict t<query; first future duplicated event at equal timestamp must not leak through the other category.'}
    cross_cutoffs=[]
    for date in ['2020-01-01','2021-01-01','2022-01-01']:
        cut=cutoff(date)
        for direction,target,source in [('Industrial<-Office',ha,hb),('Office<-Industrial',hb,ha)]:
            both=unique=withsource=nonduplicate_source=source_novel_item=0
            for user in shared_users:
                before=[r for r in target[user] if r[0]<cut];after=[r for r in target[user] if r[0]>=cut]
                if not(before and after):continue
                both+=1;t=after[0][0];block=[r for r in after if r[0]==t]
                if len(block)!=1:continue
                unique+=1;source_before=[r for r in source[user] if r[0]<t]
                withsource+=bool(source_before)
                target_before={(i,ts) for ts,i,r in target[user] if ts<t}
                nonduplicate_source+=any((i,ts) not in target_before for ts,i,r in source_before)
                # Global previously seen item exclusion is a separate policy;
                # here only count whether genuinely new source items exist.
                source_novel_item+=any(i not in {i0 for ts0,i0,r0 in target[user] if ts0<t} for ts,i,r in source_before)
            cross_cutoffs.append({'cutoff_utc':date+'T00:00:00Z','direction':direction,
                'shared_users_with_target_prefix_and_future':both,'unique_first_target_timestamp':unique,
                'with_prequery_source':withsource,'with_nonduplicate_source_event':nonduplicate_source,
                'with_source_item_absent_from_target_prefix':source_novel_item})
    cross['calendar_cross_domain_coverage']=cross_cutoffs;dump(out/'amazon23_cross_domain.json',cross)
    # Free the large review dictionaries before scanning raw movie ratings.
    del amz,ha,hb,ea,eb,result
    for name,fmt,cuts in [('ml-100k','ml100k',['1997-12-01','1998-01-01','1998-02-01']),
                          ('ml-1m','ml1m',['2000-10-01','2000-12-01','2001-01-01'])]:
        root=data/'raw/movielens';path=root/('u.data' if fmt=='ml100k' else 'ratings.dat')
        result=scan(path,raw_format=fmt,cutoffs=cuts);summary=result[0]
        summary['dataset']='raw/movielens/'+name
        summary['metadata_path']=str(root/('u.item' if fmt=='ml100k' else 'movies.dat'))
        summary['metadata_format']='latin-1 pipe-separated u.item: item ID,title,release date,URL,19 genre indicators' if fmt=='ml100k' else 'latin-1 movies.dat: itemID::title::pipe-separated genres'
        summary['rating_semantics']='All original 1–5 ratings retained; timestamp is rating submission, not confirmed watch time; rating batches can tie.'
        datasets.append(summary);print('scanned raw',name,flush=True)
    release=data/'processed/amazon18/Office_Products-release'
    release_stats=json.loads((release/'stats.json').read_text())
    release_note={'dataset':'amazon18/Office_Products-release','processing_stats':release_stats,
        'reject_calendar_or_unverified_identity_merge':True,
        'reason':'timestamp_is_ordinal=true, locally encoded A<number> users/numeric items, no rating field in observed interaction schema. Do not merge with native-ID Amazon18 Industrial or interpret ordinals as calendar seconds without original mappings.'}
    datasets.append(release_note)
    source_root=data.parent/'src/llm4rec/data';loaders=[]
    for file in ['amazon23.py','movielens.py']:
        path=source_root/file;text=path.read_text();tree=ast.parse(text)
        loaders.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'functions':[{'name':n.name,'line':n.lineno} for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))],
            'id_handling_lines':[{'line':i+1,'text':line.strip()} for i,line in enumerate(text.splitlines()) if ('user_id' in line or 'reviewerID' in line or 'timestamp' in line)][:60]})
    dump(out/'datasets.json',datasets);dump(out/'loaders.json',loaders)
    recommendations={'best_independent_negative_feedback_pilot':'raw MovieLens ml-100k u.data + u.item; all100k original ratings, small and immediately readable. ml-1m ratings.dat+movies.dat is larger independent domain follow-up. Existing processed versions discard ratings<4.',
        'movie_cutoff_proposals':'Choose a listed round calendar cutoff based only on cohort coverage and freeze before model evaluation; retain strict first-future timestamp policy or explicitly evaluate next timestamp block. Do not silently impose item order within tied rating batches.',
        'amazon23':'Positive-only processed domains can test memory/tool interfaces on a larger modern corpus. Cross-domain overlap must distinguish original new source events from duplicated category listings. Raw gz reviews exist if negative feedback is needed; new temporal/feedback preprocessing is required.',
        'no_confirmation_claim':'These are new asset/coverage audits, not model results. Freeze independent user selection and all preprocessing before evaluating a new hypothesis. Do not relabel prior782 development requests as confirmation.',
        'preprocessing_caveats':'Existing processed Amazon23 and MovieLens use full-period filtering and per-user holdout split labels; rebuild a global temporal split and exclude selected evaluation users from collaborative training. Static metadata is untimed.'}
    dump(out/'recommendations.json',recommendations)
    body='<!doctype html><meta charset="utf-8"><title>Independent dataset audit</title><style>body{max-width:1200px;margin:35px auto;font:15px/1.6 system-ui;padding:20px}pre{white-space:pre-wrap;background:#f4f4f4;padding:15px}</style><h1>可独立推进的新数据审计</h1><p>只读真实ID、日期、评分及元数据检查；没有训练或评价新模型，未按推荐效果选择队列。</p>'
    body+='<h2>Amazon23真实跨域与重复证据</h2><pre>'+html.escape(json.dumps(cross,indent=2,ensure_ascii=False))+'</pre>'
    body+='<h2>全部数据与自然日历候选</h2><pre>'+html.escape(json.dumps(datasets,indent=2,ensure_ascii=False))+'</pre>'
    body+='<h2>可复用入口与限制</h2><pre>'+html.escape(json.dumps(recommendations,indent=2,ensure_ascii=False))+'</pre><p><a href="loaders.json">现有loader函数和原ID处理代码行</a></p>'
    (out/'results.html').write_text(body)
    dump(out/'manifest.json',{'read_only':True,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'no_model_metrics_or_model_selected_cutoffs':True,'dataset_summaries':len(datasets)})
    print(json.dumps({'complete':True,'output':str(out),'amazon23_shared_users':len(shared_users),'amazon23_shared_items':len(shared_items),'amazon23_duplicated_events':len(shared_events)},indent=2))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Read-only reconstruction of retained rankings/caches; never loads a model."""
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/memory_mechanism_v1'
OLD = ROOT / 'runs/cross_domain_memory_use_v1'
REV = ROOT / 'runs/memory_revision_v1'
ORDER = ROOT / 'runs/memory_order_mechanism_v1'
READS = {}
REQUIRED = '''runs/cross_domain_memory_use_v1/protocol.json
runs/cross_domain_memory_use_v1/analysis/confirmation.json
runs/cross_domain_memory_use_v1/prepared/confirmation.json
runs/cross_domain_memory_use_v1/reader/confirmation/readers/
runs/cross_domain_memory_use_v1/reader/confirmation/writers/
runs/memory_revision_v1/protocol.json
runs/memory_revision_v1/prepared/hard5.json
runs/memory_revision_v1/prepared/donor_facts.json
runs/memory_revision_v1/reader/records/LF_hard5/
runs/memory_revision_v1/reader/records/LM_hard5/
runs/memory_revision_v1/reader/records/LDF/
runs/memory_revision_v1/encoder/token_manifest.json
runs/memory_revision_v1/encoder/cache/
runs/memory_revision_v1/encoder/fusion_confirmation.json
runs/memory_order_mechanism_v1/protocol.json
runs/memory_order_mechanism_v1/prepared/episodes.json
runs/memory_order_mechanism_v1/reader/
reports/memory_revision_v1/analysis.json
reports/memory_revision_v1/effects.csv
reports/memory_revision_v1/means.csv
reports/memory_revision_v1/per_user.csv
reports/memory_revision_v1/ai_review_report.json
reports/memory_order_mechanism_v1/analysis.json
reports/memory_order_mechanism_v1/effects.csv
reports/memory_order_mechanism_v1/means.csv
reports/memory_order_mechanism_v1/claim_assessment.txt
reports/memory_order_mechanism_v1/conclusion_update_after_order_20261115.txt
reports/summary_mechanism_reassessment_20261115/diagnostics.json
reports/summary_mechanism_reassessment_20261115/decomposition.csv
scripts/analyze_memory_revision.py
scripts/analyze_memory_order_mechanism.py
scripts/prepare_memory_order_mechanism.py
scripts/run_memory_order_mechanism.py
paper/aaai_workshop_memory_audit_v3/main.tex
paper/aaai_workshop_memory_audit_v3/supplementary.tex'''.splitlines()


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
                      default=lambda v: v.item() if isinstance(v, np.generic) else str(v))


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def read(path):
    p = Path(path)
    data = p.read_bytes()
    READS[str(p.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                                     default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + '\n')


def frame(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, na_rep='NA')


def field(text, label):
    m = re.search(r'(?:^|; )' + re.escape(label) + r': (.*?)(?=; (?:Title|Category|Brand): |$)', text)
    return m.group(1).strip() if m else ''


def category_terms(text):
    return {x.strip().casefold() for x in field(text, 'Category').split('>')[1:] if x.strip()}


def in_text(x, text):
    return bool(x) and re.search(r'(?<!\w)' + re.escape(x.casefold()) + r'(?!\w)', text.casefold()) is not None


def frac(values, text):
    return sum(in_text(v, text) for v in values) / len(values) if values else None


def evidence(record):
    payload = record['request_payload']
    return json.loads(payload['messages'][1]['content']).get('source_evidence')


def score(ranking, alias):
    rank = ranking.index(alias) + 1 if alias in ranking else None
    return rank, int(rank is not None), 1 / math.log2(rank + 1) if rank else 0.


def record_index(path):
    result = {}
    for p in sorted(path.glob('*.json')):
        d = read(p)
        key = (d['user_id'], d['condition'])
        assert key not in result, ('duplicate', key)
        result[key] = d
    return result


def init():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = []
    for rel in REQUIRED:
        p = ROOT / rel
        row = {'path': rel, 'exists': p.exists(), 'kind': 'directory' if p.is_dir() else 'file'}
        if p.is_file():
            raw = p.read_bytes()
            row.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            READS[rel] = row['sha256']
            if p.suffix == '.json': json.loads(raw)
            elif p.suffix == '.csv': list(csv.DictReader(raw.decode().splitlines()))
            else: raw.decode()
        elif p.is_dir(): row['children'] = len(list(p.iterdir()))
        inventory.append(row)
    frame('input_inventory.csv', inventory)
    missing = [r['path'] for r in inventory if not r['exists']]
    if missing: raise RuntimeError('Required input missing: ' + str(missing))
    plan = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'model_calls': 0,
        'status': 'post-hoc diagnostic specification fixed before new feature associations; not prospective preregistration',
        'known_results_before_specification': 'All published IO/CV, revision and order aggregate results, original hit decomposition and AI review were already observed.',
        'cohorts': {'IO': 840, 'CV': 372}, 'control_sampling': 'All unchanged hit-membership users; no outcome-dependent matching or subsampling.',
        'group_definition': 'lost=LF hit LM miss; gained=LM hit LF miss; unchanged=both hit or both miss (not NDCG equality).',
        'feature_rules': 'Literal case-insensitive word-boundary brand/model/date/rating coverage; model token must include letter and digit; category overlap excludes root category. Heuristics, not factual labels.',
        'semantic_features': 'Only corrected retained Qwen3 cache; validate canonical-text hashes, adapter/content/vector metadata, and norm; raw dot products, candidate rank, target minus tenth non-target margin. No new embedding.',
        'inclusion_model': 'Paired candidate inclusion difference, user-fixed-effects linear probability association; exactly log(CF rank), within-user centered simM-simF, and source brand overlap. Three simultaneous 98.333% CIs and pointwise 95%; donor-component target-domain stratified 10000 bootstrap seed 20261111. No target regression with 32 discordances.',
        'missing': 'Explicit NA; missing embeddings never regenerated; rank outside reader top10 is censored/NA, not 11 or 51.',
        'stopping': 'No mechanism selected solely by a diagnostic p value or outcome-selected group. No new model calls. Unstable or unavailable proxy evidence => defer mechanism experiment.',
    }
    pp = OUT / 'diagnostic_analysis_plan.json'
    if not pp.exists(): dump(pp.name, plan)
    return inventory


class Cache:
    def __init__(self):
        manifest = read(REV / 'encoder/token_manifest.json')
        self.docs = {x['text_sha256']: x for x in manifest['documents']}
        dirs = [p for p in (REV / 'encoder/cache').iterdir() if p.is_dir()]
        assert len(dirs) == 1
        self.base = dirs[0]
        self.vecs, self.audit = {}, {}

    def get(self, text):
        key = digest(text)
        if key in self.vecs: return self.vecs[key]
        doc, path = self.docs.get(key), self.base / (key + '.npz')
        status = 'verified'
        if doc is None: status = 'text_not_in_retained_manifest'
        elif not path.exists(): status = 'manifest_entry_cache_missing'
        if status != 'verified':
            self.audit[key] = {'text_sha256': key, 'status': status, 'text_chars': len(text)}
            self.vecs[key] = None
            return None
        raw = path.read_bytes()
        import io
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            v = z['vector'].copy()
            meta = json.loads(str(z['metadata'].item()))
        assert meta['text_sha256'] == key
        assert meta['adapter_identity_sha256'] == self.base.name
        assert meta['content_ids_sha256'] == doc['content_ids_sha256']
        assert meta['ranges'] == doc['ranges']
        assert meta['vector_sha256'] == hashlib.sha256(v.tobytes()).hexdigest()
        assert v.ndim == 1 and np.isfinite(v).all() and abs(np.linalg.norm(v) - 1) < 1e-4
        self.vecs[key] = v
        self.audit[key] = {'text_sha256': key, 'status': status, 'text_chars': len(text),
                           'content_tokens': doc['content_tokens'], 'cache_sha256': hashlib.sha256(raw).hexdigest(),
                           'vector_sha256': meta['vector_sha256'], 'adapter_identity': self.base.name}
        return v

    def tokens(self, text):
        return self.docs.get(digest(text), {}).get('content_tokens')


def ai_labels():
    base = ROOT / 'reports/memory_boundary_supplement_v1/ai_review'
    cases = read(ROOT / 'runs/memory_boundary_supplement_v1/human_review/reviewer_materials/cases.json')
    a = {r['review_id']: r for r in read(base / 'reviewer_A.json')['records']}
    b = {r['review_id']: r for r in read(base / 'reviewer_B.json')['records']}
    labels = {'factual_contradiction': 'factual_contradiction', 'unsupported_claim': 'unsupported_claim',
              'omitted_model': 'omitted_model_or_specification', 'omitted_date': 'omitted_date',
              'omitted_rating': 'omitted_rating', 'omitted_brand': 'omitted_product_or_brand'}
    result = {}
    for c in cases:
        # Source+summary matching avoids any dependence on outcome-key labels.
        key = (digest(c['source_facts']), digest(c['summary']))
        row = {'ai_review_id': c['review_id']}
        for short, original in labels.items():
            left, right = str(a[c['review_id']][original]), str(b[c['review_id']][original])
            row['ai_' + short] = left if left == right else 'DISAGREE'
            row['ai_' + short + '_A'], row['ai_' + short + '_B'] = left, right
        assert key not in result
        result[key] = row
    return result


def bootstrap_mean(data, values, level=.95):
    # Existing paired component bootstrap is imported, not its analysis runner.
    from analyze_memory_revision import bootstrap_effect
    component_counts = data.groupby('target_domain').donor_component_id.nunique()
    if not len(data) or (component_counts < 2).any():
        return {'estimate': float(np.mean(values)) if len(data) else None,
                'ci_low': None, 'ci_high': None, 'confidence_level': level,
                'n_users': len(data), 'n_components': int(component_counts.sum()),
                'interval_status': 'not_estimated_insufficient_components_in_stratum',
                'resamples': 0, 'seed': 20261111}
    result = bootstrap_effect(np.asarray(values, float), data.to_dict('records'), np.ones(len(data), bool), level)
    # The imported routine was designed for NDCG. Its 0.01 interpretation does
    # not transfer to cosine margins, conditional risks, or regression units.
    for key in ['material_positive_threshold', 'ci_excludes_material_positive']:
        result.pop(key, None)
    return result


def main():
    init()
    print('Inventory and diagnostic specification written.', flush=True)
    original = read(OLD / 'prepared/confirmation.json')
    hard = {r['user_id']: r for r in read(REV / 'prepared/hard5.json')}
    donor = {r['user_id']: r for r in read(REV / 'prepared/donor_facts.json')}
    order_episodes = read(ORDER / 'prepared/episodes.json')
    order_by = {(r['cohort'], r['user_id']): r for r in order_episodes}
    originals = record_index(OLD / 'reader/confirmation/readers')
    revision = {}
    for arm in ['LDF', 'LF_hard5', 'LM_hard5']:
        revision.update(record_index(REV / 'reader/records' / arm))
    ordered = {}
    for arm in ['LF_hash', 'LM_hash']:
        for p in sorted((ORDER / 'reader/records' / arm).glob('*.json')):
            r = read(p); ordered[(r['cohort'], r['user_id'], arm)] = r
    writers = {r['user_id']: r for r in [read(p) for p in sorted((OLD / 'reader/confirmation/writers').glob('*.json'))]}
    labels, cache = ai_labels(), Cache()
    fusion = {r['user_id']: r for r in read(REV / 'encoder/fusion_confirmation.json')}
    episodes = [('IO', r) for r in original] + [('CV', r) for r in order_episodes if r['cohort'] == 'CV']
    assert len(episodes) == 1212 and len({r['user_id'] for _, r in episodes}) == 1212
    process, similar, swaps, ranking_rows, fusion_rows, fusion_pair_rows = [], [], [], [], [], []
    candidate_fields = ['user_id', 'cohort', 'donor_component_id', 'target_domain', 'condition', 'candidate_pool',
                        'item_id', 'alias', 'included_top10', 'reader_rank', 'cf_rank', 'cf_score', 'candidate_text',
                        'candidate_brand', 'candidate_category', 'target_flag', 'sim_to_F', 'sim_to_M',
                        'source_brand_overlap', 'source_category_overlap', 'summary_brand_mention',
                        'reader_valid', 'prompt_position', 'text_sha256', 'similarity_status']
    candidate_count = 0
    metric_checks, max_metric_error, similarity_max_error = 0, 0., 0.
    reference = pd.read_csv(ROOT / 'reports/memory_revision_v1/per_user.csv').set_index('user_id')
    with (OUT / 'candidate_table.csv').open('w', newline='') as fh:
        cw = csv.DictWriter(fh, fieldnames=candidate_fields); cw.writeheader()
        for n, (cohort, ep) in enumerate(episodes):
            uid = ep['user_id']; oe = order_by[(cohort, uid)]
            records = {}
            if cohort == 'IO':
                for arm in ['L0', 'LF', 'LM', 'LD']: records[arm] = originals[(uid, arm)]
                for arm in ['LDF', 'LF_hard5', 'LM_hard5']: records[arm] = revision[(uid, arm)]
            else:
                for arm in ['LF', 'LM']: records[arm] = read(ROOT / oe['baseline_records'][arm])
            for arm in ['LF_hash', 'LM_hash']: records[arm] = ordered[(cohort, uid, arm)]
            F, M = evidence(records['LF']), evidence(records['LM'])
            assert F == ep['source_text'] and isinstance(M, str)
            if cohort == 'IO': assert writers[uid]['summary'] == M
            component = records['LF'].get('donor_component_id', uid) if cohort == 'IO' else uid
            facts = ep['source_evidence']; texts = [f['text'] for f in facts]
            brands = sorted({field(t, 'Brand') for t in texts if field(t, 'Brand')})
            categories = set().union(*(category_terms(t) for t in texts))
            models = sorted({v for t in texts for v in re.findall(r'\b[A-Za-z0-9][A-Za-z0-9._/-]*\b', field(t, 'Title'))
                             if re.search('[A-Za-z]', v) and re.search('[0-9]', v)})
            dates = sorted({f['date'] for f in facts}); ratings = sorted({f"{f['rating']:g}/5" for f in facts})
            row = {'user_id': uid, 'cohort': cohort, 'source_domain': ep['source_domain'], 'target_domain': ep['target_domain'],
                   'donor_component_id': component, 'source_count': len(facts), 'source_chars': sum(map(len, texts)),
                   'source_history_count': ep.get('metadata', {}).get('source_history_count'),
                   'F_chars': len(F), 'M_chars': len(M), 'M_words': len(M.split()),
                   'F_tokens': cache.tokens(F), 'M_tokens': cache.tokens(M), 'tokenizer_scope': 'retained Qwen3 embedding tokenizer',
                   'brand_frac': frac(brands, M), 'model_frac': frac(models, M), 'date_frac': frac(dates, M), 'rating_frac': frac(ratings, M),
                   'truncated_fields': None, 'fields_at_character_cap': sum(len(field(t, k)) == lim for t in texts for k, lim in [('Title',160),('Category',100),('Brand',60)]),
                   'has_review_text': False, 'summary_fallback': oe['own_summary_fallback'],
                   'summary_fallback_affected': records['LF'].get('sensitivity_exclude_summary_fallback', oe['own_summary_fallback']),
                   'writer_model': writers[uid]['model'] if cohort == 'IO' else None,
                   'reader_model': records['LF'].get('model', records['LF'].get('response_model')),
                   'condition_order': canonical(records['LF'].get('condition_order')) if records['LF'].get('condition_order') else None,
                   'candidate_order': 'CF_sorted', 'cf_score_visible': True, 'evidence_position': 'after_candidates',
                   'natural_cf_top50_contains_target': ep.get('metadata', {}).get('natural_cf_top50_contains_target')}
            row.update(labels.get((digest(F), digest(M)), {}))
            if cohort == 'IO':
                row['donor_time_valid'] = all(f['timestamp'] < ep['target_timestamp'] for f in donor[uid]['source_evidence'])
            rankings = {k: r['ranking'] for k, r in records.items()}
            candidates = ep['candidates']; amap = {c['alias']: c for c in candidates}
            target = next(c['alias'] for c in candidates if c['item_id'] == ep['target_item_id'])
            assert len(candidates) == 50 and len(amap) == 50
            row['target_alias'] = target; row['target_cf_rank'] = amap[target]['cf_rank']
            row['target_cf_score'] = amap[target]['cf_score']; row['target_in_cf_top10'] = row['target_cf_rank'] <= 10
            row['C_ndcg'] = 1/math.log2(row['target_cf_rank'] + 1) if row['target_in_cf_top10'] else 0.
            for arm in ['L0','LF','LM','LD','LDF','LF_hash','LM_hash','LF_hard5','LM_hard5']:
                if arm not in records:
                    for suffix in ['ndcg','hit','target_rank']: row[arm+'_'+suffix] = None
                    continue
                rec, rank = records[arm], rankings[arm]
                pool = hard[uid] if arm.endswith('hard5') else ep
                allowed = {c['alias']: c for c in pool['candidates']}
                ta = next(c['alias'] for c in pool['candidates'] if c['item_id'] == ep['target_item_id'])
                assert len(rank) == len(set(rank)) == 10 and set(rank) <= set(allowed)
                payload = json.loads(rec['request_payload']['messages'][1]['content'])
                shown = payload['candidates']; assert {c['alias'] for c in shown} == set(allowed)
                for c in shown:
                    ac = allowed[c['alias']]
                    assert c['text'] == ac['text'] and c['cf_rank'] == ac['cf_rank'] and c['cf_score'] == ac['cf_score']
                if not rec['valid']: assert rank == pool['cf_ranking'][:10]
                tr, hit, ndcg = score(rank, ta)
                row.update({arm+'_target_rank': tr, arm+'_hit': hit, arm+'_ndcg': ndcg,
                            'reader_invalid_'+arm: not rec['valid'], 'prompt_tokens_'+arm: rec.get('usage',{}).get('prompt_tokens',rec.get('prompt_tokens'))})
                for j,c in enumerate(shown):
                    ranking_rows.append({'user_id':uid,'cohort':cohort,'condition':arm,'candidate_pool':'hard5' if arm.endswith('hard5') else 'original',
                                         'alias':c['alias'],'item_id':allowed[c['alias']]['item_id'],'target_flag':c['alias']==ta,
                                         'rank':rank.index(c['alias'])+1 if c['alias'] in rank else None,'valid':rec['valid']})
                if cohort == 'IO':
                    key = arm+'_ndcg10'
                    if key in reference:
                        err = abs(ndcg - float(reference.loc[uid,key])); max_metric_error=max(max_metric_error,err); metric_checks+=1
                        assert err < 1e-12
            hitf, hitm = row['LF_hit'], row['LM_hit']
            row.update(common_hit_LM_LF=bool(hitf and hitm), LM_only_hits=int(hitm and not hitf), LF_only_hits=int(hitf and not hitm),
                       LM_only_hit_ranks=row['LM_target_rank'] if hitm and not hitf else None,
                       LF_only_hit_ranks=row['LF_target_rank'] if hitf and not hitm else None,
                       rank_diff_LM_LF=row['LF_target_rank']-row['LM_target_rank'] if hitf and hitm else None,
                       common_hit_ndcg_diff=row['LM_ndcg']-row['LF_ndcg'] if hitf and hitm else None,
                       ndcg_diff_LM_LF=row['LM_ndcg']-row['LF_ndcg'],
                       case_group='lost' if hitf and not hitm else 'gained' if hitm and not hitf else 'unchanged')
            out = [a for a in rankings['LF'] if a not in rankings['LM']]
            ins = [a for a in rankings['LM'] if a not in rankings['LF']]
            row['swapped_out_items'] = canonical([amap[a]['item_id'] for a in out]); row['swapped_in_items'] = canonical([amap[a]['item_id'] for a in ins])
            row['swapped_out_cf_ranks'] = canonical([amap[a]['cf_rank'] for a in out]); row['swapped_in_cf_ranks'] = canonical([amap[a]['cf_rank'] for a in ins])
            row['n_swapped_in'] = len(ins); row['top10_membership_unchanged'] = not ins
            row['target_brand_mentioned_M'] = in_text(field(amap[target]['text'],'Brand'), M)
            row['target_category_mentioned_M'] = any(in_text(x,M) for x in category_terms(amap[target]['text']))
            vf, vm = cache.get(F), cache.get(M)
            sim_by_pool = {}
            for pname, pool in [('original',ep)] + ([('hard5',hard[uid])] if cohort=='IO' else []):
                simdata={}
                for c in pool['candidates']:
                    v = cache.get(c['text']); a=c['alias']
                    sf = float(np.dot(vf,v)) if vf is not None and v is not None else None
                    sm = float(np.dot(vm,v)) if vm is not None and v is not None else None
                    sr={'user_id':uid,'cohort':cohort,'donor_component_id':component,'target_domain':ep['target_domain'],
                        'candidate_pool':pname,'alias':a,'item_id':c['item_id'],'target_flag':c['item_id']==ep['target_item_id'],
                        'cf_rank':c['cf_rank'],'cf_score':c['cf_score'],'sim_to_F':sf,'sim_to_M':sm,
                        'candidate_brand':field(c['text'],'Brand'),'candidate_category':field(c['text'],'Category'),
                        'source_brand_overlap':int(any(in_text(b,field(c['text'],'Brand')) or in_text(field(c['text'],'Brand'),b) for b in brands)) if field(c['text'],'Brand') and brands else None,
                        'source_category_overlap':len(categories & category_terms(c['text']))/len(categories | category_terms(c['text'])) if categories | category_terms(c['text']) else None,
                        'summary_brand_mention':in_text(field(c['text'],'Brand'),M), 'text_sha256':digest(c['text']),
                        'similarity_status':'verified_corrected_cache' if sf is not None and sm is not None else 'missing_retained_cache',
                        'case_group':row['case_group'], 'swap_role':('LM_only' if a in ins else 'LF_only' if a in out else 'common_selected' if a in rankings['LF'] else 'neither') if pname=='original' else None}
                    simdata[a]=sr;similar.append(sr)
                    if cohort=='IO' and pname=='original':
                        for typ,val in [('F',sf),('M',sm)]:
                            assert val is not None
                            err=abs(val-fusion[uid]['dense_scores'][typ][a]);similarity_max_error=max(similarity_max_error,err)
                            assert err < 2e-6
                sim_by_pool[pname]=simdata
            sdf=sim_by_pool['original']
            for typ,col in [('F','sim_to_F'),('M','sim_to_M')]:
                if all(c[col] is not None for c in sdf.values()):
                    dense=sorted(sdf,key=lambda a:(-sdf[a][col],amap[a]['item_id']))
                    row['target_dense_rank_'+typ]=dense.index(target)+1
                    row['target_sim_'+typ]=sdf[target][col]
                    negatives=sorted([c[col] for a,c in sdf.items() if a!=target],reverse=True)
                    row['target_margin10_'+typ]=sdf[target][col]-negatives[9]
                else:
                    row['target_dense_rank_'+typ]=row['target_sim_'+typ]=row['target_margin10_'+typ]=None
            for arm, rec in records.items():
                pname='hard5' if arm.endswith('hard5') else 'original';pool=hard[uid] if pname=='hard5' else ep
                shown=json.loads(rec['request_payload']['messages'][1]['content'])['candidates'];pos={c['alias']:i+1 for i,c in enumerate(shown)}
                for c in pool['candidates']:
                    sr=sim_by_pool[pname][c['alias']]; rank=rankings[arm]
                    cr={k:sr.get(k) for k in candidate_fields}
                    cr.update(condition=arm,included_top10=int(c['alias'] in rank),reader_rank=rank.index(c['alias'])+1 if c['alias'] in rank else None,
                              candidate_text=c['text'],reader_valid=rec['valid'],prompt_position=pos[c['alias']])
                    cw.writerow({k:'NA' if v is None else int(v) if isinstance(v,bool) else v for k,v in cr.items()});candidate_count+=1
            swap={'user_id':uid,'cohort':cohort,'target_domain':ep['target_domain'],'donor_component_id':component,
                  'case_group':row['case_group'],'target_in_cf_top10':row['target_in_cf_top10'],'target_cf_rank':row['target_cf_rank'],
                  'LF_target_rank':row['LF_target_rank'],'LM_target_rank':row['LM_target_rank'],'n_swap_in':len(ins),'n_swap_out':len(out),
                  'swapped_in_aliases':canonical(ins),'swapped_out_aliases':canonical(out)}
            for role,aliases in [('in',ins),('out',out)]:
                for k in ['cf_rank','sim_to_F','sim_to_M','source_brand_overlap','source_category_overlap','summary_brand_mention']:
                    vals=[sdf[a][k] for a in aliases if sdf[a][k] is not None]
                    swap[role+'_'+k+'_mean']=float(np.mean(vals)) if vals else None
                swap[role+'_brands']=canonical([sdf[a]['candidate_brand'] for a in aliases])
                swap[role+'_categories']=canonical([sdf[a]['candidate_category'] for a in aliases])
            swaps.append(swap)
            if cohort=='IO':
                # Exact RRF comparison: CF contribution fixed, text contribution can move a competitor across target.
                dr={typ:{a:i+1 for i,a in enumerate(sorted(sdf,key=lambda a:(-sdf[a][col],amap[a]['item_id'])))} for typ,col in [('F','sim_to_F'),('M','sim_to_M')]}
                fs={typ:{a:.5/(60+amap[a]['cf_rank'])+.5/(60+dr[typ][a]) for a in amap} for typ in ['F','M']}
                ranks={typ:sorted(amap,key=lambda a:(-fs[typ][a],amap[a]['item_id'])) for typ in ['F','M']}
                fr={'user_id':uid,'target_domain':ep['target_domain'],'donor_component_id':component,'target_cf_rank':row['target_cf_rank'],
                    'dense_F_rank':dr['F'][target],'dense_M_rank':dr['M'][target],
                    'fusion_F_rank':ranks['F'].index(target)+1,'fusion_M_rank':ranks['M'].index(target)+1,
                    'fusion_F_hit':target in ranks['F'][:10],'fusion_M_hit':target in ranks['M'][:10]}
                for a in amap:
                    if a==target:continue
                    cf_term=.5/(60+amap[target]['cf_rank'])-.5/(60+amap[a]['cf_rank'])
                    ft=.5/(60+dr['F'][target])-.5/(60+dr['F'][a]);mt=.5/(60+dr['M'][target])-.5/(60+dr['M'][a])
                    aheadF=ranks['F'].index(a)<ranks['F'].index(target);aheadM=ranks['M'].index(a)<ranks['M'].index(target)
                    if aheadF != aheadM:
                        fusion_pair_rows.append({'user_id':uid,'competitor_alias':a,'competitor_item_id':amap[a]['item_id'],'target_alias':target,
                                                 'cf_margin':cf_term,'text_margin_F':ft,'text_margin_M':mt,
                                                 'fusion_margin_F':cf_term+ft,'fusion_margin_M':cf_term+mt,'competitor_overtakes_target':aheadM})
                fusion_rows.append(fr)
            process.append(row)
            if (n+1)%100==0:print('Reconstructed',n+1,'users;',candidate_count,'candidate-condition rows; cache texts',len(cache.audit),flush=True)
    frame('process_table.csv',process);frame('similarity_table.csv',similar);frame('swap_summary.csv',swaps)
    frame('retained_rankings.csv',ranking_rows);frame('fusion_path_table.csv',fusion_rows);frame('fusion_crossing_pairs.csv',fusion_pair_rows)
    frame('cache_audit.csv',list(cache.audit.values()))
    p=pd.DataFrame(process);s=pd.DataFrame(swaps)
    cc=p.merge(s,on=['user_id','cohort','target_domain','donor_component_id','case_group','target_cf_rank','target_in_cf_top10','LF_target_rank','LM_target_rank'],how='left')
    cc['sampling_rule']='all_users_no_subsampling';cc.to_csv(OUT/'case_control_table.csv',index=False,na_rep='NA')
    metrics=['source_count','F_chars','M_chars','M_words','brand_frac','model_frac','date_frac','rating_frac','target_cf_rank','LF_hit','LM_hit','LF_ndcg','LM_ndcg','ndcg_diff_LM_LF','n_swapped_in','target_dense_rank_F','target_dense_rank_M','target_margin10_F','target_margin10_M','prompt_tokens_LF','prompt_tokens_LM']
    summaries=[]
    for columns in [['cohort'],['cohort','target_domain'],['cohort','target_in_cf_top10'],['cohort','case_group'],['cohort','LF_hit','LM_hit']]:
        for keys,g in p.groupby(columns,dropna=False):
            if not isinstance(keys,tuple): keys=(keys,)
            for metric in metrics:
                v=g[metric].dropna().astype(float)
                summaries.append({'stratum':canonical(dict(zip(columns,keys))),'variable':metric,'n_users':len(g),'n_observed':len(v),'mean':v.mean() if len(v) else None,'median':v.median() if len(v) else None,'q25':v.quantile(.25) if len(v) else None,'q75':v.quantile(.75) if len(v) else None})
    frame('summary_statistics.csv',summaries)
    associations=[]
    for columns in [['cohort','case_group'],['cohort','target_domain','case_group']]:
        for keys,g in cc.groupby(columns):
            for metric in ['in_cf_rank_mean','out_cf_rank_mean','in_sim_to_F_mean','out_sim_to_F_mean','in_sim_to_M_mean','out_sim_to_M_mean','in_summary_brand_mention_mean','out_summary_brand_mention_mean']:
                v=g[metric].dropna().astype(float);associations.append({'stratum':canonical(dict(zip(columns,keys))),'variable':metric,'n_users':len(g),'n_observed':len(v),'mean':v.mean() if len(v) else None,'median':v.median() if len(v) else None})
    frame('swap_group_statistics.csv',associations)
    decomps=[];risk=[];effects=[]
    for cohort,g in p.groupby('cohort',sort=False):
        delta=g.LM_ndcg-g.LF_ndcg
        for name,mask in [('common_hit',(g.LF_hit==1)&(g.LM_hit==1)),('gained',g.case_group=='gained'),('lost',g.case_group=='lost'),('neither',(g.LF_hit==0)&(g.LM_hit==0))]:
            decomps.append({'cohort':cohort,'group':name,'n':int(mask.sum()),'conditional_ndcg_diff':float(delta[mask].mean()) if mask.any() else None,'full_cohort_ndcg_contribution':float(delta[mask].sum()/len(g))})
        for cfhit,h in g.groupby('target_in_cf_top10'):
            for label,den,num in [('loss_given_LF_hit',h.LF_hit==1,h.case_group=='lost'),('gain_given_LF_miss',h.LF_hit==0,h.case_group=='gained')]:
                subset=h[den];values=num[den].astype(float)
                ci=bootstrap_mean(subset,values)
                risk.append({'cohort':cohort,'cf_hit':bool(cfhit),'event':label,'numerator':int(values.sum()),'denominator':len(subset),**ci,'interpretation':'outcome-conditioned descriptive risk, not causal moderation'})
        ci=bootstrap_mean(g,delta);effects.append({'cohort':cohort,'contrast':'LM-LF','metric':'ndcg10',**ci})
        ci=bootstrap_mean(g,g.LM_hit-g.LF_hit);effects.append({'cohort':cohort,'contrast':'LM-LF','metric':'hr10',**ci})
        io=g[g.cohort=='IO']
        if len(io):
            common=(io.LF_hit==1)&(io.LM_hit==1)
            assert [int(common.sum()),int((io.case_group=='gained').sum()),int((io.case_group=='lost').sum())]==[308,8,24]
            assert int(np.isclose(delta,0,atol=1e-12).sum())==750
            assert int((io.loc[common,'rank_diff_LM_LF']==0).sum())==250
            assert abs(delta.mean()+.00916277041811262)<1e-12
    frame('decomposition.csv',decomps);frame('risk_sets.csv',risk);frame('diagnostic_effects.csv',effects)
    # Fixed semantic contrast: within-user mean M−F similarity of entering versus leaving candidates.
    semantic=[]
    for cohort,g in p.groupby('cohort',sort=False):
        sg=s[s.cohort==cohort].set_index('user_id')
        gg=g[g.n_swapped_in>0].copy()
        v=sg.loc[gg.user_id,'in_sim_to_M_mean'].values-sg.loc[gg.user_id,'in_sim_to_F_mean'].values-sg.loc[gg.user_id,'out_sim_to_M_mean'].values+sg.loc[gg.user_id,'out_sim_to_F_mean'].values
        good=np.isfinite(v)
        if good.any():semantic.append({'cohort':cohort,'contrast':'(simM-simF)_swap_in_minus_swap_out','selection':'users with membership changes; descriptive outcome-selected contrast',**bootstrap_mean(gg.iloc[np.flatnonzero(good)],v[good])})
        gg=g[g.target_margin10_F.notna() & g.target_margin10_M.notna()]
        if len(gg):semantic.append({'cohort':cohort,'contrast':'target_margin10_M_minus_F','selection':'all available original-pool users',**bootstrap_mean(gg,gg.target_margin10_M-gg.target_margin10_F)})
    frame('semantic_associations.csv',semantic)
    ai=[]
    for (cohort,group),g in p.groupby(['cohort','case_group']):
        for col in [c for c in p if c.startswith('ai_') and not c.endswith(('_A','_B')) and c!='ai_review_id']:
            counts=g[col].fillna('NA').value_counts()
            for label,n in counts.items():ai.append({'cohort':cohort,'case_group':group,'label':col,'value':label,'count':int(n),'group_users':len(g),'sample':'outcome-stratified AI review; no human truth'})
    frame('ai_label_associations.csv',ai)
    fusion_df=pd.DataFrame(fusion_rows)
    integrity={'status':'complete','model_calls':0,'users':dict(p.cohort.value_counts().astype(int).items()),'candidate_rows':candidate_count,
               'cache_text_status':dict(Counter(x['status'] for x in cache.audit.values())),
               'similarity_vs_retained_fusion_max_error':similarity_max_error,'reference_metric_checks':metric_checks,'reference_metric_max_error':max_metric_error,
               'case_groups':{c:{str(k):int(v) for k,v in g.case_group.value_counts().items()} for c,g in p.groupby('cohort')},
               'AI_joined':int(p.ai_review_id.notna().sum()),'CV_embedding_missing':'not regenerated; NA where absent',
               'lost_CF_ranks_IO':p[(p.cohort=='IO')&(p.case_group=='lost')].target_cf_rank.astype(int).tolist(),
               'fusion_hit_transitions':{f'{bool(a)}->{bool(b)}':int(n) for (a,b),n in fusion_df.groupby(['fusion_F_hit','fusion_M_hit']).size().items()},
               'limits':['Reader outputs retain only top10; unselected target exact rank unobserved.','Semantic cache is a separate encoder proxy, not reader internal state.','Source selection before retained facts and exact historical field truncation cannot be reconstructed from prepared alone.','AI labels are outcome-selected imperfect proxies, not human labels.','No mediator identified by this table construction.'],
               'input_files_read':len(READS)}
    dump('integrity.json',integrity)
    dump('read_manifest.json',READS)
    print(json.dumps(integrity,ensure_ascii=False,default=int),flush=True)


if __name__=='__main__':
    main()

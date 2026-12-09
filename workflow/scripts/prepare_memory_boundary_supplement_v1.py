#!/usr/bin/env python3
"""Freeze the two follow-ups and produce outcome-blinded human review materials."""
import csv
import difflib
import hashlib
import json
from pathlib import Path

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import ROOT, RUN, OLD, CF_SENTENCE, payload_for


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    if (RUN / 'FREEZE.json').exists() or (RUN / 'protocol.json').exists():
        raise RuntimeError('Supplement is already frozen')
    rows = base.prepare_rows(OLD / 'prepared/confirmation.json')
    if len(rows) != 840:
        raise ValueError('Unexpected cohort size')
    old_identity = json.loads((OLD / 'reader/confirmation/run_config.json').read_text())['config']['server_identity']
    tokenizer = json.loads((ROOT / 'data/models/Mistral-7B-Instruct-v0.3-pinned/tokenizer_config.json').read_text())
    protocol = {
        'schema': 'memory-boundary-follow-up-v1', 'created_utc': base.now(),
        'authorization': 'User explicitly requested starting the proposed supplementary experiments in the background.',
        'status': 'Prospectively fixed follow-up interventions on the already analyzed 840-person confirmation cohort; not independent held-out users.',
        'original_experiment_read_only': True, 'population': 840, 'arms': ['L0', 'LF', 'LM'],
        'planned_calls': {'p1_reader_replication': 2520, 'p2_cf_fields': 2520, 'writer': 0, 'encoder': 0},
        'reader_input': 'Identical original F and generated M bytes; same target_domain, 50 candidates, aliases, metadata, and CF order. Target history stays implicit in CF.',
        'condition_order': 'Original per-user four-arm hash rotation with LD removed; original row order.',
        'generation': {'temperature': 0, 'max_tokens': 256, 'stream': False, 'num_beams': 1,
                       'repetition_penalty': 1.0, 'context_truncation': False, 'quality_retries': 0},
        'format_policy': 'Original strict parser; model format/length failures fall back to CF; strict-zero and common-valid sensitivities required.',
        'technical_stopping': 'Transport/protocol/identity/usage error stops further submissions; no automatic retry of ambiguous requests. First 30 production calls: >=3 invalid outputs pauses for technical review, without viewing ranking metrics.',
        'workers': 4, 'timeout_seconds': 900, 'automatic_retries': 0,
        'deduplication': 'One process lock per experiment, persistent START/DONE ledger and payload/config hashes. Ambiguous requests require server-log reconciliation; no exactly-once service claim.',
        'statistics': {'p1_primary': 'new_reader LM-LF', 'p2_primary': '(LM-LF)no_fields-(LM-LF)original',
                       'metric': 'NDCG@10', 'auxiliary': 'HR@10', 'bootstrap': 10000, 'seed': 20261111,
                       'unit': 'Paired original donor components within target domain; fixed domain proportions',
                       'ci': [0.95, 0.975], 'multiplicity': '97.5% intervals for the family of two planned primary contrasts; other contrasts explanatory',
                       'meaningful_delta': 0.01, 'stopping': 'Fixed full cohort; no effect-dependent stopping or sample expansion'},
        'experiments': {
            'p1_reader_replication': {
                'model': 'Mistral-7B-Instruct-v0.3', 'model_id': 'mistralai/Mistral-7B-Instruct-v0.3',
                'revision': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
                'selection_reason': 'Public ungated 7B instruct model from a different family, comparable parameter scale; chosen before follow-up outputs and without a model search.',
                'pod': 'user-1929223', 'base_url': 'http://127.0.0.1:18110/v1',
                'server_log': 'runs/memory_boundary_supplement_v1/p1_reader_replication/server/requests.jsonl',
                'expected_server_identity': {
                    'model': 'Mistral-7B-Instruct-v0.3', 'reference_manifest_sha256': sha(RUN / 'MODEL_SOURCE.json'),
                    'server_source_sha256': sha(ROOT / 'scripts/serve_supplement_mistral_v1.py'),
                    'chat_template_sha256': hashlib.sha256(tokenizer['chat_template'].encode()).hexdigest()},
                'only_change': 'Reader weights and corresponding native tokenizer/chat template; same messages and greedy generation settings.',
                'limits': 'Tests reader dependence with the same Qwen-generated summaries; no independent-user, independent-domain or writer-family replication.'},
            'p2_cf_fields': {
                'model': 'Qwen2.5-7B-Instruct', 'pod': 'user-1928703', 'base_url': 'http://127.0.0.1:18090/v1',
                'expected_server_identity': old_identity,
                'server_log': 'runs/interecagent_reproduction/local_server/requests.jsonl',
                'only_change': 'Delete cf_score/cf_rank candidate fields and their referring system sentence; retain exact candidate order, alias/text and source evidence.',
                'deleted_system_sentence': CF_SENTENCE,
                'limits': 'CF order remains informative; this is not removal of all CF information or identification of an internal cognitive mechanism.'}},
        'human_audit': {'per_outcome_stratum': 30, 'sampling': 'Lowest sha256(user_id) within LM-LF improved/unchanged/worsened; add all six own-or-donor fallback users; deduplicate',
                        'blind_order': 'sha256(canonical({episode_key, salt: human-review-order-v1}))',
                        'annotators_required': 2, 'model_calls': 0, 'status': 'Materials only; independent human annotation pending',
                        'prevalence': 'Outcome-stratified sample is not an unweighted estimate of whole-cohort error prevalence.'}}
    save(RUN / 'protocol.json', protocol)
    with (RUN / 'P2_PROMPT_DIFF.txt').open('x') as f:
        f.write('\n'.join(difflib.unified_diff(base.READER_SYSTEM.split('. '), base.READER_SYSTEM.replace(CF_SENTENCE, '').split('. '), fromfile='original', tofile='no_cf_fields')) + '\n')
        f.write('Candidate JSON change: remove cf_score and cf_rank only; preserve original CF list order.\n')
    analysis = json.loads((OLD / 'analysis/confirmation.json').read_text())
    outcomes = {u['request_id']: u for u in analysis['per_user']}
    strata = {'improved': [], 'unchanged': [], 'worsened': []}
    fallback = set()
    for row in rows:
        u = outcomes[row['request_id']]
        d = u['methods']['LM']['fallback']['ndcg10'] - u['methods']['LF']['fallback']['ndcg10']
        group = 'improved' if d > 0 else 'worsened' if d < 0 else 'unchanged'
        strata[group].append(row)
        if u['summary_fallback']:
            fallback.add(row['episode_key'])
    chosen = {r['episode_key'] for members in strata.values() for r in sorted(members, key=lambda r: hashlib.sha256(r['user_id'].encode()).hexdigest())[:30]} | fallback
    selected = sorted([r for r in rows if r['episode_key'] in chosen], key=lambda r: base.digest({'episode_key': r['episode_key'], 'salt': 'human-review-order-v1'}))
    cases, key = [], []
    for number, row in enumerate(selected, 1):
        review_id = f'R{number:03d}'
        writer = json.loads((OLD / 'reader/confirmation/writers' / (row['episode_key'] + '.json')).read_text())
        cases.append({'review_id': review_id, 'source_facts': row['source_text'], 'summary': writer['summary']})
        key.append({'review_id': review_id, 'episode_key': row['episode_key'], 'user_id': row['user_id'],
                    'outcome_stratum': next(s for s, members in strata.items() if row in members),
                    'fallback_affected': row['episode_key'] in fallback})
    save(RUN / 'human_review/reviewer_materials/cases.json', cases)
    save(RUN / 'human_review/ADMIN_ONLY_OUTCOME_KEY.json', key)
    instructions = ('Two independent human annotators must complete their own CSV without viewing the ADMIN_ONLY file or ranking outcomes.\n'
        'Use only source_facts to judge whether the summary preserves factual content.\n'
        'Fields: unsupported_claim, factual_contradiction, omitted_product_or_brand, omitted_model_or_specification, omitted_rating, omitted_date: 0=no, 1=yes, U=uncertain.\n'
        'For each 1/U provide supporting source and summary spans in notes. Do not infer that an omitted fact would improve the hidden target ranking.\n'
        'No target domain, candidate, held-out event, model ranking, outcome stratum or fallback flag is provided.\n'
        'Independent annotation must precede reconciliation; record inter-annotator agreement and disagreement adjudication.\n')
    (RUN / 'human_review/reviewer_materials/INSTRUCTIONS.txt').write_text(instructions)
    fields = ['review_id', 'unsupported_claim', 'factual_contradiction', 'omitted_product_or_brand', 'omitted_model_or_specification', 'omitted_rating', 'omitted_date', 'notes']
    for annotator in ('A', 'B'):
        with (RUN / f'human_review/reviewer_materials/annotator_{annotator}.csv').open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows({'review_id': c['review_id']} for c in cases)
    save(RUN / 'human_review/SAMPLING.json', {'total_unique': len(cases), 'initial_per_stratum': 30,
         'all_fallback_affected': len(fallback), 'annotated': 0, 'independent_human_review_completed': False})
    inputs = [OLD / 'protocol.json', OLD / 'EXECUTION_FREEZE.json', OLD / 'prepared/confirmation.json',
              OLD / 'reader/confirmation/donors.json', OLD / 'reader/confirmation/run_config.json',
              OLD / 'analysis/confirmation.json', RUN / 'protocol.json', RUN / 'MODEL_SOURCE.json']
    inputs += list((OLD / 'reader/confirmation/writers').glob('*.json'))
    inputs += list((OLD / 'reader/confirmation/readers').glob('*.json'))
    source_files = ['scripts/run_cross_domain_memory_use.py', 'scripts/analyze_cross_domain_memory_use.py',
                    'scripts/run_memory_boundary_supplement_v1.py', 'scripts/prepare_memory_boundary_supplement_v1.py',
                    'scripts/serve_supplement_mistral_v1.py', 'scripts/fetch_supplement_mistral_v1.py',
                    'scripts/analyze_memory_boundary_supplement_v1.py', 'scripts/background_memory_boundary_supplement_v1.py',
                    'integrations/interecagent/serve_local.py']
    inputs += [ROOT / name for name in source_files]
    save(RUN / 'FREEZE.json', {'created_utc': base.now(), 'files': {str(p.relative_to(ROOT)): sha(p) for p in inputs},
                              'model_calls_started_before_freeze': 0, 'users_previously_analyzed': True})
    print(json.dumps({'frozen': True, 'inputs': len(inputs), 'review_cases': len(cases), 'planned_reader_calls': 5040}))


if __name__ == '__main__':
    main()

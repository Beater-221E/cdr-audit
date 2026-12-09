#!/usr/bin/env python3
"""Freeze two authorized horizontal checks before any new model completion."""
import difflib
import json
from pathlib import Path
import py_compile

import run_cross_domain_memory_use as base
from run_memory_horizontal_v1 import ROOT, RUN, OLD, QWEN, MISTRAL, read, sha


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Nonunique server edit: ' + old)
    return text.replace(old, new, 1)


def main():
    if (RUN / 'FREEZE.json').exists() or (RUN / 'STARTED.json').exists():
        raise RuntimeError('Horizontal protocol already frozen or launched')
    from run_memory_boundary_supplement_v1 import verify_freeze
    verify_freeze()
    data_plan = RUN / 'new_domain/DATA_SELECTION_PLAN.json'
    if not data_plan.exists():
        raise RuntimeError('Freeze domain selection before the model protocol')
    prior_server = ROOT / 'scripts/serve_supplement_mistral_recovery_v2.py'
    server = ROOT / 'scripts/serve_horizontal_mistral_writer_v1.py'
    before = prior_server.read_text()
    revised = replace_once(before,
        'from run_memory_boundary_supplement_v1 import verify_freeze, payload_for',
        'from run_memory_horizontal_v1 import verify as verify_freeze')
    revised = replace_once(revised,
        "output = RUN / 'p1_reader_replication/recovery_v2/execution/p1_reader_replication/server'",
        "output = ROOT / 'runs/memory_horizontal_v1/alt_writer/server'")
    start = revised.index("    max_prompt = 0\n")
    end = revised.index("    context = json.loads", start)
    revised = revised[:start] + (
        "    max_prompt = 0\n"
        "    for row in rows:\n"
        "        payload = original.writer_payload(row)\n"
        "        payload['model'] = MODEL\n"
        "        ids = tokenizer.apply_chat_template(payload['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)\n"
        "        if not isinstance(ids, list) or any(type(x) is not int for x in ids):\n"
        "            raise TypeError('Expected flat native chat-template token IDs')\n"
        "        max_prompt = max(max_prompt, len(ids))\n"
    ) + revised[end:]
    revised = replace_once(revised, 'if max_prompt + 256 > context:', 'if max_prompt + 192 > context:')
    revised = replace_once(revised, "{'requests': 2520, 'max_prompt_tokens': max_prompt,",
                           "{'requests': 840, 'max_prompt_tokens': max_prompt,")
    revised = replace_once(revised, "'output_budget': 256, 'model_context': context,",
                           "'output_budget': 192, 'model_context': context,")
    revised = replace_once(revised,
        "(RUN / 'p1_reader_replication/recovery_v2/RECOVERY_FREEZE.json').read_bytes()",
        "(ROOT / 'runs/memory_horizontal_v1/FREEZE.json').read_bytes()")
    revised = replace_once(revised, "'schema': 'memory-boundary-mistral-server-v1'",
                           "'schema': 'memory-horizontal-mistral-writer-server-v1'")
    revised = replace_once(revised, "'input_truncation': False, 'max_tokens': 256,",
                           "'input_truncation': False, 'max_tokens': 192,")
    revised = replace_once(revised, 'if cap != 256 or temperature != 0 or stops:',
                           'if cap != 192 or temperature != 0 or stops:')
    revised = revised.replace('18110', '18120')
    server.parent.mkdir(parents=True, exist_ok=True)
    with server.open('x') as stream:
        stream.write(revised)
    with (RUN / 'MISTRAL_SERVER_DIFF.patch').open('x') as stream:
        stream.write(''.join(difflib.unified_diff(before.splitlines(True), revised.splitlines(True),
                    fromfile=str(prior_server.relative_to(ROOT)), tofile=str(server.relative_to(ROOT)))))
    py_compile.compile(str(server), doraise=True)
    old_supp = read(ROOT / 'runs/memory_boundary_supplement_v1/protocol.json')
    qwen_prior = old_supp['experiments']['p2_cf_fields']
    mistral_prior = read(ROOT / 'runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/TECHNICAL_ADDENDUM.json')
    mistral_identity = dict(mistral_prior['expected_server_identity_effective'])
    mistral_identity['server_source_sha256'] = sha(server)
    protocol = {
        'schema': 'memory-horizontal-v1', 'created_utc': base.now(),
        'authorization': 'User: 请你继续进行横向实验; new independent domain pair and one alternative writer.',
        'original_experiments_immutable': True,
        'new_domain_selection_plan_sha256': sha(data_plan),
        'experiments': {
            'new_domain': {
                'domains': ['CDs_and_Vinyl', 'Video_Games'], 'max_users_per_target_domain': 420,
                'max_users': 840, 'minimum_policy': 'All eligible assigned users if fewer than cap; no reassignment, replacement domain or outcome-dependent expansion.',
                'writer': QWEN, 'reader': QWEN, 'arms': ['C', 'L0', 'LF', 'LM'],
                'planned_calls': 'N writers + 3N readers; N <= 840',
                'primary': 'LM - LF', 'bootstrap_unit': 'user, stratified by target_domain',
                'independent_users': 'Exclude all prior experiment users and all 10901 original shared users.',
                'cf_exclusion': 'Exclude every shared user of the NEW domain pair from CF training.',
                'interpretation': 'External task replication; domain, cohort, items and trained CF jointly differ. No causal domain-effect claim.'},
            'alt_writer': {
                'n_users': 840, 'writer': MISTRAL, 'reader': QWEN,
                'writer_revision': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
                'changed': 'Only writer model family/revision and its native tokenizer/chat template.',
                'fixed': ['Original F, target histories, CF, candidates and reader payload construction',
                          'writer system instruction, temperature=0, max_tokens=192, prose<=120 words',
                          'original parser and writer->F / reader->CF fallback'],
                'primary': 'LM_MistralWriter - LF_original',
                'exploratory_writer_comparison': 'LM_MistralWriter - LM_QwenWriter',
                'bootstrap_unit': 'original donor-component, stratified by target_domain',
                'planned_writer_calls': 840, 'planned_reader_calls': 840,
                'note': 'Equal upper-bound rules do not imply equal realized tokens, words, information or compression.',
                'baselines_reused': ['C', 'L0', 'LF', 'LM_QwenWriter']}},
        'qwen': {'model': QWEN, 'base_url': 'http://127.0.0.1:18090',
                 'pod': 'user-1928703', 'server_log': qwen_prior['server_log'],
                 'expected_server_identity': qwen_prior['expected_server_identity']},
        'mistral_writer': {'model': MISTRAL, 'base_url': 'http://127.0.0.1:18120',
                          'pod': 'user-1929223',
                          'server_log': 'runs/memory_horizontal_v1/alt_writer/server/requests.jsonl',
                          'expected_server_identity': mistral_identity,
                          'resources': 'Existing validated CPU staging; same BF16 16+16 layer placement on GPU1/GPU2; 0.24 allocator fractions; spare-memory admission only.'},
        'statistics': {'primary_metric': 'NDCG@10', 'secondary_metric': 'HR@10',
                       'two_new_primary_comparisons_only': True, 'primary_ci_level': 0.975,
                       'multiplicity': 'Bonferroni family of these TWO new primary contrasts, not all historical/explanatory tests.',
                       'explanatory_ci_level': 0.95, 'bootstrap_replicates': 10000, 'seed': 20261111,
                       'practical_delta_ndcg_only': 0.01,
                       'explanatory_contrasts': ['LM-L0', 'LF-L0', 'LM-C', 'alt LM_new-LM_old'],
                       'sensitivity': ['strict-zero invalid readers', 'common-valid readers',
                                       'exclude own summary fallback; report changed population'],
                       'alt_common_valid_definition': 'L0, LF, original LM and new LM all valid.',
                       'alt_no_fallback_definition': 'Exclude users with either original Qwen-own or new Mistral-own summary fallback; donor-only fallback is not an exclusion.',
                       'cross_category_item_overlap': 'Descriptively count source/target-item and source/candidate-item overlaps; do not change selected users or main analysis.',
                       'no_joint_equivalence_or_mechanism_claim': True,
                       'precision': '840 or fewer users is a fixed resource cap, not a guarantee of narrow CI; no interim effect/power-based expansion.',
                       'new_domain_and_old_domain': 'Side-by-side results only; no paired cross-cohort inference.'},
        'execution': {'workers': 4, 'timeout_seconds': 900, 'automatic_model_retries': 0,
                      'writer_format_policy': 'Retain every output; invalid prose or length uses original F fallback. No format-based writer search or replacement.',
                      'reader_format_gate': 'Halt if >=3 invalid among first min(30,total) production outputs; preserve all attempts; no ranking scores inspected.',
                      'transport_failure': 'Halt new submissions; retain all START/DONE, raw responses and physical server logs; do not blindly resubmit.',
                      'qwen_stages': 'Serialize through a shared filesystem service lock.',
                      'model_calls_upper_bound': 5040, 'technical_canary_calls': 1,
                      'effects_access': 'Only after both experiments complete, physical call reconciliation and independent metric checks.',
                      'no_unrelated_process_termination': True},
        'canary': {'model': MISTRAL, 'temperature': 0, 'stream': False, 'max_tokens': 192,
                   'messages': [{'role': 'system', 'content': 'You are a helpful assistant.'},
                                {'role': 'user', 'content': 'Return exactly the word OK, with no other text.'}],
                   'acceptance': 'content.strip() == OK; excluded from recommendation metrics'},
    }
    base.frozen_json(RUN / 'protocol.json', protocol)
    rows = base.prepare_rows(OLD / 'prepared/confirmation.json')
    if len(rows) != 840:
        raise RuntimeError('Original cohort size changed')
    base.frozen_json(RUN / 'alt_writer/INPUT_FREEZE.json', {
        'created_utc': base.now(), 'n_users': len(rows),
        'files': {str(p.relative_to(ROOT)): sha(p) for p in [
            OLD / 'prepared/confirmation.json', OLD / 'reader/confirmation/donors.json']},
        'additional_original_records': 'All original records are protected by the inherited supplement FREEZE, checked at every stage.'})
    scripts = ['run_memory_horizontal_v1.py', 'prepare_memory_horizontal_v1.py',
               'launch_memory_horizontal_v1.py', 'execute_horizontal_writer_service_v1.py',
               'serve_horizontal_mistral_writer_v1.py', 'analyze_memory_horizontal_v1.py',
               'prepare_memory_horizontal_domain_v1.py']
    files = [ROOT / 'scripts' / name for name in scripts]
    files += [ROOT / 'scripts/cuda_host_bridge_v1.py', RUN / 'protocol.json', data_plan,
              RUN / 'MISTRAL_SERVER_DIFF.patch', RUN / 'alt_writer/INPUT_FREEZE.json',
              ROOT / 'runs/memory_boundary_supplement_v1/FREEZE.json',
              ROOT / 'runs/memory_boundary_supplement_v1/MODEL_SOURCE.json',
              ROOT / 'runs/memory_boundary_supplement_v1/MODEL_DOWNLOAD.json',
              ROOT / 'runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/EXTENDED_COPY_VALIDATION.json']
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    base.frozen_json(RUN / 'FREEZE.json', {'created_utc': base.now(),
                     'files': {str(p.relative_to(ROOT)): sha(p) for p in files},
                     'model_completions_before_freeze': 0})
    print(base.canonical({'frozen': True, 'planned_formal_calls_upper_bound': 5040, 'canaries': 1}))


if __name__ == '__main__':
    main()

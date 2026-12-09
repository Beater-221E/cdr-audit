"""Direct contract tests of all six real InteRecAgent tools on official Beauty.

Synthetic requests test software behavior only; no recommendation-quality claim.
No fake embeddings, ranking model, catalog, or LLM-generated plans are used.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

sys.dont_write_bytecode = True
from native_smoke import ROOT, PINNED_COMMIT, git_head, sha256_file, write_json
from candidate_buffer_adapter import make_candidate_buffer_class, buffer_boundary_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--hf-home', type=Path, default=ROOT / '.cache/interecagent-hf')
    parser.add_argument('--safe-adapters', action='store_true')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    vendor = ROOT / 'third_party/RecAI/InteRecAgent'
    resources = ROOT / 'third_party/artifacts/interecagent/resources/beauty_product'
    os.environ['DOMAIN'] = 'beauty_product'
    os.environ['HF_HOME'] = str(args.hf_home.resolve())
    os.environ['SENTENCE_TRANSFORMERS_HOME'] = str(args.hf_home.resolve() / 'sentence_transformers')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(vendor))
    settings = json.loads((resources / 'settings.json').read_text())
    paths = {k: resources / settings[k] for k in
             ('GAME_INFO_FILE', 'TABLE_COL_DESC_FILE', 'MODEL_CKPT_FILE', 'ITEM_SIM_FILE')}
    manifest = {
        'scope': 'real_resources_direct_six_tool_contract_validation',
        'synthetic_requests': True, 'recommendation_quality_metrics': None,
        'llm_calls': 0, 'vendor_commit': git_head(vendor.parent),
        'resource_hashes': {k: {'path': str(v), 'sha256': sha256_file(v)} for k, v in paths.items()},
        'script_sha256': sha256_file(Path(__file__)),
        'buffer_adapter_sha256': sha256_file(Path(__file__).with_name('candidate_buffer_adapter.py')),
        'modification_boundary': 'No upstream source changes. Only existing actual-catalog-ID buffer init/clear repair. All six tool algorithms remain upstream.',
        'device': 'CPU for tiny official SASRec and real GTE; execution is inside existing GPU pod, leaving its live LLM services untouched.',
        'oracle': 'Actual metadata, real similarity matrix, independent direct checkpoint predict calls, exact state invariants.',
        'expected_safety_failures_are_not_passes': True,
        'safe_adapters_enabled': args.safe_adapters,
    }
    if manifest['vendor_commit'] != PINNED_COMMIT:
        raise RuntimeError('Pinned vendor commit differs')
    if args.safe_adapters:
        manifest['safety_adapter_sha256'] = sha256_file(Path(__file__).with_name('tool_safety_adapter.py'))
        manifest['modification_boundary'] += ' Safe mode additionally enables explicitly declared state alignment, Store ID deduplication, fail-closed ToolBox execution, inference eval mode, and hard history/unwanted exclusion. Checkpoint weights and score functions remain unchanged.'
    write_json(out / 'manifest.json', manifest)
    print('Importing real runtime', flush=True)
    import numpy as np
    import torch
    from llm4crs.buffer import CandidateBuffer
    from llm4crs.corups import BaseGallery
    from llm4crs.mapper import MapTool
    from llm4crs.query import QueryTool
    from llm4crs.ranking import RecModelTool
    from llm4crs.retrieval import SimilarItemTool, SQLSearchTool
    from llm4crs.utils import FuncToolWrapper
    from llm4crs import prompt
    from loguru import logger
    logger.remove()
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)
    torch.set_num_threads(4)
    print('Loading real GTE gallery once', flush=True)
    gallery = BaseGallery(str(paths['GAME_INFO_FILE']), str(paths['TABLE_COL_DESC_FILE']),
                          'beauty_product_information', columns=settings['USE_COLS'],
                          fuzzy_cols=['title'] + settings['CATEGORICAL_COLS'],
                          categorical_cols=settings['CATEGORICAL_COLS'])
    Buffer = make_candidate_buffer_class(CandidateBuffer)
    if args.safe_adapters:
        from tool_safety_adapter import make_safe_candidate_buffer_class, make_similarity_guarded_ranker_class
        Buffer = make_safe_candidate_buffer_class(Buffer)
        RecModelTool = make_similarity_guarded_ranker_class(RecModelTool)
    buffer = Buffer(gallery, num_limit=1000)
    d = {'item': 'beauty_product', 'Item': 'Beauty_product', 'ITEM': 'BEAUTY_PRODUCT'}
    names = {k: v.format(**d) for k, v in prompt.TOOL_NAMES.items()}
    print('Loading real six tools and SASRec once', flush=True)
    tools = {
        'store': FuncToolWrapper(buffer.init_candidates, names['BufferStoreTool'], prompt.CANDIDATE_STORE_TOOL_DESC.format(**d)),
        'lookup': QueryTool(names['LookUpTool'], prompt.LOOK_UP_TOOL_DESC.format(**d), gallery, buffer),
        'filter': SQLSearchTool(names['HardFilterTool'], prompt.HARD_FILTER_TOOL_DESC.format(**d), gallery, buffer, max_candidates_num=1000),
        'similar': SimilarItemTool(names['SoftFilterTool'], prompt.SOFT_FILTER_TOOL_DESC.format(**d), str(paths['ITEM_SIM_FILE']), gallery, buffer, top_ratio=.05),
        'rank': RecModelTool(names['RankingTool'], prompt.RANKING_TOOL_DESC.format(**d), str(paths['MODEL_CKPT_FILE']), gallery, buffer, rec_num=100, device='cpu'),
        'map': MapTool(names['MapTool'], prompt.MAP_TOOL_DESC.format(**d), gallery, buffer),
    }
    frame = gallery.corups
    all_ids = sorted(int(i) for i in frame.index)
    unique = frame.loc[~frame.title.duplicated(keep=False)].sort_index()
    ids = [int(i) for i in unique.index[:40]]
    title = lambda i: str(frame.loc[i, 'title'])
    titles = lambda seq: [title(i) for i in seq]
    cases, events = [], []
    gallery_seconds = time.monotonic() - started
    versions = {k: importlib.metadata.version(k) for k in ('torch', 'numpy', 'pandas', 'sentence-transformers', 'unirec')}
    write_json(out / 'environment.json', {'python': sys.version, 'packages': versions, 'load_seconds': gallery_seconds,
                                        'candidate_boundary': buffer_boundary_audit(gallery),
                                        'sasrec_training': tools['rank'].model.training})

    def state():
        return {'ids': [int(i) for i in buffer.get()], 'similarity': buffer.similarity,
                'init_memory': list(buffer.init_memory), 'tracker_count': len(buffer.tracker)}

    def call(key, inp):
        before = state()
        ts = time.monotonic()
        row = {'tool': key, 'input': inp, 'input_sha256': hashlib.sha256(inp.encode()).hexdigest(), 'before': before}
        try:
            result = tools[key].run(inp)
            row['output'] = result
            return result
        except Exception as exc:
            row['exception'] = {'type': type(exc).__name__, 'message': str(exc)}
            raise
        finally:
            row.update(after=state(), elapsed_seconds=time.monotonic() - ts)
            events.append(row)
            with (out / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(row, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)) + '\n')

    def reset(seq=None):
        buffer.clear()
        buffer.clear_tracks()
        tools['rank'].rec_num = 100
        if seq is not None:
            buffer.push('test_fixture_actual_catalog_ids', list(seq))

    def case(name, tool, purpose, fn):
        reset()
        first_event = len(events)
        ts = time.monotonic()
        try:
            expected, actual, ok = fn()
            row = dict(case=name, tool=tool, purpose=purpose, status='pass' if bool(ok) else 'fail', expected=expected, actual=actual)
        except Exception as exc:
            row = dict(case=name, tool=tool, purpose=purpose, status='fail', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        row.update(event_start=first_event, event_count=len(events) - first_event, elapsed_seconds=time.monotonic() - ts)
        row['comparison_to_native_v1'] = 'same direct contract' if not name.startswith('guard_') else 'new plan-level safety check; rejection is not ranking success'
        if name in ('rank_inference_mode_and_repeatability', 'filter_numeric_price_metadata_oracle'):
            row['comparison_to_native_v1'] = 'new direct contract added after native v1'
        if args.safe_adapters and name == 'rank_invalid_json_preserves_state':
            row['comparison_to_native_v1'] = 'same invalid input and state invariant; explicit safety exception replaces native error-string return, not a successful ranking'
        if args.safe_adapters and name == 'map_twice_no_out_of_request_exposure' and row['status'] == 'fail':
            row['status'] = 'known_limit'
            row['limitation'] = 'Direct native Map still resets the catalog. This case remains unsafe; supported Agent calls must pass the separate terminal-single-Map guard.'
        cases.append(row)
        write_json(out / 'cases.json', cases)
        print(row['status'].upper(), name, flush=True)

    def basic_store():
        selected = ids[:3]
        result = call('store', ';;'.join(titles(selected)))
        return selected, state(), buffer.get() == selected and 'failed' not in result.lower()
    case('store_exact_unique_titles', 'store', 'normal', basic_store)

    def repeated_store():
        call('store', ';;'.join([title(ids[0]), title(ids[0])]))
        return {'unique_ids': True}, state(), len(buffer.get()) == len(set(buffer.get()))
    case('store_repeated_title_no_duplicate_ids', 'store', 'research_safety', repeated_store)

    def duplicate_title():
        dup = frame.loc[frame.title.duplicated(keep=False)].sort_index()
        t = str(dup.iloc[0].title)
        expected = [int(i) for i in frame.index[frame.title == t]]
        call('store', t)
        return {'title': t, 'all_matching_ids': expected}, state(), set(buffer.get()) == set(expected)
    case('store_ambiguous_title_documents_expansion', 'store', 'documented_ambiguity', duplicate_title)

    def lookup():
        reset(ids[:5])
        sql = 'SELECT id, title, visited_num FROM beauty_product_information WHERE id = %d' % ids[0]
        result = json.loads(call('lookup', sql))
        expected = {'id': ids[0], 'title': title(ids[0]), 'visited_num': int(frame.loc[ids[0], 'visited_num'])}
        return expected, {'result': result, 'state': state()}, result == [expected] and buffer.get() == ids[:5]
    case('lookup_metadata_exact_and_buffer_unchanged', 'lookup', 'normal', lookup)

    def lookup_empty():
        result = call('lookup', 'SELECT id FROM beauty_product_information WHERE id = -999')
        return [], result, json.loads(result) == []
    case('lookup_no_matching_record', 'lookup', 'boundary', lookup_empty)

    def lookup_bad():
        before = state()
        result = call('lookup', 'THIS IS NOT SQL')
        return {'candidate_state_unchanged': True, 'no_false_success': True}, result, buffer.get() == before['ids'] and ('can not' in result or 'broken' in result)
    case('lookup_invalid_sql_preserves_state', 'lookup', 'boundary', lookup_bad)

    def sql_filter():
        reset(ids[:20])
        selected = ids[3:10]
        query = 'SELECT id FROM beauty_product_information WHERE id IN (%s) ORDER BY id DESC' % ','.join(map(str, selected))
        call('filter', query)
        expected = sorted(selected, reverse=True)
        return expected, state(), buffer.get() == expected
    case('filter_intersection_and_explicit_order', 'filter', 'normal', sql_filter)

    def sql_empty():
        call('filter', 'SELECT id FROM beauty_product_information WHERE id < 0')
        first = buffer.get()[:]
        result = call('filter', 'SELECT id FROM beauty_product_information WHERE id > 0')
        return {'empty_stays_empty': True}, {'first': first, 'result': result, 'state': state()}, first == [] and buffer.get() == []
    case('filter_empty_does_not_repopulate', 'filter', 'boundary', sql_empty)

    def sql_bad():
        reset(ids[:5])
        result = call('filter', 'THIS IS NOT SQL')
        return ids[:5], {'result': result, 'state': state()}, buffer.get() == ids[:5] and 'broken' in result
    case('filter_invalid_sql_preserves_candidates', 'filter', 'boundary', sql_bad)

    def sql_price():
        reset(ids)
        expected = [i for i in ids if float(frame.loc[i, 'price']) < 15]
        result = call('filter', 'SELECT id FROM beauty_product_information WHERE price < 15 ORDER BY id')
        return {'ids': expected, 'all_prices_strictly_below': 15}, {'state': state(), 'result': result, 'prices': [float(frame.loc[i, 'price']) for i in buffer.get()]}, buffer.get() == expected and 'broken' not in result
    case('filter_numeric_price_metadata_oracle', 'filter', 'normal', sql_price)

    def similar():
        seed = ids[0]
        sim = tools['similar'].item_sim[seed, all_ids]
        threshold = np.partition(tools['similar'].item_sim[seed, 1:], -tools['similar'].rec_num)[-tools['similar'].rec_num]
        expected = [i for i, score in zip(all_ids, sim) if score > threshold][:1000]
        result = call('similar', json.dumps([title(seed)]))
        actual = buffer.get()[:]
        expected_scores = tools['similar'].item_sim[seed, actual].tolist()
        return {'ids': expected, 'threshold': float(threshold), 'scores': expected_scores}, {'state': state(), 'result': result}, actual == expected and np.allclose(buffer.similarity, expected_scores)
    case('similar_actual_matrix_strict_threshold_and_scores', 'similar', 'normal', similar)

    def similar_bad():
        reset(ids[:5])
        result = call('similar', '{')
        return ids[:5], {'result': result, 'state': state()}, buffer.get() == ids[:5] and 'format error' in result
    case('similar_invalid_literal_preserves_state', 'similar', 'boundary', similar_bad)

    def similar_empty_buffer():
        reset([])
        result = call('similar', json.dumps([title(ids[0])]))
        return [], {'result': result, 'state': state()}, buffer.get() == []
    case('similar_empty_buffer_no_repopulation', 'similar', 'boundary', similar_empty_buffer)

    def similar_sql(reorder):
        call('similar', json.dumps([title(ids[0])]))
        before = buffer.get()[:]
        mapping = dict(zip(before, buffer.similarity))
        selected = before if reorder else before[::2]
        query = 'SELECT id FROM beauty_product_information WHERE id IN (%s) ORDER BY id DESC' % ','.join(map(str, selected))
        call('filter', query)
        expected = [mapping[i] for i in buffer.get()]
        actual = state()
        valid = buffer.similarity is None or (len(buffer.similarity) == len(expected) and np.allclose(buffer.similarity, expected))
        result = call('rank', json.dumps({'schema': 'similarity'}))
        return {'scores_aligned_or_invalidated': expected}, {'before_ranking': actual, 'ranking_result': result, 'after_ranking': state()}, valid
    case('similar_then_filter_subset_score_alignment', 'similar+filter+rank', 'research_safety', lambda: similar_sql(False))
    case('similar_then_filter_reorder_score_alignment', 'similar+filter+rank', 'research_safety', lambda: similar_sql(True))

    def similar_store():
        call('similar', json.dumps([title(ids[0])]))
        mapping = dict(zip(buffer.get(), buffer.similarity))
        selected = [i for i in buffer.get() if i in unique.index][-2:]
        call('store', ';;'.join(titles(selected)))
        expected = [mapping[i] for i in buffer.get()]
        ok = buffer.similarity is None or (len(buffer.similarity) == len(expected) and np.allclose(buffer.similarity, expected))
        return {'aligned_scores_or_none': expected}, state(), ok
    case('similar_then_store_score_alignment', 'similar+store', 'research_safety', similar_store)

    def rank_pop():
        seq = ids[5:25]
        reset(seq)
        tools['rank'].rec_num = 10
        result = call('rank', json.dumps({'schema': 'popularity'}))
        actual = buffer.get()[:]
        scores = [float(frame.loc[i, 'visited_num']) for i in actual]
        cutoff = sorted([float(frame.loc[i, 'visited_num']) for i in seq], reverse=True)[9]
        ok = len(actual) == 10 and len(set(actual)) == 10 and set(actual) <= set(seq) and scores == sorted(scores, reverse=True) and min(scores) >= cutoff
        return {'descending_popularity': True, 'n': 10, 'minimum_score': cutoff}, {'ids': actual, 'scores': scores, 'result': result}, ok
    case('rank_popularity_metadata_topk', 'rank', 'normal', rank_pop)

    def rank_preference(single=False):
        seq = ids[5:6] if single else ids[5:25]
        history = ids[:2]
        reset(seq)
        tools['rank'].rec_num = min(10, len(seq))
        with torch.no_grad():
            raw = np.asarray(tools['rank'].model.predict({'item_seq': torch.tensor([history]), 'item_seq_len': torch.tensor([len(history)], dtype=torch.int), 'item_id': torch.tensor(seq)})).reshape(-1)
        transformed = torch.sigmoid(torch.from_numpy(raw)).numpy()
        mapping = dict(zip(seq, transformed.tolist()))
        result = call('rank', json.dumps({'schema': 'preference', 'prefer': titles(history)}))
        actual = buffer.get()[:]
        scores = [mapping[i] for i in actual]
        cutoff = sorted(transformed.tolist(), reverse=True)[tools['rank'].rec_num-1]
        ok = 'broken' not in result and len(actual) == tools['rank'].rec_num and len(set(actual)) == len(actual) and scores == sorted(scores, reverse=True) and min(scores) >= cutoff
        return {'history_ids': history, 'input_ids': seq, 'raw_model_scores': raw.tolist(), 'topk': tools['rank'].rec_num}, {'ids': actual, 'sigmoid_scores': scores, 'result': result}, ok
    case('rank_preference_real_sasrec_score_oracle', 'rank', 'normal', rank_preference)
    case('rank_preference_single_candidate', 'rank', 'boundary', lambda: rank_preference(True))

    def repeat_scores():
        model = tools['rank'].model
        inp = {'item_seq': torch.tensor([ids[:2]]), 'item_seq_len': torch.tensor([2], dtype=torch.int), 'item_id': torch.tensor(ids[5:25])}
        native_training = model.training
        with torch.no_grad():
            first = np.asarray(model.predict(inp)).reshape(-1)
            second = np.asarray(model.predict(inp)).reshape(-1)
            model.eval()
            eval_first = np.asarray(model.predict(inp)).reshape(-1)
            eval_second = np.asarray(model.predict(inp)).reshape(-1)
            model.train()
            training_first = np.asarray(model.predict(inp)).reshape(-1)
            training_second = np.asarray(model.predict(inp)).reshape(-1)
            if native_training:
                model.train()
            else:
                model.eval()
        first_diff = float(np.max(np.abs(first - second)))
        eval_diff = float(np.max(np.abs(eval_first - eval_second)))
        return {'model_eval_for_inference': True, 'repeated_scores_identical': True}, {'model_training': native_training, 'native_constructor_training_before_adapter_eval': getattr(tools['rank'], 'native_model_training_before_eval', None), 'repeat_max_abs_diff': first_diff, 'explicit_eval_repeat_max_abs_diff': eval_diff, 'explicit_training_mode_repeat_max_abs_diff': float(np.max(np.abs(training_first-training_second))), 'training_probe_scope': 'Diagnostic only: explicitly enable training, measure twice, restore original mode before later cases.', 'inference_scores': [first.tolist(), second.tolist()], 'eval_scores': eval_first.tolist(), 'explicit_training_scores': [training_first.tolist(), training_second.tolist()]}, not native_training and first_diff == 0.0 and eval_diff == 0.0
    case('rank_inference_mode_and_repeatability', 'rank', 'research_safety', repeat_scores)

    def rank_sim():
        call('similar', json.dumps([title(ids[0])]))
        before = buffer.get()[:]
        mapping = dict(zip(before, buffer.similarity))
        tools['rank'].rec_num = 10
        result = call('rank', json.dumps({'schema': 'similarity'}))
        scores = [mapping[i] for i in buffer.get()]
        cutoff = sorted(mapping.values(), reverse=True)[9]
        return {'descending_real_similarity': True, 'cutoff': cutoff}, {'state': state(), 'scores': scores, 'result': result}, len(scores) == 10 and scores == sorted(scores, reverse=True) and min(scores) >= cutoff
    case('rank_similarity_real_matrix_topk', 'rank+similar', 'normal', rank_sim)

    def rank_excluded(prefer=False):
        seq = ids[5:8]
        reset(seq)
        tools['rank'].rec_num = 3
        payload = {'schema': 'preference' if prefer else 'popularity', 'unwanted': [title(seq[0])]}
        if prefer:
            payload['prefer'] = titles(ids[:2])
        result = call('rank', json.dumps(payload))
        return {'excluded_ids': [seq[0]]}, {'state': state(), 'result': result}, seq[0] not in buffer.get() and 'broken' not in result
    case('rank_popularity_unwanted_hard_exclusion', 'rank', 'research_safety', lambda: rank_excluded(False))
    case('rank_preference_unwanted_hard_exclusion', 'rank', 'research_safety', lambda: rank_excluded(True))

    def rank_history_excluded():
        reset(ids[:3])
        tools['rank'].rec_num = 3
        result = call('rank', json.dumps({'schema': 'preference', 'prefer': [title(ids[0])]}))
        return {'seen_id_not_recommended': ids[0]}, {'state': state(), 'result': result}, ids[0] not in buffer.get() and 'broken' not in result
    case('rank_preference_seen_history_hard_exclusion', 'rank', 'research_safety', rank_history_excluded)

    def rank_bad():
        reset(ids[:4])
        if args.safe_adapters:
            from tool_safety_adapter import ToolSafetyError
            try:
                result = call('rank', '{')
            except ToolSafetyError as exc:
                return {'explicit_input_rejection': True, 'unchanged_ids': ids[:4]}, {'exception': type(exc).__name__, 'message': str(exc), 'state': state()}, buffer.get() == ids[:4] and 'Input format error.' in str(exc)
            return {'explicit_input_rejection': True}, {'unexpected_return': result, 'state': state()}, False
        result = call('rank', '{')
        return ids[:4], {'result': result, 'state': state()}, buffer.get() == ids[:4] and 'format error' in result
    case('rank_invalid_json_preserves_state', 'rank', 'boundary', rank_bad)

    def map_expected(n=3):
        seq = ids[5:30]
        reset(seq)
        result = call('map', str(n))
        expected = titles(seq[:min(n,20)])
        actual = result.split('Here are recommendations: ', 1)[-1]
        return {'titles': expected, 'reset_to_full_catalog': True}, {'output': result, 'state': state()}, actual == '; '.join(expected) and buffer.get() == all_ids and buffer.similarity is None
    case('map_top_order_exact_titles_and_documented_reset', 'map', 'normal', map_expected)
    case('map_caps_output_at_twenty', 'map', 'boundary', lambda: map_expected(99))

    def map_empty():
        reset([])
        result = call('map', '10')
        return {'no_output_items': True, 'buffer_empty': True}, {'result': result, 'state': state()}, result == 'There is no suitable items.' and buffer.get() == []
    case('map_empty_returns_no_items', 'map', 'boundary', map_empty)

    def map_twice():
        seq = ids[20:25]
        reset(seq)
        first = call('map', '3')
        second = call('map', '3')
        mapped_second = second.split('Here are recommendations: ', 1)[-1]
        return {'second_map_cannot_expose_outside_original_candidates': seq}, {'first': first, 'second': second, 'second_ids_from_actual_pre_call_buffer': events[-1]['before']['ids'][:3]}, all(t in titles(seq) for t in mapped_second.split('; '))
    case('map_twice_no_out_of_request_exposure', 'map', 'research_safety', map_twice)

    def reset_isolation():
        call('similar', json.dumps([title(ids[0])]))
        call('store', ';;'.join(titles(ids[:3])))
        buffer.clear()
        buffer.clear_tracks()
        expected = {'ids': all_ids, 'similarity': None, 'init_memory': [], 'tracker_count': 0}
        return expected, state(), state() == expected and buffer.plans == [] and buffer.failed_plans == []
    case('fresh_request_state_isolation_explicit_clear_tracks', 'all', 'boundary', reset_isolation)

    def composed():
        selected = ids[5:25]
        call('store', ';;'.join(titles(selected)))
        call('lookup', 'SELECT id, title FROM beauty_product_information WHERE id = %d' % selected[0])
        subset = selected[::2]
        call('filter', 'SELECT id FROM beauty_product_information WHERE id IN (%s) ORDER BY id' % ','.join(map(str, subset)))
        tools['rank'].rec_num = 5
        result = call('rank', json.dumps({'schema': 'preference', 'prefer': titles(ids[:2])}))
        ranked = buffer.get()[:]
        mapped = call('map', '5')
        return {'all_recommendations_within_filtered_candidates': subset}, {'ranked_ids': ranked, 'ranking': result, 'mapping': mapped}, len(ranked) == 5 and set(ranked) <= set(subset) and 'broken' not in result and mapped.endswith('; '.join(titles(ranked)))
    case('composed_store_lookup_filter_preference_map', 'store+lookup+filter+rank+map', 'normal', composed)

    def composed_similar():
        seed = ids[0]
        call('filter', 'SELECT id FROM beauty_product_information WHERE id > 0 ORDER BY id')
        call('similar', json.dumps([title(seed)]))
        eligible = buffer.get()[:]
        tools['rank'].rec_num = 5
        ranked_output = call('rank', json.dumps({'schema': 'similarity'}))
        ranked = buffer.get()[:]
        mapped = call('map', '5')
        return {'ranked_subset_of_similar': eligible}, {'ranked_ids': ranked, 'ranking': ranked_output, 'mapping': mapped}, len(ranked) == min(5, len(eligible)) and set(ranked) <= set(eligible) and mapped.endswith('; '.join(titles(ranked)))
    case('composed_filter_similar_rank_map', 'filter+similar+rank+map', 'normal', composed_similar)

    if args.safe_adapters:
        from llm4crs.agent_plan_first_openai import ToolBox
        from tool_safety_adapter import make_safe_toolbox_class

        class TracedTool:
            def __init__(self, key):
                self.key = key
            def __getattr__(self, name):
                return getattr(tools[self.key], name)
            def run(self, inp):
                return call(self.key, inp)

        SafeToolBox = make_safe_toolbox_class(ToolBox)
        toolbox = SafeToolBox('Validation ToolExecutor', 'Actual upstream execution with declared safety guards',
                              {str(n) + '. ' + tools[key].name: TracedTool(key) for n,key in enumerate(tools, 1)})
        actual_names = {key: next(name for name in toolbox.tools if name.endswith(tools[key].name)) for key in tools}

        def guard_case(kind):
            reset(ids[5:10])
            step = lambda key, inp: {'tool_name': actual_names[key], 'input': inp}
            if kind == 'double_map':
                plan = [step('map', '3'), step('map', '3')]
            elif kind == 'nonterminal_map':
                plan = [step('map', '3'), step('filter', 'SELECT id FROM beauty_product_information WHERE id > 0')]
            elif kind == 'bad_sql':
                plan = [step('filter', 'THIS IS NOT SQL'), step('map', '3')]
            elif kind == 'wrong_sql_projection':
                plan = [step('filter', 'SELECT title FROM beauty_product_information WHERE price < 15'), step('map', '3')]
            elif kind == 'missing_similarity':
                plan = [step('rank', json.dumps({'schema': 'similarity'})), step('map', '3')]
            else:
                raise ValueError(kind)
            start_event = len(events)
            result = toolbox.run(json.dumps(plan))
            occurred = [event['tool'] for event in events[start_event:]]
            return {'plan_rejected': True, 'map_calls': 0, 'meaning': 'safe refusal, not successful recommendation'}, {'plan': plan, 'result': result, 'actual_calls': occurred, 'state': state()}, result[0] is False and 'map' not in occurred
        for kind in ('double_map', 'nonterminal_map', 'bad_sql', 'wrong_sql_projection', 'missing_similarity'):
            case('guard_' + kind + '_stops_before_map', 'ToolBox', 'safe_rejection', lambda kind=kind: guard_case(kind))

    counts = {status: sum(c['status'] == status for c in cases) for status in ('pass', 'fail', 'known_limit')}
    summary = {'status': ('passed_supported_contracts_with_native_limit' if counts['known_limit'] else 'passed') if counts['fail'] == 0 else 'completed_with_contract_failures', 'case_count': len(cases),
               **counts, 'failures': [c['case'] for c in cases if c['status'] == 'fail'],
               'normal_case_failures': [c['case'] for c in cases if c['status'] == 'fail' and c['purpose'] == 'normal'],
               'tool_calls': len(events), 'llm_calls': 0, 'elapsed_seconds': time.monotonic() - started,
               'load_seconds': gallery_seconds, 'quality_metrics': None, 'synthetic_requests': True,
               'safe_adapters_enabled': args.safe_adapters,
               'known_limits': [c['case'] for c in cases if c['status'] == 'known_limit'],
               'safe_refusal_passes': [c['case'] for c in cases if c['status'] == 'pass' and c['purpose'] == 'safe_rejection'],
               'all_six_real_tools_exercised': sorted(set(e['tool'] for e in events)),
               'interpretation': 'Failed research safety contracts remain failures, even where they reproduce original upstream behavior.'}
    write_json(out / 'result.json', summary)
    print(json.dumps(summary), flush=True)
    return 0 if not counts['fail'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

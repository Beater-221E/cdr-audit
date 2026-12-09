#!/usr/bin/env python3
"""Small numerical tests for the independent v11 analyzer, without a model."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('v11analysis', Path(__file__).with_name('analyze_attention_heads_v11.py'))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def view(user='u'):
    return dict(user_id=user, candidates=['a', 'b', 'c', 'd'], aliases=dict(a='C01', b='C02', c='C03', d='C04'),
                features={'A': {'candidate_match_ids': ['a', 'b']}, 'B': {'candidate_match_ids': ['b', 'c', 'd']}})


class NumericalTests(unittest.TestCase):
    def test_closed_event_is_not_reused_prefix_distribution(self):
        def distribution(probabilities):
            total = sum(probabilities.values())
            return dict(log_joint={k: math.log(v) for k, v in probabilities.items()},
                probabilities={k: v / total for k, v in probabilities.items()},
                log_probabilities={k: math.log(v / total) for k, v in probabilities.items()},
                mass=total, log_mass=math.log(total))
        prefix = dict(C01=.1, C02=.1, C03=.1, C04=.1)
        measurements = []
        for conditional_delimiter in ([.9, .5, .1, .1], [.1, .1, .5, .9]):
            closed = {k: prefix[k] * factor for k, factor in zip(prefix, conditional_delimiter)}
            row = dict(probe=dict(closed=True, raw=distribution(prefix), processed=distribution(prefix),
                closed_raw=distribution(closed), closed_processed=distribution(closed)))
            measurements.append(analysis.probe_measurements(row, view()))
        self.assertAlmostEqual(measurements[0]['raw_F_q'], 0)
        self.assertNotEqual(measurements[0]['closed_raw_F_q'], measurements[0]['raw_F_q'])
        self.assertNotEqual(measurements[0]['closed_raw_F_r'], measurements[0]['raw_F_r'])
        views = {'u0': view(), 'u1': view()}
        rows = {r: {'A': measurements[0], 'B': measurements[1]} for r in views}
        prefix_d, _ = analysis.user_contrast(rows, list(views), views, {'A': 1, 'B': -1}, 'raw_F_q')
        closed_d, _ = analysis.user_contrast(rows, list(views), views, {'A': 1, 'B': -1}, 'closed_raw_F_q')
        raw_closed_d, _ = analysis.user_contrast(rows, list(views), views, {'A': 1, 'B': -1}, 'closed_raw_F_r')
        self.assertEqual(prefix_d['u'], 0)
        self.assertGreater(closed_d['u'], 0)
        self.assertGreater(raw_closed_d['u'], 0)

    def test_prefix_normalization_and_mass(self):
        logs = dict(a=math.log(.1), b=math.log(.2))
        q, log_mass = analysis.probability_summary(logs)
        self.assertAlmostEqual(q['a'], 1 / 3)
        self.assertAlmostEqual(math.exp(log_mass), .3)
        q2, log_mass2 = analysis.probability_summary({k: v - 10 for k, v in logs.items()})
        self.assertAlmostEqual(q['a'], q2['a'])
        self.assertAlmostEqual(log_mass2, log_mass - 10)
        with self.assertRaises(ValueError):
            analysis.probability_summary(dict(a=0.0, b=0.0))

    def test_overlap_and_exclusive_membership(self):
        v = view()
        g = analysis.feature_weights(v)
        self.assertAlmostEqual(sum(g.values()), 0)
        self.assertAlmostEqual(g['C02'], 1 / 6)
        exclusive = analysis.feature_weights(v, True)
        self.assertEqual(exclusive, dict(C01=1, C02=0, C03=-.5, C04=-.5))
        v['features']['B']['candidate_match_ids'] = ['b']
        self.assertIsNone(analysis.feature_weights(v, True))

    def test_alias_mapping_invariance(self):
        v = view()
        q = dict(C01=.5, C02=.3, C03=.1, C04=.1)
        before = analysis.weighted(analysis.feature_weights(v), q)
        perm = dict(C01='C04', C02='C02', C03='C01', C04='C03')
        v['aliases'] = {i: perm[a] for i, a in v['aliases'].items()}
        after = analysis.weighted(analysis.feature_weights(v), {perm[k]: p for k, p in q.items()})
        self.assertAlmostEqual(before, after)

    def test_user_aggregation_and_missing_view(self):
        views = {'u0': view('u'), 'u1': view('u'), 'v0': view('v'), 'v1': view('v')}
        rows = {'u0': {'A': {'f': 1}, 'B': {'f': 0}}, 'u1': {'A': {'f': 3}, 'B': {'f': 0}},
                'v0': {'A': {'f': 10}, 'B': {'f': 0}}}
        values, excluded = analysis.user_contrast(rows, list(views), views, {'A': 1, 'B': -1}, 'f')
        self.assertEqual(values, {'u': 2})
        self.assertEqual(excluded, {'v': 'missing_arm_or_view'})

    def test_log_margin_normalization_cancels(self):
        g = analysis.feature_weights(view())
        logs = dict(C01=-2, C02=-3, C03=-4, C04=-5)
        before = analysis.weighted(g, logs)
        after = analysis.weighted(g, {k: v + 1.7 for k, v in logs.items()})
        self.assertAlmostEqual(before, after)

    def test_partial_jsonl_does_not_read_unfinished_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text(json.dumps({'a': 1}) + '\n{"unfinished":')
            rows, partial = analysis.read_jsonl(path)
            self.assertEqual(rows, [{'a': 1}])
            self.assertTrue(partial)

    def test_independent_three_stage_selection_and_tamper_detection(self):
        views = {'u0': view('u'), 'u1': view('u'), 'v0': view('v'), 'v1': view('v')}
        configurations = {
            'screen_blocks': [dict(id=f'block_{i:02d}_{i+3:02d}', layers=list(range(i, i + 4)), heads=None) for i in range(0, 28, 4)],
            'screen_layers': [dict(id=f'layer_{i:02d}', layers=[i], heads=None) for i in range(24, 28)],
            'screen_heads': [dict(id=f'layer_27_head_{i:02d}', layers=[27], heads=[i]) for i in range(28)],
        }
        groups = {}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for stage, configs in configurations.items():
                scores = []
                for index, cfg in enumerate(configs):
                    per_user = {u: (index + 1) / 100 + offset / 1000 for offset, u in enumerate(['u', 'v'])}
                    groups[stage, cfg['id']] = {rid: {'Aplus': {'raw_F_q': per_user[v['user_id']]}, 'Bplus': {'raw_F_q': 0}, 'sham': {'raw_F_q': 0}} for rid, v in views.items()}
                    scores.append(dict(configuration=cfg, mean_D_q=sum(per_user.values()) / 2, per_user=per_user))
                scores.sort(key=lambda x: (-x['mean_D_q'], x['configuration']['id']))
                (root / (stage + '_selection.json')).write_text(json.dumps(dict(ordered_scores=scores, winner=scores[0]['configuration'], labels_accessed=False)))
            selected = dict(primary=dict(id='selected4', layers=[27], heads=[24, 25, 26, 27]),
                            secondary=dict(id='selected1', layers=[27], heads=[27]),
                            reference=dict(id='last4', layers=[24, 25, 26, 27], heads=None),
                            labels_accessed=False, validation_seen_during_selection=False)
            (root / 'selected_configuration.json').write_text(json.dumps(selected))
            result = analysis.selection_audit(root, groups, views, list(views))
            self.assertTrue(result['selected_configuration_verified'])
            path = root / 'screen_heads_selection.json'
            tampered = json.loads(path.read_text())
            tampered['ordered_scores'][0]['mean_D_q'] += .01
            path.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                analysis.selection_audit(root, groups, views, list(views))


if __name__ == '__main__':
    unittest.main()

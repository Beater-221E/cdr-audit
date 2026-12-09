"""Check factual bindings and all frozen real-history records."""
import copy
from pathlib import Path
import unittest
from reader_memory_factual import build_memory, r

class FactualMemoryTest(unittest.TestCase):
    def test_boundary_ties_and_bindings(self):
        facts = [{'fact_id':'F%02d'%i,'timestamp':1483833600+i//2,'title':'Product %d'%i,
                  'rating':1 if i==7 else 5,'source':'public_ratings','item_id':'excluded_%d'%i} for i in range(8)]
        original = copy.deepcopy(facts)
        memory = build_memory(facts)
        self.assertEqual(facts,original)
        self.assertEqual(memory['excerpt_source_fact_ids'],['F%02d'%i for i in range(2,8)])
        content = memory['rendered_content']
        self.assertEqual(content['rating_counts_over_all_history'],{'1.0':1,'5.0':7})
        self.assertEqual(content['most_recent_history_interactions_chronological'][-1],
            {'title':'Product 7','rating':1.0,'date_utc':'2017-01-08','source':'public_ratings'})
        self.assertNotIn('excluded_',memory['memory_text'])
        self.assertEqual(build_memory(list(reversed(facts)))['memory_text'],memory['memory_text'])

    def test_frozen_real_history_and_known_errors(self):
        root = Path(__file__).resolve().parents[2]
        rows = r.read(root/'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture/requests.json')
        self.assertEqual(len(rows),32)
        for row in rows:
            before = r.canonical(row)
            m = build_memory(row['history_facts'])
            self.assertEqual(r.canonical(row),before)
            self.assertEqual(m['history_facts_sha256'],row['history_facts_sha256'])
            self.assertEqual(len(m['excerpt_source_fact_ids']),min(6,len(row['history_facts'])))
            self.assertEqual(sum(m['rendered_content']['rating_counts_over_all_history'].values()),len(row['history_facts']))
            self.assertEqual(m['construction_usage']['total_tokens'],0)
            sources = {f['fact_id']:f for f in row['history_facts']}
            for fid,rendered in zip(m['excerpt_source_fact_ids'],m['rendered_content']['most_recent_history_interactions_chronological']):
                self.assertEqual(rendered['title'],sources[fid]['title'])
                self.assertEqual(rendered['rating'],sources[fid]['rating'])
                self.assertLess(sources[fid]['timestamp'],row['prediction_timestamp'])
            if row['request_id'].startswith('v7-d6f'):
                self.assertEqual(m['rendered_content']['rating_counts_over_all_history'],{'4.0':2,'5.0':3})
            if row['request_id'].startswith('v7-5c95'):
                self.assertEqual({f['date_utc'] for f in m['rendered_content']['most_recent_history_interactions_chronological']},{'2017-01-08'})

if __name__ == '__main__':
    unittest.main()

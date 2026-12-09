#!/usr/bin/env python3
"""Boundary tests for the post-preflight local alias correction."""
import json
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_memory_boundary_api as shared
import local_alias_normalization as alias
alias.install(shared)
ALLOWED=[f'C{i:02d}' for i in range(1,51)]


class AliasTests(unittest.TestCase):
    def test_canonical_output_unchanged(self):
        text=json.dumps(ALLOWED[:10]);result=alias.analyze(text,ALLOWED)
        self.assertEqual(result['ranking'],ALLOWED[:10])
        self.assertTrue(result['raw_strict_valid']);self.assertFalse(result['alias_normalized'])
        self.assertEqual(result['raw_response'],text)

    def test_observed_padding_only_retains_order_and_raw(self):
        items=['C27','C46','C20','C22','C23','C5','C18','C34','C35','C4']
        text=json.dumps(items);result=alias.analyze(text,ALLOWED)
        self.assertFalse(result['raw_strict_valid']);self.assertTrue(result['alias_normalized'])
        self.assertTrue(result['canonical_valid'])
        self.assertEqual(result['ranking'],['C27','C46','C20','C22','C23','C05','C18','C34','C35','C04'])
        self.assertEqual(result['raw_response'],text)

    def test_all_single_digits(self):
        items=[f'C{i}' for i in range(1,10)]+['C10']
        self.assertEqual(alias.analyze(json.dumps(items),ALLOWED)['ranking'],ALLOWED[:10])

    def test_invalid_ids_and_types_are_not_repaired(self):
        for wrong in ('C0','C00','C51','C001','c5','C5 ',5,None):
            items=ALLOWED[:9]+[wrong]
            with self.subTest(wrong=wrong):
                self.assertFalse(alias.analyze(json.dumps(items),ALLOWED)['canonical_valid'])

    def test_collision_after_normalization_is_invalid(self):
        items=['C5','C05']+ALLOWED[10:18]
        self.assertFalse(alias.analyze(json.dumps(items),ALLOWED)['canonical_valid'])

    def test_missing_or_extra_candidates_not_filled_or_removed(self):
        for items in (['C1']+ALLOWED[10:18],['C1']+ALLOWED[10:20]):
            self.assertFalse(alias.analyze(json.dumps(items),ALLOWED)['canonical_valid'])

    def test_no_repair_of_wrappers_prose_or_non_json(self):
        items=[f'C{i}' for i in range(1,10)]+['C10']
        for text in ('Ranking: '+json.dumps(items),'```json\n'+json.dumps(items)+'\n```',str(items),json.dumps({'ranking':items})):
            self.assertFalse(alias.analyze(text,ALLOWED)['alias_normalized'])

    def test_only_existing_canonical_alias_may_replace(self):
        items=['C5']+ALLOWED[10:19]
        self.assertFalse(alias.analyze(json.dumps(items),[x for x in ALLOWED if x!='C05'])['canonical_valid'])
        allowed=['C5']+[x for x in ALLOWED if x!='C05']
        result=alias.analyze(json.dumps(items),allowed)
        self.assertTrue(result['raw_strict_valid']);self.assertFalse(result['alias_normalized'])
        self.assertEqual(result['ranking'][0],'C5')

    def test_repeated_install_does_not_wrap_twice(self):
        before=shared.strict_ranking
        alias.install(shared)
        self.assertIs(before,shared.strict_ranking)
        self.assertTrue(alias.analyze(json.dumps(ALLOWED[:10]),ALLOWED)['canonical_valid'])


if __name__=='__main__':unittest.main()

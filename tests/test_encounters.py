from itertools import product
from math import prod
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_encounters import (consensus, independent, variants, episodes, read, OUT, TARGET,
                              TASKS, DEPTHS, auto_select)


class EncounterTests(unittest.TestCase):
    def test_strict_majority(self):
        self.assertIsNone(consensus([0,1]))
        self.assertIsNone(consensus([0,0,None,None]))
        self.assertIsNone(consensus([None,None,1]))
        self.assertEqual(consensus([0,None,0]),0)
        for n in DEPTHS:
            for d in [None,0,5]:
                self.assertEqual(consensus([d]*n),d)

    def test_probability_matches_enumeration(self):
        row = dict(candidates=[0,1,2],gold=[1])
        for depth in [1,2,3,5]:
            probabilities = {0:.2,1:.8*.8,2:.8*.2*.2,None:.8*.2*.8}
            expected = dict.fromkeys(row["candidates"],0.)
            for events in product(probabilities,repeat=depth):
                win = consensus(events)
                if win is not None:
                    expected[win] += prod(probabilities[x] for x in events)
            model = independent(row,depth,.2)
            for doc in expected:
                self.assertAlmostEqual(model[doc],expected[doc])

    def test_only_earlier_words(self):
        text = "zero one two three four five six seven"
        runs = list(variants("a","b",text))
        self.assertEqual(runs,list(variants("a","b",text)))
        self.assertEqual(len(runs),9)
        for phrase in runs:
            self.assertEqual(len(phrase.split()),6)
            self.assertTrue(set(phrase.split()).issubset(text.split()))
        self.assertEqual(list(variants("a","b","one")),["one"]*9)

    def test_original_and_repeated_inputs(self):
        for d in TASKS:
            old = read(TARGET/(d+".json"))
            data = read(OUT/(d+".json"))
            votes = list(episodes(old["rows"],data))
            for row,(a,c),refs in zip(old["rows"],votes,data["refs"]):
                self.assertEqual(a[0],auto_select(row["candidates"],row["logits"]))
                self.assertEqual(len(a),10)
                for step,idx in enumerate(refs,1):
                    if idx==-1:
                        self.assertEqual(a[0],a[step])
                    else:
                        self.assertTrue(all(0<=x<old["documents"] for x in data["pools"][idx]))
                        if c[step] is not None:
                            self.assertIn(c[step],row["gold"])

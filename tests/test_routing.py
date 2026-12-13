"""Agent scores here are synthetic numerical fixtures, never study results."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from librarian.routing import agreement, compare_agent, measure, route, summarize


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.groups = [[dict(key="a", skip=.1, local=7, unchanged=8),
                        dict(key="b", skip=.2, local=12, unchanged=10),
                        dict(key="c", skip=0., local=0., unchanged=0.)]]
        self.traces = {"a":dict(ndcg10=90, calls=3, usd=.3),
                       "b":dict(ndcg10=60, calls=4, usd=.8)}

    def test_fallback(self):
        self.assertFalse(route([0,1],False,0,1).local)
        self.assertFalse(route([0,1],True,None,1).local)
        self.assertFalse(route([0,1],True,1,1).local)
        self.assertTrue(route([0,1],True,0,1).local)
        self.assertEqual(agreement([0,1],[1,2],2).ranking,(0,1))
        self.assertFalse(agreement([0,1],[1,2],1).local)

    def test_paired(self):
        result = compare_agent(self.groups,self.traces)
        self.assertAlmostEqual(result["delta"], -2)
        self.assertAlmostEqual(result["calls_avoided_per_probe"], 1.1)
        self.assertAlmostEqual(result["gross_agent_usd_avoided_per_probe"], .19)
        self.assertAlmostEqual(compare_agent(self.groups,self.traces,keep_order=True)["delta"],-3)

    def test_partial(self):
        partial = {"a":self.traces["a"]}
        with self.assertRaises(ValueError):
            compare_agent(self.groups,partial)
        result = compare_agent(self.groups,partial,allow_partial=True)
        np.testing.assert_allclose(result["delta_bounds"],[-10,10])
        self.assertNotIn("delta",result)
        self.assertNotIn("gross_agent_usd_avoided_per_probe",result)

    def test_weighting(self):
        block = dict(queries=[dict(key="a", nvidia=[0,1], positive=[1]),
                              dict(key="b", nvidia=[2,3], positive=[2])])
        records = measure(block,np.array([[0,-1],[-1,1]]),np.array([[1,0],[0,1]],bool),
                          [1,2],2)
        summary = summarize([records])
        self.assertAlmostEqual(summary["skip_pct"],50)
        self.assertAlmostEqual(summary["local_on_skips"],100)
        self.assertAlmostEqual(summary["worst_case_delta"],0)
        self.assertGreater(summary["promotion_delta"],0)

    def test_invalid(self):
        self.traces["b"]["ndcg10"] = 101
        with self.assertRaises(ValueError):
            compare_agent(self.groups,self.traces)

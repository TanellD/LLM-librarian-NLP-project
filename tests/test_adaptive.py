from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from adaptive import TRAIN, TEST, FEATURES, features, fit, group_scores, evaluate


class AdaptiveTests(unittest.TestCase):
    def test_no_test_domains_in_fit(self):
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        with self.assertRaises(AssertionError):
            fit({d:None for d in TRAIN+TEST[:1]})

    def test_pass_alignment_and_rank_boundary(self):
        raw = list(range(100,200))
        groups = [(list(range(i,i+10)),[2]*10) for i in range(0,100,10)]
        groups += [(list(range(i,i+10)),[6]*10) for i in reversed(range(0,100,10))]
        scores = group_scores(raw,dict(groups=groups))
        for index in (9,10):
            f = features(raw,raw,raw[:20],scores,raw[index])
            self.assertEqual(f[-1],int(index==9))
            np.testing.assert_allclose(f[3:6],[4,4,0])

    def test_predicted_gain_only_controls_decision(self):
        n = len(FEATURES)
        model = dict(center=np.zeros(n),scale=np.ones(n),prevalence=.5,
                     ridge=np.r_[1,np.zeros(n)],logistic=np.zeros(n+1))
        task = dict(X=np.zeros((1,n)),t=np.array([0]),i=np.array([0]),
                    known=np.array([[True,False]]),gain=np.array([-4.]),
                    listed=np.array([0.]),base=np.zeros(2),
                    changes={"fixed":np.zeros((1,2))})
        first = evaluate(task,model)
        task["listed"][0] = 1
        task["gain"][0] = 4
        second = evaluate(task,model)
        np.testing.assert_equal(first["adaptive_acted"],second["adaptive_acted"])
        self.assertEqual(first["adaptive_hurt"].mean(),50)
        self.assertEqual(second["adaptive_helped"].mean(),50)
        self.assertEqual(first["fixed_acted"].mean(),0)

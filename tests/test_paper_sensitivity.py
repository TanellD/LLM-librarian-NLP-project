"""Protect the frozen results and the scope of the follow-up calculations."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cqa_sensitivity as study
from score_flash_full import check_archive


class PaperChecks(unittest.TestCase):
    def test_roundoff_is_limited_to_float_values(self):
        check_archive({"ci": [.2, .4], "n": 2}, {"ci": (.2 + 1e-16, np.float64(.4)), "n": np.int64(2)})
        for actual in ({"n": 1.}, {"n": True}, {"n": 2}, {"n": 1, "x": 0}, {}, [1]):
            with self.assertRaises(AssertionError):
                check_archive({"n": 1}, actual)
        for value in (np.inf, np.nan, .201, .2 + 2e-12):
            with self.assertRaisesRegex(AssertionError, r"result.ci\[0\]"):
                check_archive({"ci": [.2]}, {"ci": [value]})

    def test_break_even_is_strict(self):
        self.assertEqual(study.cost(10., 5., 4.)["first_positive_sweep"], 11)
        self.assertIsNone(study.cost(1., 5., 5.)["break_even"])
        with self.assertRaises(ValueError):
            study.cost(1., 5., 6.)

    def test_paired_power_is_shift_invariant(self):
        data = np.array([[0., 0., 0.], [-.2, .2, 0.], [.2, -.2, 0.]])
        result = study.sensitivity(data)
        self.assertEqual(result, study.sensitivity(data + [1., -1., .5]))
        self.assertEqual(result["joint_pass_pct"]["0.20"], 0.)
        self.assertEqual(result["joint_pass_pct"]["0.30"], 100.)

    def test_archived_scenarios(self):
        path = study.h.OUT
        frozen = study.s.mem.read(path / "summary.json")
        report = study.replay(path / "inputs", frozen)
        self.assertEqual(report, study.s.mem.read(study.TARGET))
        self.assertEqual(report["scenarios"]["50"]["first_positive_sweep"], 15)
        self.assertEqual(frozen["decision"], {"H1": False, "H2": True, "both": False})

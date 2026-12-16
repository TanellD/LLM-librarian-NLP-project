import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from cqa_replay import match_prior, OUT, DOMAINS, read


class HistoryTest(unittest.TestCase):
    def test_newer_and_single_keys(self):
        data = dict(earlier=[1,3,5,7],probes=[2,4,6,8],
                    sim=[[.7,.9,.95,1]]*4,exact=[[3],[0],[1],[2]])
        known,best,near,exact = match_prior(data,np.array([[0,1,2],[0,1,3]]))
        self.assertEqual(best[0,0],-1)
        self.assertEqual(near[1,0],-1)
        self.assertEqual(best[0,1],1)
        self.assertEqual(best[0,2],-1)
        self.assertEqual(near[0,2],2)
        self.assertEqual(exact[1,3],-1)
        self.assertTrue(known[0,2])
        self.assertFalse(known[1,2])

    def test_temporal_and_candidate_exclusions(self):
        total = 0
        for d in DOMAINS:
            data = read(OUT/f"{d}.json")
            sources = set(data["earlier"])
            total += len(sources)
            for q,k,raw,old,g in zip(*(data[key] for key in
                    ("probes","earlier","raw","old","gold")),strict=True):
                self.assertLess(k,q)
                self.assertLess(max(old),k)
                self.assertLess(max(raw+g),q)
                self.assertTrue(sources.isdisjoint(old+raw+g))
                self.assertLess(min(g),k)
        self.assertEqual(total,914)

    def test_case_counts_and_directions(self):
        rows = read(OUT / "cases.json")
        self.assertEqual(len(rows), 26)
        self.assertEqual(len({(r["forum"], r["probe"]) for r in rows}), 26)
        gains = [r for r in rows if r["after"] > r["before"]]
        losses = [r for r in rows if r["after"] < r["before"]]
        self.assertEqual((len(gains), len(losses)), (16, 10))
        self.assertTrue(all(r["same_issue"] for r in gains))
        self.assertEqual(sum(r["same_issue"] for r in losses), 9)
        self.assertEqual(sum(r["histories"] for r in gains), 527)
        self.assertEqual(sum(r["histories"] for r in losses), 377)

    def test_case_scores_from_target_ranks(self):
        from math import log2
        for row in read(OUT / "cases.json"):
            with self.subTest(forum=row["forum"], probe=row["probe"]):
                self.assertLess(row["key"], row["probe"])
                self.assertTrue(1 <= row["raw_rank"] <= 10)
                self.assertTrue(1 < row["fused_rank"] <= 100)
                self.assertTrue(1 <= row["first_history"] <= 101 - row["histories"])
                ideal = sum(1 / log2(r + 1) for r in range(1, min(10, len(row["gold"])) + 1))
                for phase in ("before", "after"):
                    ranks = row["gold_" + phase]
                    score = sum(1 / log2(r + 1) for r in ranks if r <= 10)
                    self.assertEqual(round(100 * score / ideal, 6), row[phase])

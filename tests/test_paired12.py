import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from paired12 import DEST, TARGET, TASKS, read, REV


class Paired12Tests(unittest.TestCase):
    def test_coverage_and_alignment(self):
        for d in TASKS:
            a = read(DEST/(d+".json"))
            base = read(TARGET/(d+".json"))
            for arm in ("original","abbreviated"):
                self.assertEqual(a[arm]["keys"],[r["key"] for r in base["rows"]])
            for k,v in a.items():
                self.assertEqual(v["meta"]["revision"],REV)
                self.assertEqual(v["meta"]["arm"],k)
                self.assertEqual(len(v["keys"]),len(v["top20"]))
                self.assertEqual(v["meta"]["documents"],base["hashes"][d+"-documents.parquet"])
                for p in v["top20"]:
                    self.assertEqual(len(set(p)),20)
                    self.assertTrue(0<=min(p)<=max(p)<base["documents"])

    def test_same_controls(self):
        r = read(DEST/"summary.json")
        self.assertEqual(r["abbreviated"]["macro"]["n"],1384)
        self.assertEqual(r["original_nine"]["macro"]["n"],1077)
        self.assertEqual(r["group_reworded"]["macro"]["n"],77)
        for arm in ("abbreviated","reworded","group_reworded"):
            self.assertEqual(r[arm]["macro"]["literal"]["gain"],0)
        for d in TASKS:
            a,b = [r[k]["tasks"][d] for k in ("original","abbreviated")]
            self.assertEqual(a["base"],b["base"])
            self.assertEqual(a["always_combine"],b["always_combine"])
            self.assertAlmostEqual(a["literal"]["recurring"],a["always_combine"]["recurring"])
        self.assertAlmostEqual(r["group_reworded"]["macro"]["base"],46.69500217278)
        self.assertEqual(r["reworded"]["macro"]["hits"],r["group_reworded"]["macro"]["hits"])

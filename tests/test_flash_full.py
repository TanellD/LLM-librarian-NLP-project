import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from score_flash_full import PILOT, TARGET, TASKS, read, choices_by_key, task
from score_flash_diver import parse


class FullFlashReplay(unittest.TestCase):
    def test_explicit_abstention(self):
        self.assertEqual(parse("Question incomplete despite passages 2 and 3.\n\n0"),0)
        self.assertEqual(parse("20"),20)
        for text in ("21","1,2","3\n\n0","relevant: 1","unknown","maybe\n\n1"):
            with self.assertRaises(ValueError):
                parse(text)

    def test_duplicate_and_out_of_range(self):
        v = dict(key="x",choice=1)
        for rows in ([v,v],[dict(key="x",choice=21)],[dict(key="x",choice=True)]):
            with self.assertRaises(AssertionError):
                choices_by_key(dict(model="deepseek-v4.1-flash",votes=rows))

    def test_pilot_exclusion(self):
        pilot = choices_by_key(read(PILOT/"votes.json"))
        d = TASKS[0]
        keys = [d+":"+r["key"] for r in read(TARGET/f"{d}.json")["rows"]]
        abstain = {k:0 for k in keys if k not in pilot}
        r,_ = task(d,pilot,abstain,True)
        self.assertEqual(r["n"],len(keys)-10)
        self.assertEqual(r["accepted"],0)
        self.assertEqual(r["base"]["gain"],0)
        self.assertEqual(r["fusion"]["gain"],0)
        with self.assertRaises(KeyError):
            task(d,pilot,{},True)

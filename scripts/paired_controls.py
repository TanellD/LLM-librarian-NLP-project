"""Exploratory controls on frozen rankings at 50% simulated recurrence.

Run from the project root with Python 3.11 and NumPy 1.26.4:
    python scripts/paired_controls.py --check
All deltas are left minus right in nDCG@10 points. Intervals are nominal
paired 95% bootstrap intervals over questions within each task or forum.
Histories, model decisions and the set of tasks stay fixed.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np

import cqa_replay as cqa
import practical_effects as effects
from librarian.evaluation import paired

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/paired-controls/paired_controls.csv"


def compare(dataset, groups, left, right, deltas):
    gain = np.mean([v.mean() for v in deltas])
    lo, hi = paired(deltas, draws=10000, seed=20261213)
    return (dataset, len(groups), sum(map(len, deltas)), left, right,
            round(float(gain), 6), round(lo, 6), round(hi, 6))


def bright():
    ranks = effects.rankings()
    records = effects.read(ROOT / "results/diver-v1/group-records.json")["records"]
    for name in ("bypass-validation", "group9"):
        records.update(effects.read(ROOT / "results" / name / "record.json")["records"])
    tasks = [effects.rows_for(d, ranks, records) for d in effects.TASKS]
    reference = effects.read(ROOT / "results/group9/practical-effects.json")
    # All three vectors already subtract the same memory-free fusion baseline.
    labels = {"quality": "always rerank, promote top 10",
              "pure_skip": "skip on top 10, promote top 10",
              "quality10": "skip on top 10, promote top 100"}
    for name, group in [("nine", tasks[3:]), ("all12", tasks)]:
        for k in (*labels, "calls"):
            mean = np.mean([t[k].mean() for t in group])
            np.testing.assert_allclose(mean, reference[name][k][0], atol=1e-6, rtol=0)
        for a, b in (("pure_skip", "quality"), ("quality10", "pure_skip"),
                     ("quality10", "quality")):
            yield compare("BRIGHT " + name, group, labels[a], labels[b],
                          [t[a] - t[b] for t in group])


def external():
    reference = cqa.read(cqa.OUT / "summary.json")["rates"]["50"]["domains"]
    tasks = []
    for d in cqa.DOMAINS:
        _, rates = cqa.evaluate(d, include_first_without_margin=True)
        t = rates[50]
        for k in ("base", "first", "selective", "nearest"):
            np.testing.assert_allclose(t[k].mean(), reference[d][k], atol=1e-7, rtol=0)
        tasks.append(t)
    labels = {"base": "no memory", "first": "first, margin 0.06",
              "selective": "MiniLM, margin 0.06", "first_free": "first, no margin",
              "nearest": "MiniLM, no margin"}
    for a, b in (("first", "base"), ("selective", "base"), ("first_free", "base"),
                 ("nearest", "base"), ("nearest", "first_free"), ("selective", "first"),
                 ("first_free", "first"), ("nearest", "selective")):
        yield compare("CQADupStack", tasks, labels[a], labels[b], [t[a] - t[b] for t in tasks])
    yield compare("CQADupStack", tasks, "MiniLM minus first, no margin",
                  "MiniLM minus first, margin 0.06",
                  [(t["nearest"] - t["first_free"]) - (t["selective"] - t["first"])
                   for t in tasks])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the archived CSV without writing.")
    args = parser.parse_args()
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("dataset", "tasks", "questions", "left", "right",
                     "delta_ndcg10", "lower95", "upper95"))
    writer.writerows(bright())
    writer.writerows(external())
    if args.check:
        if out.getvalue() != DEST.read_text(encoding="utf-8"):
            raise SystemExit(f"Replay differs from {DEST}")
        print("All paired controls match the archived CSV.")
    else:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_text(out.getvalue(), encoding="utf-8", newline="\n")
        print(DEST)


if __name__ == "__main__":
    main()

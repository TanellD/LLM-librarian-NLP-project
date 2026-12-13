"""Offline agent bypass analysis. Does not contact any model service."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from librarian.dataset import load
from librarian.feedback import majority, review
from librarian.memory import match
from librarian.routing import measure, summarize, compare_agent


def pilot(groups):
    def order(key):
        return hashlib.sha256(("agent-pilot-v1|"+key).encode()).hexdigest()
    return [sorted([x["key"] for x in g if x["skip"] > 0], key=order)[:2] for g in groups]


def matches_snapshot(expected, actual):
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(
            matches_snapshot(expected[k], actual[k]) for k in expected)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            matches_snapshot(x, y) for x, y in zip(expected, actual))
    if isinstance(expected, float):
        return math.isclose(expected, actual, abs_tol=1e-9)
    return expected == actual


def run():
    source = load(ROOT/"datasets/recurring-bright")
    selections = {
        "majority": majority,
        "original": lambda r: r["original"][0],
        "generated": lambda r: r["generated"][0],
        "supplied": lambda r: r["resolved"],
        "oracle3": lambda r: next((x for x, _ in review(r)[0]), None),
        "match_only": lambda r: None,
    }
    choices = {d: match(block["similarities"], hist, .03)
               for d,(block,hist,_) in source.items()}
    report = {}
    for name, choose in selections.items():
        for depth in ([10] if name=="match_only" else [1,3,10,100]):
            for p in ([0,.1,.25,.5,.75,1] if depth==10 and name=="majority" else [.5]):
                groups = []
                for domain,(block,_,known) in source.items():
                    selected = [choose(q) for q in block["queries"]]
                    groups.append(measure(block, choices[domain], known, selected, depth,
                                          match_only=name=="match_only", recurrence=p))
                label = f"{name}/{depth}/{p}"
                result = report[label] = summarize(groups)
                if name=="majority" and depth==10 and p==.5:
                    primary = groups
                print(label, *(round(result[k], 2) if result[k] is not None else "-"
                               for k in ("skip_pct","local_on_skips","raw_on_skips","worst_case_delta")))
    overlap = {}
    for arm in ("original", "generated"):
        for earlier_depth in (1, 3, 10):
            for later_depth in (1, 3, 10):
                groups = []
                for domain, (block, _, known) in source.items():
                    selected = [row[arm][:earlier_depth] for row in block["queries"]]
                    groups.append(measure(block, choices[domain], known, selected,
                                          later_depth, overlap=True))
                overlap[f"{arm}/{earlier_depth}/{later_depth}"] = summarize(groups)
    return dict(results=report, pilot=pilot(primary), primary=primary, overlap=overlap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="Private JSON mapping from key to agent measurements")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--partial", action="store_true", help="Report bounds for incomplete pilot data")
    args = parser.parse_args()
    report = run()
    print("pilot", report["pilot"])
    path = ROOT/"results/agent-routing-v1/summary.json"
    if args.check:
        if not matches_snapshot(json.loads(path.read_text()), report):
            raise SystemExit("Routing replay mismatch")
        print("Routing replay matches.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    if args.traces:
        traces = json.loads(args.traces.read_text(encoding="utf8"))
        print(json.dumps({label: compare_agent(report["primary"], traces,
                         allow_partial=args.partial, keep_order=keep)
                         for label,keep in (("promote",False),("keep_order",True))},
                         indent=2, allow_nan=False))

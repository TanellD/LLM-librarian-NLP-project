"""Check list agreement on the exposed E5 title experiment, using local caches."""
from pathlib import Path
import sys
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from librarian.dataset import DOMAINS, histories
from librarian.memory import match
from librarian.routing import measure, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run():
    groups = {}
    ids = read(ROOT/"data/bright-encoding/ids.json")
    for d in DOMAINS:
        q = read(ROOT/f"data/bright-study/{d}/evaluation.json")
        n = len(q)
        docs = ids[d+"-documents"]
        hist = histories(q, d)
        known = (hist[:, :, None] == np.arange(n)).any(axis=1)
        data = np.load(ROOT/f"runs/reserved-e5-v1/{d}.npz", allow_pickle=False)
        assert list(data["ids"][:n]) == [row["id"] for row in q]
        candidates = [[docs[j] for j in a] for a in data["candidates"]]
        for view in ("full", "body"):
            choices = match(data[view+"_sim"], hist)
            block = dict(queries=[dict(key=d+":"+r["id"], positive=r["gold_ids"],
                                       ranking=[docs[i] for i in order])
                                  for r, order in zip(q, data[view+"_rank"][:n])])
            for a in (1,3):
                for b in (1,3,10):
                    label = f"{view}/{a}/{b}"
                    records = measure(block, choices, known,
                                      [x[:a] for x in candidates], b, overlap=True)
                    groups.setdefault(label, []).append(records)
    return {k:summarize(v) for k,v in groups.items()}


if __name__ == "__main__":
    target = ROOT/"results/agent-routing-v1/transfer.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_bytes((json.dumps(run(),indent=2,allow_nan=False)+"\n").encode())

"""Development-only workload validation and reconstruction."""
import json
from pathlib import Path

import numpy as np

DOMAINS = ("biology", "economics", "psychology")


def histories(keys, domain):
    rng = np.random.default_rng(20261213 + DOMAINS.index(domain))
    return np.array([rng.permutation(len(keys))[:len(keys)//2] for _ in range(100)])


def load(directory):
    root = Path(directory)
    workload, inputs = [json.loads((root / name).read_text(encoding="utf8"))
                        for name in ("workload.json", "replay.json")]
    runs = [[] for _ in range(100)]
    data = {}
    for domain in DOMAINS:
        block = inputs[domain]
        rows = block["queries"]
        keys = [row["key"] for row in rows]
        hist = histories(keys, domain)
        for run, indices in zip(runs, hist):
            run.extend(keys[i] for i in indices)
        for row in rows:
            if len(set(row["nvidia"])) != 100 or len(row["nvidia"]) != 100:
                raise ValueError("Expected 100 unique candidates")
            if row["resolved"] not in row["positive"] or len(row["votes"]) != 3:
                raise ValueError("Invalid feedback record")
        known = (hist[:, :, None] == np.arange(len(keys))).any(axis=1)
        data[domain] = (block, hist, known)
    if runs != workload["histories"] or set().union(*runs) != set(workload["earlier_requests"]):
        raise ValueError("Replay and workload disagree")
    return data

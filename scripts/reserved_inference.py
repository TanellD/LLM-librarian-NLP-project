"""Offline E5 and MiniLM inference. No label fields are used for predictions."""
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/reserved-e5-v1"
E5 = ROOT / "models/models--intfloat--e5-small-v2/snapshots/ffb93f3bd4047442299a41ebb6fa998a38507c52"
MINI = ROOT / "models/minilm-verifier-233902d"
DOMAINS = ("biology", "economics", "psychology")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def encode(texts, limit):
    out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), 12):
        batch = order[start:start+12]
        x = tokenizer(["query: " + texts[i] for i in batch], padding=True,
                      max_length=limit, truncation=True, return_tensors="pt")
        states = encoder(**x).last_hidden_state
        vector = (states * x.attention_mask.unsqueeze(-1)).sum(1)
        for i, v in zip(batch, torch.nn.functional.normalize(vector).numpy()):
            out[i] = v
    return np.stack(out)


@torch.inference_mode()
def verify(titles, docs, candidates):
    pairs = [(title, docs[j]["content"]) for title, js in zip(titles, candidates) for j in js]
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    scores = np.zeros(len(pairs))
    for start in range(0, len(order), 8):
        indices = order[start:start+8]
        x = mini_tokenizer([pairs[j] for j in indices], max_length=512,
                           truncation="only_second", padding=True, return_tensors="pt")
        scores[indices] = verifier(**x).logits.flatten().numpy()
    return scores.reshape(-1, 3)


def infer(domain):
    path = ROOT / "data/bright-study" / domain
    docs = read(path / "documents.json")
    ids = [x["id"] for x in docs]
    assert ids == read(ROOT / "data/bright-encoding/ids.json")[domain+"-documents"]
    index = {key: j for j, key in enumerate(ids)}
    matrix = ROOT / f"artifacts/bright-vectors/e5-{domain}-documents.npy"
    db = np.load(matrix, mmap_mode="r")
    assert db.shape == (len(ids), 384)
    qs = [{k: x[k] for k in ("query", "id", "excluded_ids")}
          for split in ("evaluation", "development") for x in read(path / (split+".json"))]
    n = len(qs) - len(read(path / "development.json"))
    full = [x["query"].strip() for x in qs]
    titles, bodies = zip(*(text.split("\n", 1) for text in full[:n]))
    assert all(b.strip() for b in bodies)
    assert len({q["id"] for q in qs}) == len(qs)

    def rank(vectors, depth):
        result = []
        for start in range(0, len(vectors), 32):
            scores = vectors[start:start+32] @ db.T
            for i, v in enumerate(scores, start):
                for doc in qs[i]["excluded_ids"]:
                    if doc in index:
                        v[index[doc]] = -np.inf
                order = np.argsort(-v, kind="stable")[:depth]
                assert np.isfinite(v[order]).all()
                result.append(order)
        return np.stack(result)

    print(domain, "encoding", len(qs), flush=True)
    keys = encode(titles, 192)
    candidates = rank(keys, 3)
    full_rank = rank(encode(full, 512), 100)
    body_rank = rank(encode(bodies, 512), 100)
    full_sim = encode(full[:n], 192) @ keys.T
    body_sim = encode(bodies, 192) @ keys.T
    print(domain, "reviewing", 3*n, flush=True)
    logits = verify(titles, docs, candidates)
    assert np.isfinite(logits).all()
    np.savez(CACHE / (domain+".npz"), ids=[q["id"] for q in qs], full_rank=full_rank,
             body_rank=body_rank, full_sim=full_sim, body_sim=body_sim,
             candidates=candidates, logits=logits, vector_hash=sha(matrix))
    print(domain, "saved", flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(E5, local_files_only=True)
    encoder = AutoModel.from_pretrained(E5, local_files_only=True).eval()
    mini_tokenizer = AutoTokenizer.from_pretrained(MINI, local_files_only=True)
    verifier = AutoModelForSequenceClassification.from_pretrained(MINI, local_files_only=True).eval()
    for d in DOMAINS:
        if not (CACHE / (d+".npz")).exists():
            infer(d)

"""Optional local inference. Exports token counts and scores, no question text."""
import argparse
import hashlib
import json
from pathlib import Path

from cqa_memory_inputs import (AutoModelForSeq2SeqLM, DATA, FLAN, PROMPTS, e,
                               generate, pq, write)
import cqa_tokens as study


def lengths(tokenizer, texts):
    return [len(v) for v in tokenizer(texts, truncation=True, max_length=192)["input_ids"]]


def pairs(model, tokenizer, rows):
    # Cache each current (probe, document) score once across the 100 histories.
    rows.sort(key=lambda x: len(x[-1]))
    for start in range(0, len(rows), 12):
        group = rows[start:start+12]
        x = tokenizer([(q, doc) for _, _, q, doc in group], padding=True,
                      truncation=True, max_length=192, return_tensors="pt")
        values = model(**x).logits.flatten().tolist()
        for row, val, n in zip(group, values, x.attention_mask.sum(1).tolist(), strict=True):
            yield row[0], row[1], val, n


@e.torch.inference_mode()
def build(d, path, mini, verifier, tokenizer, flan, encoder, *, root=None, generated_data=None):
    data, archive, hist, picks, sha = study.inputs(d, root=root)
    folder = DATA / d
    for name, expected in data["hashes"].items():
        assert e.sha(folder / name) == expected
    corpus = {int(r["_id"]): (r["title"].strip(), r["text"]) for r in
              pq.read_table(folder / "corpus.parquet").to_pylist()}
    queries = {int(r["_id"]): r["text"].strip() for r in
               pq.read_table(folder / "queries.parquet").to_pylist()}
    titles = [corpus[k][0] for k in data["earlier"]]
    probes = [queries[k] for k in data["probes"]]
    old_queries = lengths(encoder, ["query: " + q for q in titles])
    new_queries = lengths(encoder, ["query: " + q for q in probes])
    accepted = [j for j, pick in enumerate(picks) if pick is not None]
    if generated_data is None:
        usage = {}
        texts = generate([titles[j] for j in accepted], tokenizer, flan, usage=usage)
        keyed = dict(zip(accepted, texts, strict=True))
    else:
        keyed, usage = generated_data
        assert sorted(keyed) == accepted
    generated = hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()
    if generated != archive["generated_sha256"]:
        raise ValueError(f"{d}: generated text does not reproduce the archived digest")
    print(d, "FLAN digest verified", len(usage), flush=True)
    history = []
    idx = 0
    for j, (title, pool) in enumerate(zip(titles, data["old"], strict=True)):
        # Match cqa_inputs.py, including both fields and truncation of the pair.
        lens = lengths(mini, [(title, "\n".join(corpus[k])) for k in pool])
        assert len(lens) == len(pool) and 0 < len(pool) <= 20
        ran = j in keyed
        tokens = [usage[k] for k in range(idx, idx+len(PROMPTS))] if ran else []
        idx += len(tokens)
        expanded = lengths(encoder, ["query: " + s for s in keyed[j]]) if keyed.get(j) else []
        history.append(dict(mini=sum(lens), key=old_queries[j], flan=tokens, expansion=expanded))
    assert idx == len(usage)
    rows = []
    for i, (base, arms) in enumerate(study.views(data, archive, hist, picks)):
        needed = set(base[:10])
        for lists in arms.values():
            for short in lists:
                needed.update(short)
        rows.extend((i, k, probes[i], "\n".join(corpus[k])) for k in sorted(needed))
    print(d, "current pairs", len(rows), flush=True)
    scores = [[] for _ in probes]
    for i, doc, logit, size in pairs(verifier, mini, rows):
        scores[i].append([doc, logit, size])
    write(path, dict(source=sha, generated_sha256=generated,
                     mini_model=e.sha(e.MINI / "model.safetensors"),
                     mini_tokenizer=e.sha(e.MINI / "tokenizer.json"),
                     history=history, queries=new_queries, pairs=scores))
    print(d, "saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e.ROOT / "runs/cqa-token-inputs")
    args = parser.parse_args()
    e.torch.set_num_threads(4)
    e.torch.manual_seed(study.mem.SEED)
    tokenizer = e.AutoTokenizer.from_pretrained(FLAN, local_files_only=True)
    flan = AutoModelForSeq2SeqLM.from_pretrained(FLAN, local_files_only=True).eval()
    mini = e.AutoTokenizer.from_pretrained(e.MINI, local_files_only=True)
    verifier = e.AutoModelForSequenceClassification.from_pretrained(e.MINI, local_files_only=True).eval()
    encoder = e.AutoTokenizer.from_pretrained(e.E5, local_files_only=True)
    for d in study.mem.DOMAINS:
        path = args.out / f"{d}.json"
        if not path.exists():
            build(d, path, mini, verifier, tokenizer, flan, encoder)

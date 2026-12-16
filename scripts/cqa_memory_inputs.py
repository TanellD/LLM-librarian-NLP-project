"""Optional offline builder for the historical lists and E5 products, no API calls."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoModelForSeq2SeqLM

import reserved_inference as e
from bright12_inputs import lexical, pq
from cqa_download import DATA, DOMAINS
from cqa_replay import OUT as BASE, auto_select, fuse, read

FLAN = e.ROOT / "models/flan-t5-base-7bcac57"
PROMPTS = ("Rephrase this technical question: ", "Answer this technical question briefly: ")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf8", newline="\n")


@e.torch.inference_mode()
def generate(texts, tok, model, *, usage=None):
    inputs = [p + t for t in texts for p in PROMPTS]
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    out = [None] * len(inputs)
    for start in range(0, len(order), 24):
        group = order[start:start + 24]
        x = tok([inputs[i] for i in group], return_tensors="pt", padding=True,
                truncation=True, max_length=192)
        ids = model.generate(**x, do_sample=False, num_beams=1, max_new_tokens=32)
        if usage is not None:
            for i, mask, row in zip(group, x.attention_mask, ids, strict=True):
                # Skip the decoder start token. Include EOS but not subsequent padding.
                tokens = row[1:].tolist()
                size = tokens.index(tok.eos_token_id) + 1 if tok.eos_token_id in tokens else len(tokens)
                usage[i] = [int(mask.sum()), size]
        for i, text in zip(group, tok.batch_decode(ids, skip_special_tokens=True), strict=True):
            out[i] = " ".join(text.split())
    return [list(dict.fromkeys(s for s in out[i:i+2] if s)) for i in range(0, len(out), 2)]


def unit(v):
    x = v.astype(np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@e.torch.inference_mode()
def embed_docs(ids, corpus):
    order = sorted(set(ids), key=lambda k: (len(corpus[k][0]), k))
    out = {}
    for start in range(0, len(order), 64):
        group = order[start:start+64]
        x = e.tokenizer(["passage: " + corpus[k][0] for k in group], return_tensors="pt",
                        padding=True, truncation=True, max_length=192)
        states = e.encoder(**x).last_hidden_state
        v = (states * x.attention_mask.unsqueeze(-1)).sum(1)
        out.update(zip(group, unit(v.numpy()), strict=True))
    return out


def build(domain, dst, tok, flan, manifest, *, base=BASE, usage=None):
    record = read(base / f"{domain}.json")
    folder = DATA / domain
    for name, h in record["hashes"].items():
        assert e.sha(folder / name) == h
    corpus = {int(row["_id"]): (row["title"].strip(), row["text"]) for row in
              pq.read_table(folder / "corpus.parquet").to_pylist()}
    earlier = record["earlier"]
    titles = [corpus.pop(k)[0] for k in earlier]
    # Recover the historical ranking without using any later question or relevance labels.
    ids = np.array(list(corpus))
    docs = [t + "\n" + b for t, b in corpus.values()]
    pools = lexical(titles, docs, (ids >= key for key in earlier), depth=100)
    raw = [[int(ids[k]) for k in row if ids[k] < key]
           for key, row in zip(earlier, pools, strict=True)]
    assert [r[:20] for r in raw] == record["old"]
    print(domain, "historical lists verified", len(raw), flush=True)
    selected = [auto_select(p, v) for p, v in zip(record["old"], record["logits"], strict=True)]
    writes = defaultdict(list)
    for i, doc in enumerate(selected):
        if doc is not None:
            writes[doc].append(i)
    accepted = sorted(i for group in writes.values() for i in group)
    expansions = generate([titles[j] for j in accepted], tok, flan, usage=usage)
    expansions = dict(zip(accepted, expansions, strict=True))
    terms = sorted({s for units in expansions.values() for s in units})
    print(domain, "generated", len(terms), "distinct units", flush=True)
    u = dict(zip(terms, unit(e.encode(terms, 192)), strict=True))
    old = unit(e.encode(titles, 192))
    docs = embed_docs((k for row in raw for k in row), corpus)
    lists = []
    for j, row in enumerate(raw):
        scores = np.stack([docs[k] for k in row]) @ old[j]
        order = np.argsort(-scores, kind="stable")
        lists.append(fuse([row[z] for z in order], row[:20]))
    queries = {int(row["_id"]): row["text"].strip() for row in
               pq.read_table(folder / "queries.parquet").to_pylist()}
    now = unit(e.encode([queries[k] for k in record["probes"]], 192))
    np.testing.assert_allclose(now @ old.T, record["sim"], rtol=0, atol=5e-5)
    blocks = []
    for doc, js in sorted(writes.items()):
        # Compute products for every possible write, before masking by history and ID.
        units = sorted({s for j in js for s in expansions[j]})
        mat = np.stack([docs[doc], *old[js], *(u[s] for s in units)])
        lookup = {s: 1 + len(js) + k for k, s in enumerate(units)}
        rows = [i for i, pool in enumerate(record["raw"]) if doc in pool]
        cross = now[rows] @ mat.T
        for i, v in zip(rows, cross, strict=True):
            before = record["cosine"][i][record["raw"][i].index(doc)]
            assert abs(v[0] - before) < 5e-5
        blocks.append(dict(doc=doc, keys=js, spans=[[lookup[s] for s in expansions[j]] for j in js],
                           gram=(mat @ mat.T).round(10).tolist(), rows=rows,
                           products=cross.round(10).tolist()))
    digest = hashlib.sha256(json.dumps(expansions, sort_keys=True).encode()).hexdigest()
    write(dst / (domain + ".json"), dict(manifest=manifest, source=e.sha(base / f"{domain}.json"),
                                        generated_sha256=digest, lists=lists, blocks=blocks))
    print(domain, "saved", len(blocks), "document blocks", flush=True)
    return expansions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e.ROOT / "runs/cqa-memory-inputs")
    args = parser.parse_args()
    e.torch.set_num_threads(4)
    e.torch.manual_seed(20261213)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5, local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5, local_files_only=True).eval()
    tokenizer = e.AutoTokenizer.from_pretrained(FLAN, local_files_only=True)
    flan = AutoModelForSeq2SeqLM.from_pretrained(FLAN, local_files_only=True).eval()
    meta = {key: {p.name: e.sha(p) for p in folder.iterdir()
                  if p.is_file() and p.suffix in (".safetensors", ".json")}
            for key, folder in (("flan", FLAN), ("e5", e.E5))}
    for d in DOMAINS:
        if not (args.out / (d + ".json")).exists():
            build(d, args.out, tokenizer, flan, meta)

"""Build test-independent search cards from BRIGHT passages for DIVER's top 100."""
import hashlib
import re
from collections import Counter
import numpy as np
import reserved_inference as e
from score_diver import CACHED, OUTPUT, DOMAINS, ROOT, read

TARGET = ROOT/"results/diver-paired-v1"


def words(text):
    return re.findall(r"[a-z]{3,}",text.lower())


def card(text,df,n):
    counts = Counter(words(text))
    kept = [t for t in counts if df[t]>=2]
    best = set(sorted(kept,key=lambda t:-(1+np.log(counts[t]))*np.log((n+1)/(df[t]+1)))[:8])
    return "What explains "+" ".join(t for t in counts if t in best)+"?" if best else None


def build(d):
    path = ROOT/"data/bright-study"/d
    docs = read(path/"documents.json")
    ids = [x["id"] for x in docs]
    assert ids==read(ROOT/"data/bright-encoding/ids.json")[d+"-documents"]
    file = CACHED/(d+".npz")
    assert hashlib.sha256(file.read_bytes()).hexdigest()==read(OUTPUT/"rankings.json")[d]["meta"]["sha256"]
    raw = np.load(file,allow_pickle=False)
    pools = dict(zip(raw["keys"].tolist(),raw["order"].tolist()))
    df = Counter()
    for item in docs:
        df.update(set(words(item["content"])))
    used = sorted(set(x for pool in pools.values() for x in pool))
    cards = {x:card(docs[x]["content"],df,len(docs)) for x in used}
    unique = list(dict.fromkeys(t for t in cards.values() if t))
    print(d,len(used),len(unique),flush=True)
    enc = dict(zip(unique,e.encode(unique,192)))
    db = np.load(ROOT/f"artifacts/bright-vectors/e5-{d}-documents.npy",mmap_mode="r")
    questions = read(path/"development.json")+read(path/"evaluation.json")
    vectors = e.encode([q["query"].strip() for q in questions],192)
    result = {}
    for q,v in zip(questions,vectors):
        pool = pools[q["id"]]
        assert set(q["excluded_ids"]).isdisjoint(ids[x] for x in pool)
        sims = [float(enc[cards[x]]@v) if cards[x] else None for x in pool]
        plain = (db[pool]@v).tolist()
        gold = set(q["gold_ids"])
        result[d+":"+q["id"]] = dict(cards=sims,plain=plain,
            relevant=[i for i,x in enumerate(pool) if ids[x] in gold],total=len(gold))
    import json
    TARGET.mkdir(parents=True,exist_ok=True)
    (TARGET/(d+".json")).write_bytes((json.dumps(result,separators=(",",":"),allow_nan=False)+"\n").encode())
    print(d,"complete",flush=True)


if __name__=="__main__":
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    for domain in DOMAINS:
        build(domain)

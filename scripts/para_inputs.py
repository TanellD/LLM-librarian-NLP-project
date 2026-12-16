"""Build label-free historical BM25 candidates and E5 similarities locally."""
import re
from bright12_inputs import lexical, e, pq
from paired12 import TASKS, ROOT, CACHE, DEST, read, save, sha

OUT = ROOT/"results/paraphrase-check"


def words(text):
    return re.findall(r"\w+",text.casefold())


def diagnostics(full, rewritten):
    a,b = words(full),words(rewritten)
    nums = lambda x: set(re.findall(r"\b\d+(?:\.\d+)?\b",x))
    return dict(length=len(b),original=len(a),copy=a==b,prefix=a[:len(b)]==b,
                numbers_lost=bool(nums(full)-nums(rewritten)),
                overlap=len(set(a)&set(b))/max(1,len(set(a)|set(b))))


def build(d,rewrites):
    paths = [CACHE/f"{d}-{k}.parquet" for k in ("examples","documents")]
    block = read(DEST/f"{d}.json")["original"]
    for path,k in zip(paths,("examples","documents")):
        assert sha(path)==block["meta"][k]
    rows = pq.read_table(paths[0],columns=["id","query","excluded_ids"]).to_pylist()
    assert block["keys"]==[q["id"] for q in rows]
    docs = pq.read_table(paths[1],columns=["id","content"])
    ids = {key:i for i,key in enumerate(docs["id"].to_pylist())}
    exclude = [[ids[x] for x in q["excluded_ids"] if x in ids] for q in rows]
    full = [q["query"].strip() for q in rows]
    rew = [rewrites[d+":"+q["id"]]["value"] or "" for q in rows]
    pools = lexical(rew,docs["content"].to_pylist(),exclude,depth=20)
    assert all(len(set(p))==20 and set(p).isdisjoint(b) for p,b in zip(pools,exclude))
    sim = e.encode(full,192)@e.encode(rew,192).T
    for i,s in enumerate(rew):
        if not s:
            sim[:,i]=-2
    save(OUT/f"{d}.json",dict(keys=block["keys"],top20=pools,similarities=sim.tolist(),
        diagnostics=[diagnostics(q,s) if s else None for q,s in zip(full,rew)]))
    print(d,len(rows),flush=True)


if __name__=="__main__":
    e.torch.set_num_threads(4)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5,local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5,local_files_only=True).eval()
    rewrites = read(OUT/"rewrite.json")
    for d in TASKS:
        build(d,rewrites)

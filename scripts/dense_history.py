"""Replay matched historical retrievers on the same three BRIGHT tasks."""
import argparse
from score_bright12 import ROOT, CACHE, TARGET, TASKS, abbreviate, read, save, ndcg, contributions, match, paired, np
from score_history20 import OUT, fuse
from score_diver import load, SOURCE

DEST = ROOT/"results/dense-history-v1"


def build(only=None):
    import reserved_inference as e
    import pyarrow.parquet as pq
    e.torch.set_num_threads(4)
    ids = read(ROOT/"data/bright-encoding/ids.json")
    configs = read(ROOT/"data/bright-encoding/manifest.json")["config"]["models"]
    earlier = read(SOURCE/"workload.json")["earlier_requests"]
    work = load(SOURCE)
    for cfg in configs:
        name = cfg["key"]
        if only and name!=only:
            continue
        path = ROOT/"models"/("models--"+cfg["model"].replace("/","--"))/"snapshots"/cfg["revision"]
        tok = e.AutoTokenizer.from_pretrained(path,local_files_only=True)
        model = e.AutoModel.from_pretrained(path,local_files_only=True).eval()
        for d in TASKS[:3]:
            data = read(TARGET/(d+".json"))
            for kind in ("examples","documents"):
                f = CACHE/f"{d}-{kind}.parquet"
                assert e.sha(f)==data["hashes"][f.name]
            docs = pq.read_table(CACHE/f"{d}-documents.parquet",columns=["id"])["id"].to_pylist()
            assert docs==ids[d+"-documents"]
            index = {x:i for i,x in enumerate(docs)}
            qs = pq.read_table(CACHE/f"{d}-examples.parquet",columns=["id","query","excluded_ids"]).to_pylist()
            assert [q["id"] for q in qs]==[r["key"] for r in data["rows"]]
            by_key = {d+":"+q["id"]:q for q in qs}
            keys = [r["key"] for r in work[d][0]["queries"]]
            matrix = ROOT/f"artifacts/bright-vectors/{name}-{d}-documents.npy"
            db = np.load(matrix,mmap_mode="r")
            assert db.shape==(len(docs),cfg["dimensions"])
            result = dict(model=cfg,vector_hash=e.sha(matrix))
            for arm,items in (("short",[(q,abbreviate(q["query"])) for q in qs]),
                              ("reworded",[(by_key[k],earlier[k]) for k in keys]),
                              ("full",[(q,q["query"].strip()) for q in qs])):
                pools = [None]*len(items)
                order = sorted(range(len(items)),key=lambda i:len(items[i][1]))
                for start in range(0,len(items),8):
                    batch = order[start:start+8]
                    args = tok([cfg["query_prefix"]+items[i][1] for i in batch],
                               truncation=True,max_length=512,padding=True,return_tensors="pt")
                    with e.torch.inference_mode():
                        x = model(**args).last_hidden_state
                        z = (x*args.attention_mask.unsqueeze(-1)).sum(1) if name=="e5" else x[:,0]
                        scores = e.torch.nn.functional.normalize(z).numpy() @ db.T
                    for i,v in zip(batch,scores):
                        blocked = [index[k] for k in items[i][0]["excluded_ids"] if k in index]
                        v[blocked] = -np.inf
                        top = np.argsort(-v,kind="stable")[:20]
                        assert np.isfinite(v[top]).all()
                        pools[i] = top.tolist()
                result[arm] = pools
                print(name,d,arm,len(items),flush=True)
            save(DEST/f"{name}-{d}.json",result)
        del model


def replay(rows,pools,choices,known):
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    delta = np.zeros_like(choices,dtype=float)
    for i,r in enumerate(rows):
        for j in np.unique(choices[:,i]):
            if j>=0:
                ranking = fuse(r["pool"],pools[j])
                delta[choices[:,i]==j,i] = ndcg(ranking,r["gold"])-raw[i]
    v = contributions(delta,known,.5)
    return dict(gain=v.mean(),recurring_gain=contributions(delta,known,1.).mean(),
                helped=int((v>1e-10).sum()),hurt=int((v< -1e-10).sum()),
                unfamiliar_gain=contributions(delta,known,0.).mean()),v


def task(d,subset,work,methods):
    data = read(TARGET/(d+".json"))
    full = read(OUT/(d+"-full.json"))
    source = data["rows"]
    index = {d+":"+r["key"]:i for i,r in enumerate(source)}
    block,hist,known = work[d]
    dev = [index[r["key"]] for r in block["queries"]]
    selected = dict(all=list(range(len(source))),reworded=dev,
                    reserved=[i for i in range(len(source)) if i not in dev])[subset]
    rows = [source[i] for i in selected]
    n = len(rows)
    if subset!="reworded":
        rng = np.random.default_rng(20261213+TASKS.index(d))
        hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
        known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    sim = {k:np.asarray(v["similarities"])[np.ix_(selected,selected)]
           for k,v in [("short",data),("full",full)]}
    if subset=="reworded":
        sim["reworded"] = block["similarities"]
    raw = np.array([ndcg(r["pool"],r["gold"]) for r in rows])
    stats = dict(n=n,baseline=contributions(raw,known,.5).mean())
    groups = {}
    for name in methods:
        if name in ("e5","bge"):
            candidates = read(DEST/f"{name}-{d}.json")
        elif name=="bm25":
            candidates = dict(short=read(OUT/(d+".json")),full=full["bm25"])
        else:
            candidates = dict(full=full["original"])
        for arm,matrix in sim.items():
            if arm not in candidates:
                continue
            pools = candidates[arm] if arm=="reworded" else [candidates[arm][i] for i in selected]
            assert len(pools)==n and all(len(p)==len(set(p))==20 for p in pools)
            assert all(0<=x<data["documents"] for p in pools for x in p)
            key = name+"_"+arm
            stats[key] = dict(hits=sum(bool(set(p)&set(r["gold"])) for p,r in zip(pools,rows)))
            for policy,c in (("semantic",match(matrix,hist,.03)),("identity",np.where(known,np.arange(n),-1))):
                assert np.all((c==-1)|(c[:,:,None]==hist[:,None,:]).any(axis=2))
                result,v = replay(rows,pools,c,known)
                stats[key][policy] = result
                groups[key+"_"+policy] = v
    return stats,groups


def run(methods=("e5","bge","bm25","diver")):
    work = load(SOURCE)
    result = {}
    for subset in ("all","reserved","reworded"):
        records = {d:task(d,subset,work,methods) for d in TASKS[:3]}
        stats,groups = zip(*records.values())
        base = np.mean([s["baseline"] for s in stats])
        macro = dict(n=sum(s["n"] for s in stats),baseline=base)
        contrasts = {}
        for key in stats[0]:
            if key in ("n","baseline"):
                continue
            row = dict(hits=sum(s[key]["hits"] for s in stats))
            for policy in ("semantic","identity"):
                parts = [g[key+"_"+policy] for g in groups]
                gain = np.mean([v.mean() for v in parts])
                row[policy] = dict(score=base+gain,gain=gain,ci=paired(parts),
                    helped=sum(s[key][policy]["helped"] for s in stats),
                    hurt=sum(s[key][policy]["hurt"] for s in stats),
                    recurring_gain=np.mean([s[key][policy]["recurring_gain"] for s in stats]))
                name,arm = key.split("_")
                if arm!="full":
                    diff = [g[key+"_"+policy]-g[name+"_full_"+policy] for g in groups]
                    contrasts[key+"_"+policy+"_vs_full"] = dict(
                        gain=np.mean([v.mean() for v in diff]),ci=paired(diff))
            macro[key] = row
        result[subset] = dict(macro=macro,contrasts=contrasts,tasks={d:s for d,(s,g) in records.items()})
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if args.build:
        build()
    summary = run()
    for subset,report in summary.items():
        print(subset,report["macro"]["baseline"])
        for k,v in report["macro"].items():
            if isinstance(v,dict):
                print(k,v["hits"],round(v["semantic"]["score"],3),
                      np.round(v["semantic"]["ci"],3),round(v["identity"]["score"],3))
    if args.check:
        assert read(DEST/"summary.json")==summary
    else:
        save(DEST/"summary.json",summary)

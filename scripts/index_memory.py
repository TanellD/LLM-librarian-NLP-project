"""Exact replay of sparse index updates using cached inner products."""
from collections import defaultdict
import argparse
from score_diver import ROOT,SOURCE,load,read,save,majority,match,contributions,paired,np

DEST = ROOT/"results/index-memory-v1"
METHODS = ("mean","multi","erm_batch","matched")
FEEDBACK = ("automatic","checks","p100","p90","p75","p50")
DISCOUNT = 1/np.log2(np.arange(2,12))


def feedback(rows,kind,seed):
    if kind=="automatic":
        return [majority(r) for r in rows]
    if kind=="checks":
        return [next((doc for doc in r["generated"][:3] if doc in r["positive"]),None) for r in rows]
    rng = np.random.default_rng(seed)
    probability = int(kind[1:])/100
    result = []
    for r in rows:
        wrong = [j for j in r["generated"][:3] if j not in r["positive"]]
        if not wrong:
            wrong = [q["resolved"] for q in rows if q["resolved"] not in r["positive"]]
        u = rng.random()
        mistake = int(rng.choice(wrong))
        result.append(r["resolved"] if u<probability else mistake)
    return result


def cosine_sum(g,s,ids,weights):
    weights = np.asarray(weights)
    norm = np.sqrt(weights@g[np.ix_(ids,ids)]@weights)
    return (s[:,ids]@weights)/norm


def evolve(g,s,spans,doc,queries,method):
    if method=="multi":
        return s[:,[doc]+queries].max(axis=1)
    if method=="mean":
        return cosine_sum(g,s,[doc]+queries,[1]+[1/len(queries)]*len(queries))
    if method!="erm_batch":
        raise ValueError(method)
    scores = {}
    for q in queries:
        units = spans[q]
        gains = cosine_sum_units(g,q,doc,units)
        keep = gains>0
        weights = np.exp(gains[keep])
        weights /= weights.sum() if keep.any() else 1
        for u,v in zip(np.asarray(units)[keep],weights*gains[keep]):
            scores[u] = scores.get(u,0)+v
    best = sorted(scores,key=scores.get,reverse=True)[:2]
    return cosine_sum(g,s,[doc]+best,[1]*(1+len(best))) if best else s[:,doc]


def cosine_sum_units(g,q,doc,units):
    return (g[q,doc]+g[q,units])/np.sqrt(g[doc,doc]+g[units,units]+2*g[doc,units])-g[q,doc]


class Index:
    def __init__(self,record,rows):
        assert [r["key"] for r in rows]==record["keys"]
        self.rows = rows
        self.spans = record["spans"]
        self.s = np.asarray(record["similarities"])
        self.g = np.asarray(record["gram"])
        self.n = len(rows)
        self.m = len(record["touched"])
        self.offset = len(self.g)-self.m
        self.ids = {doc:i for i,doc in enumerate(record["touched"])}
        self.depth = len(record["rankings"][0])
        assert self.depth>=100+self.n//2
        self.docs = np.empty((self.n,self.m+self.depth),dtype=int)
        self.scores = np.full(self.docs.shape,-np.inf)
        self.allowed = np.ones((self.n,self.m),dtype=bool)
        self.relevant = np.zeros_like(self.docs,dtype=bool)
        self.total = np.asarray([len(set(r["positive"])) for r in rows])
        self.ideal = np.array([DISCOUNT[:k].sum() for k in self.total])
        for i,(docs,vals,excluded) in enumerate(zip(record["rankings"],record["values"],record["excluded"],strict=True)):
            self.docs[i] = record["touched"]+docs
            self.scores[i,:self.m] = self.s[i,self.offset:]
            for j in excluded:
                self.allowed[i,self.ids[j]] = False
            for j,(doc,v) in enumerate(zip(docs,vals,strict=True)):
                if doc in self.ids:
                    self.scores[i,self.ids[doc]] = v
                else:
                    self.scores[i,self.m+j] = v
            self.relevant[i] = np.isin(self.docs[i],rows[i]["positive"])
        self.scores[:,:self.m][~self.allowed] = -np.inf
        self.order = np.argsort(self.docs,axis=1,kind="stable")
        self.indices = np.arange(self.n)[:,None]
        self.original_top100 = [{self.ids[j] for j in p[:100] if j in self.ids}
                                for p in record["rankings"]]
        self.base = self.metrics(self.scores)
        self.cache = {}

    def metrics(self,scores):
        sorted_idx = np.argsort(-scores[self.indices,self.order],axis=1,kind="stable")[:,:100]
        positions = self.order[self.indices,sorted_idx]
        hits = self.relevant[self.indices,positions]
        return np.stack([100*(hits[:,:10]@DISCOUNT)/self.ideal,100*hits.sum(axis=1)/self.total])

    def apply(self,hist,selected,method,choices,weights=None):
        scores = self.scores.copy()
        if method in ("matched","restricted"):
            for i,j in enumerate(choices):
                if j>=0 and selected[j] is not None:
                    col = self.ids[selected[j]]
                    if self.allowed[i,col] and (method=="matched" or col in self.original_top100[i]):
                        scores[i,col] = 2.
        else:
            updates = defaultdict(list)
            for j in hist:
                if selected[j] is not None:
                    updates[self.ids[selected[j]]].append(int(j))
            for col,queries in updates.items():
                queries.sort()
                strength = tuple(weights[j] for j in queries) if weights is not None else ()
                key = (method,col,tuple(queries),strength)
                if key not in self.cache:
                    if method=="weighted":
                        if len(strength)!=len(queries):
                            raise ValueError("Missing evidence weights")
                        self.cache[key] = cosine_sum(self.g,self.s,[self.offset+col]+queries,
                            [1]+[w/len(queries) for w in strength])
                    else:
                        self.cache[key] = evolve(self.g,self.s,self.spans,self.offset+col,queries,method)
                scores[:,col] = np.where(self.allowed[:,col],self.cache[key],-np.inf)
        return self.metrics(scores)


def evaluate(d,model,work):
    block,hist,known = work[d]
    rows = block["queries"]
    idx = Index(read(DEST/f"{model}-{d}.json"),rows)
    choices = match(block["similarities"],hist,.03)
    base = contributions(idx.base[0],known,.5).mean()
    out = dict(base=base,recall=contributions(idx.base[1],known,.5).mean(),n=len(rows))
    parts = {}
    for kind in FEEDBACK:
        selected = [feedback(rows,kind,123456+seed) for seed in range(len(hist))]
        writes = [int(doc in rows[j]["positive"]) for h,picks in zip(hist,selected)
                  for j in h if (doc:=picks[j]) is not None]
        out[kind] = dict(writes=len(writes),listed=sum(writes))
        for method in METHODS:
            changes = np.array([idx.apply(h,picks,method,c)-idx.base
                                for h,picks,c in zip(hist,selected,choices)])
            v = contributions(changes[:,0],known,.5)
            rec = contributions(changes[:,1],known,.5)
            parts[kind,method] = v
            out[kind][method] = dict(score=base+v.mean(),gain=v.mean(),
                recurring_gain=contributions(changes[:,0],known,1.).mean(),
                new_gain=contributions(changes[:,0],known,0.).mean(),
                recall_gain=rec.mean(),better=int((v>1e-9).sum()),worse=int((v< -1e-9).sum()))
    return out,parts


def run():
    work = load(SOURCE)
    results = {}
    for model in ("e5","bge"):
        data = {d:evaluate(d,model,work) for d in work}
        stats,groups = zip(*data.values())
        macro = {k:np.mean([s[k] for s in stats]) for k in ("base","recall")}
        print(model,macro,flush=True)
        for kind in FEEDBACK:
            row = {k:sum(s[kind][k] for s in stats) for k in ("writes","listed")}
            for method in METHODS:
                entry = {}
                for field in stats[0][kind][method]:
                    vals = [s[kind][method][field] for s in stats]
                    entry[field] = sum(vals) if field in ("better","worse") else np.mean(vals)
                entry["ci"] = paired([g[kind,method] for g in groups])
                for other in ("erm_batch","matched"):
                    if method!=other:
                        diff = [g[kind,method]-g[kind,other] for g in groups]
                        entry["vs_"+other] = dict(gain=np.mean([v.mean() for v in diff]),ci=paired(diff))
                row[method] = entry
            macro[kind] = row
            print(kind,[(m,round(row[m]["gain"],3),np.round(row[m]["ci"],2).tolist()) for m in METHODS],flush=True)
        results[model] = dict(macro=macro,tasks={d:r for d,(r,_) in data.items()})
    return results


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k,v in a.items():
                    check(v,b[k])
            else:
                np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
        check(result,read(DEST/"summary.json"))
    else:
        save(DEST/"summary.json",result)

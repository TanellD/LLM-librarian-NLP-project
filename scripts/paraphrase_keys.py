"""Compare historical DIVER lists on the synthetic development paraphrases."""
import re
from index_memory import Index, SOURCE, load, match
from ten_keys import merged, closest_merge, ROOT, DEST, read, save, ndcg, paired, np, contributions, argparse

OUT = DEST/"paraphrases.json"


def overlap():
    early = read(SOURCE/"workload.json")["earlier_requests"]
    counts = {}
    for domain in load(SOURCE):
        for row in read(ROOT/f"data/bright-study/{domain}/development.json"):
            key = domain+":"+row["id"]
            a,b = [set(re.findall("[a-z0-9]+",s.lower())) for s in (early[key],row["query"])]
            assert a and b
            counts[key] = [len(a&b),len(a),len([w for w in a&b if len(w)>=4])]
    assert counts.keys()==early.keys()
    return counts


def task(domain,block,hist,known,model):
    data = read(ROOT/f"results/index-memory-v1/{model}-{domain}.json")
    idx = Index(data,block["queries"])
    excluded = read(DEST/f"excluded-{domain}.json")
    archive = read(ROOT/f"results/diver12-v1/{domain}.json")
    def align(name):
        source = archive[name]
        ranks = dict(zip(source["keys"],source["top20"],strict=True))
        return [ranks[r["key"].split(":",1)[1]][:10] for r in idx.rows]
    history,current = align("reworded"),align("original")
    sim = idx.s[:,:idx.n]
    choices = {"e5_cache":match(block["similarities"],hist,.03),
               "same_encoder_cache":match(sim,hist,.03),
               "bm25":np.array(block["controls"]["bm25"])}
    for c in choices.values():
        assert np.all((c==-1)|(c[:,:,None]==hist[:,None,:]).any(axis=2))
    scores = {k:np.zeros(known.shape) for k in (*choices,"base","keys","one_history","fresh_diver")}
    for i,row in enumerate(idx.rows):
        blocked = set(excluded[row["key"]])
        assert not any(blocked.intersection(p) for p in history+[current[i]])
        docs,values = data["rankings"][i][:10],data["values"][i][:10]
        gold = row["positive"]
        base = ndcg(docs,gold)
        np.testing.assert_allclose(base,idx.base[0,i])
        scores["base"][:,i] = base
        scores["fresh_diver"][:,i] = ndcg(current[i],gold)
        cached = np.array([ndcg(p,gold) for p in history])
        for name,c in choices.items():
            scores[name][:,i] = np.where(c[:,i]>=0,cached[c[:,i]],base)
        for t,active in enumerate(np.where(known,sim[i],-np.inf)):
            full = merged(docs,values,history,active,blocked)
            single = closest_merge(docs,values,history,active,blocked)
            assert full==single
            scores["keys"][t,i] = ndcg(full,gold)
            scores["one_history"][t,i] = ndcg(single,gold)
    return {k:np.stack([contributions(v,known,.5),contributions(v,known,1.),
                        contributions(v,known,0.),np.where(known,v,0).sum(0)/known.sum(0)])
            for k,v in scores.items()}


def run(counts):
    blocks = load(SOURCE)
    result = {"overlap":counts}
    for model in ("e5","bge"):
        groups = [task(d,*inputs,model) for d,inputs in blocks.items()]
        low = [np.array([counts[r["key"]][2]==0 for r in block["queries"]])
               for block,_,_ in blocks.values()]
        report = {}
        for k in groups[0]:
            gaps = [g["keys"][0]-g[k][0] for g in groups]
            avg = np.mean([g[k].mean(axis=1) for g in groups],axis=0)
            report[k] = dict(score=avg[0],repeat=avg[1],new=avg[2],
                             no_long_shared_repeat=np.mean(np.concatenate(
                                 [g[k][3,mask] for g,mask in zip(groups,low,strict=True)])),
                             gap=np.mean([v.mean() for v in gaps]),ci=paired(gaps))
        result[model] = report
        for k,r in report.items():
            print(model,k,*[round(v,3) for v in [r["score"],r["repeat"],r["new"],
                  r["no_long_shared_repeat"],r["gap"],*r["ci"]]])
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    check = cli.parse_args().check
    if check:
        frozen = read(OUT)
        assert run(frozen["overlap"])==frozen
    else:
        save(OUT,run(overlap()))

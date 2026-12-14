"""Test rank fusion on earlier paraphrases in the original development split."""
import argparse
from score_diver import load, SOURCE
from score_history20 import read, save, TARGET, ROOT, match, ndcg, fuse, paired, contributions, np

OUTPUT = ROOT/"results/prefix-v1/reworded.json"


def run():
    tasks, groups = {}, {}
    for d,(block,hist,known) in load(SOURCE).items():
        rows = {d+":"+r["key"]:r for r in read(TARGET/(d+".json"))["rows"]}
        earlier = block["queries"]
        probes = [rows[r["key"]] for r in earlier]
        assert all(set(r["gold"])==set(q["positive"]) for r,q in zip(probes,earlier,strict=True))
        base = np.array([ndcg(r["pool"],r["gold"]) for r in probes])
        choices = {name:np.asarray(block["controls"][name]) for name in ("exact","bm25","tfidf")}
        choices["semantic"] = match(block["similarities"],hist,.03)
        choices["semantic_unexpanded"] = choices["semantic"]
        choices["identity"] = np.where(known,np.arange(len(probes)),-1)
        task = dict(n=len(probes),baseline=contributions(base,known,.5).mean())
        for name,c in choices.items():
            assert np.all((c==-1)|(c[:,:,None]==hist[:,None,:]).any(axis=2))
            delta = np.zeros_like(c,dtype=float)
            for i,r in enumerate(probes):
                for j in np.unique(c[:,i]):
                    if j>=0:
                        field = "original" if name=="semantic_unexpanded" else "generated"
                        order = fuse(r["pool"],earlier[j][field])
                        delta[c[:,i]==j,i] = ndcg(order,r["gold"])-base[i]
            v = contributions(delta,known,.5)
            groups.setdefault(name,[]).append(v)
            task[name] = dict(score=task["baseline"]+v.mean(),gain=v.mean(),
                              recurring_gain=contributions(delta,known,1.).mean(),
                              unfamiliar_gain=contributions(delta,known,0.).mean(),
                              correct_pct=100*np.mean(c[known]==np.where(known)[1]),
                              false_pct=100*np.mean(c[~known]>=0))
        tasks[d] = task
    macro = dict(n=sum(t["n"] for t in tasks.values()),base=np.mean([t["baseline"] for t in tasks.values()]))
    for k,v in groups.items():
        macro[k] = {f:np.mean([t[k][f] for t in tasks.values()]) for f in tasks[d][k]}
        macro[k]["ci"] = paired(v)
    return dict(macro=macro,tasks=tasks)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    result = run()
    print(result["macro"])
    if cli.parse_args().check:
        assert read(OUTPUT)==result
    else:
        save(OUTPUT,result)

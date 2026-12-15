"""Exact shuffled subsets and first-choice confirmation. No external requests."""
from collections import defaultdict
from itertools import combinations
import sys
from experience import (STEPS, ROOT, DEST, OUT as OLD, SIM, TASKS, np, setup, read, save,
                        apply, aggregate, reviews, rounded, paired, events)
from experience_actual import load_votes
from pipeline import REF, ndcg, context

OUT = ROOT/"results/review-controls-v1"
FIELDS = ("ndcg","recall100","changed_context","answer","missing","skip","avoided","tokens")


def subsets(k,original):
    if not 1<=k<=9+int(original):
        raise ValueError("Unavailable review depth")
    return np.array([((0,)+c if original else c) for c in combinations(range(1,10),k-int(original))])


def decide(votes):
    first = votes[...,0]
    count = (votes==first[...,None]).sum(-1)
    keep = (first>0)&(2*count>(votes>0).sum(-1))
    return aggregate(votes)[0],np.where(keep,first,0)


def distribution(picks):
    return (picks[...,None]==np.arange(21)).mean(axis=0)


def policies(bank,listed,seed,group):
    null = np.zeros((1,len(bank)),int)
    yield "base",distribution(null),False
    for k in STEPS[1:]:
        for kind in ("original","shuffled","prefix"):
            if kind=="shuffled" and k==10:
                continue
            ix = np.arange(k)[None,:] if kind=="prefix" else subsets(k,kind=="original")
            win,anchor = decide(bank[:,ix].transpose(1,0,2))
            yield f"{kind}/{k}/promote",distribution(win),False
            if kind!="shuffled":
                yield f"{kind}/{k}/confirm",distribution(anchor),False
                if not group:
                    yield f"{kind}/{k}/inject",distribution(win),True
    for scenario in ("p33","p80","p80-shared"):
        simulated = reviews(listed,*SIM[scenario],seed)
        for k in STEPS[1:]:
            win,anchor = decide(simulated[:,:,:k])
            yield f"{scenario}/{k}/promote",distribution(win),False
            yield f"{scenario}/{k}/confirm",distribution(anchor),False


def features(base,pool,gold,key,answers,tokens,skip):
    ctx = context(key,pool)
    return np.array([ndcg(pool,gold),100*len(gold.intersection(pool))/max(1,len(gold)),
        100*(base[:2]!=pool[:2]),answers.get(ctx,[0])[0],float(ctx not in answers),
        100*skip,tokens*skip,tokens])


def task(d,by,answers,blocked,tokens,group=False,all77=False):
    rows,known,matches,flash = setup(d,"group" if group else "reasoning")
    raw = setup(d,"original")[0] if group else rows
    archive = read(DEST/f"{d}.json")["abbreviated"]
    lookup = {d+":"+k:p for k,p in zip(archive["keys"],archive["top20"],strict=True)}
    ids = [i for i,r in enumerate(rows) if all77 or r["key"] in by]
    assert all77 or len(ids)==(3 if group else 10)
    pos = {j:t for t,j in enumerate(ids)}
    h = [lookup[r["key"]] for r in rows]
    if all77:
        pick = np.array([p.index(x)+1 if x is not None else 0 for x,p in zip(flash,h,strict=True)])
        configs = {"base":(distribution(np.zeros((1,len(ids)),int)),False)}
        for threshold in (1,3,10,100,None):
            active = [v if v and (threshold is None or flash[j] in raw[j]["pool"][:threshold]) else 0
                      for j,v in enumerate(pick)]
            configs[str(threshold or "any")] = distribution(np.array([active])),False
    else:
        listed = np.array([[x in rows[j]["gold"] for x in h[j]] for j in ids])
        bank = np.array([by[rows[j]["key"]] for j in ids])
        configs = {k:(p,inject) for k,p,inject in policies(bank,listed,20261215+TASKS.index(d),group)}
    weights = np.stack([v[0] for v in configs.values()])
    inject = np.array([v[1] for v in configs.values()])
    result = np.zeros((len(configs),len(ids),len(FIELDS)))
    for i,j,w in events(known,matches):
        if i not in pos:
            continue
        key = rows[i]["key"]
        if all77:
            mass = len(rows)*w.mean()
        else:
            mask = matches[:,i]==j
            cond = known[:,i]
            mass = .5*(mask[cond].mean()+mask[~cond].mean())
        base,gold = rows[i]["pool"],set(rows[i]["gold"])
        def vector(doc=None,injection=False):
            skip = group and doc is not None and doc not in blocked.get(key,[])
            method = "route" if group else ("inject" if injection else "promote")
            pool = apply(method,base,raw[i]["pool"],[],doc,blocked.get(key,[]))
            return features(base,pool,gold,key,answers,tokens[key] if group else 0,skip)
        if j not in pos:
            result[:,pos[i]] += mass*vector()
        else:
            p = weights[:,pos[j]]
            for flag in set(inject):
                mat = np.stack([vector(x,flag) for x in [None]+h[j]])
                result[inject==flag,pos[i]] += mass*(p[inject==flag]@mat)
    return dict(zip(configs,result,strict=True))


def summarize(tasks,group=False,all77=False):
    data = {}
    ref = "any" if all77 else "original/1/promote"
    for key in tasks[0]:
        vs = [r[key] for r in tasks]
        means = np.mean([a.mean(0) for a in vs],axis=0)
        record = dict(zip(FIELDS,means))
        record.pop("missing")
        if not group:
            record["answer_coverage_pct"] = 100*(1-np.mean([v[:,4].mean() for v in vs[:len(REF)]]))
        record.pop("tokens")
        record.pop("avoided")
        if group:
            record["token_pct"] = 100*means[6]/means[7]
        else:
            record.pop("skip")
        if not group and record["answer_coverage_pct"]<100:
            low = np.mean([v[:,3].mean() for v in vs[:len(REF)]])
            record["answer_bounds"] = [low,low+100-record["answer_coverage_pct"]]
        if group or any((v[:,4]>0).any() for v in vs[:len(REF)]):
            record.pop("answer")
        else:
            record["answer"] = np.mean([v[:,3].mean() for v in vs[:len(REF)]])
        for name,base in (("gain","base"),("vs_first",ref)):
            diff = [r[key][:,0]-r[base][:,0] for r in tasks]
            record[name] = np.mean([x.mean() for x in diff])
            if all77 or (not group and key in ("original/5/promote","original/5/confirm","original/10/promote",
                    "original/10/confirm","shuffled/1/promote","shuffled/5/promote","original/5/inject")):
                record[name+"_ci"] = paired(diff)
            if "answer" in record:
                diffs = [r[key][:,3]-r[base][:,3] for r in tasks[:len(REF)]]
                record["answer_"+name] = np.mean([x.mean() for x in diffs])
                if key in ("original/5/confirm","original/10/confirm","original/10/promote"):
                    record["answer_"+name+"_ci"] = paired(diffs)
        if key=="shuffled/5/promote" and not group:
            contrast = [r[key][:,0]-r["shuffled/1/promote"][:,0] for r in tasks]
            record["vs_single_shuffle"] = np.mean([x.mean() for x in contrast])
            record["vs_single_shuffle_ci"] = paired(contrast)
        data[key] = record
    return data


def run():
    stats = read(ROOT/"results/diver-v1/group-stats.json")
    assert sum(stats["tokens"].values())==stats["prompt"]+stats["generated"]
    args = (load_votes(),read(OLD/"generated-contexts.json")["scores"],read(OLD/"exclusions.json"),
            read(ROOT/"results/diver-v1/group-stats.json")["tokens"])
    report = {}
    for group,all77,label in [(False,False,"retrieval"),(True,True,"bypass"),(True,False,"overlap")]:
        tasks = [task(d,*args,group,all77) for d in (TASKS[:3] if group else TASKS)]
        report[label] = summarize(tasks,group,all77)
    actual = read(OLD/"actual.json")["results"]
    generated = read(OLD/"generated.json")["results"]
    for k in STEPS[1:]:
        for mode in ("promote","inject"):
            key = f"{k}/{mode}"
            row = report["retrieval"]["prefix/"+key]
            np.testing.assert_allclose([row["ndcg"],row["answer"]],[actual[key]["ndcg"],generated[key]["token_f1"]])
    np.testing.assert_allclose(report["bypass"]["any"]["ndcg"],read(OLD/"bypass.json")["route"])
    np.testing.assert_allclose(report["retrieval"]["shuffled/1/promote"]["vs_first"],read(OLD/"order.json")["difference"])
    return rounded(report)


if __name__=="__main__":
    report = run()
    if "--check" in sys.argv:
        assert report==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",report)
    print(report["retrieval"]["original/5/promote"])

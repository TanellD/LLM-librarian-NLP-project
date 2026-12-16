"""Offline cross-task promotion and matched controls. No inference or API keys."""
import sys
import numpy as np
from group9 import LOCAL, policies, prefix_lookup, PREFIX
from para_score import OUT as PARA, rankings
from pipeline import ROOT, TARGET, TASKS, DEST, setup, fuse, read, save, ndcg, paired, contributions
from librarian.memory import match, promote
from experience import rounded

OUT = ROOT/"results/adaptive"
TRAIN, TEST = TASKS[:3], TASKS[3:]
FEATURES = ("similarity","margin","log_history","log_raw","log_fused",
            "group_mean","disagreement","gap_to_leader","top10")


def group_scores(raw,record):
    scores = np.zeros((2,100))
    for i,(ids,values) in enumerate(record["groups"]):
        if values is not None:
            scores[i//10,ids] = values
    return {doc:scores[:,j] for j,doc in enumerate(raw)}


def features(raw,fused,history,scores,pick):
    rank = raw.index(pick)+1
    a,b = scores[pick]
    return [np.log(history.index(pick)+1),np.log(rank),np.log(fused.index(pick)+1),
            (a+b)/2,abs(a-b),(a+b)/2-scores[fused[0]].mean(),int(rank<=10)]


def prepare(d,arm,ranks,records):
    rows,known,original,flash = setup(d,"reasoning")
    n = len(rows)
    rng = np.random.default_rng(20261213+TASKS.index(d))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    archive = read(DEST/f"{d}.json")["abbreviated"]
    source = read((TARGET if arm=="short" else PARA)/f"{d}.json")
    sim = np.asarray(source["similarities"])
    choices = match(sim,hist,.06)
    nearest = match(sim,hist,0)
    if arm=="short":
        assert np.array_equal(original,choices)
    if arm=="lexical":
        archive = source
        votes = read(PARA/"lexical.json")
        flash = []
        for r,p in zip(rows,archive["top20"],strict=True):
            v = votes[r["key"]]["value"]
            assert type(v) is int and 0<=v<=20
            flash.append(p[v-1] if v else None)
    history = archive["top20"]
    assert [r["key"] for r in rows]==[d+":"+s for s in archive["keys"]]
    methods = dict(fixed=(choices,flash),nearest=(nearest,flash),
                   first=(choices,[p[0] for p in history]),soft=(choices,flash))
    if arm!="lexical":
        mini = policies(history,read(LOCAL/f"{d}.json")["logits"])["top20_0"]
        methods["mini"] = (choices,mini)
    if arm=="short":
        prefix = read(PREFIX/f"{d}.json")
        methods["prefix"] = (prefix_lookup(prefix["prefix_ids"],hist),flash)
    changes = {k:np.zeros(known.shape) for k in methods}
    changes["baseline"] = np.zeros(known.shape)
    base = np.empty(n)
    events = []
    for i,r in enumerate(rows):
        raw,fused = ranks[r["key"]]
        scores = group_scores(raw,records[r["key"]])
        base[i] = ndcg(fused,r["gold"])
        top = raw[:10]
        for name,(matches,selected) in methods.items():
            for j in np.unique(matches[:,i]):
                if j<0 or selected[j] not in top:
                    continue
                doc = selected[j]
                order = fuse(fused,[doc]) if name=="soft" else promote(fused,doc)
                changes[name][matches[:,i]==j,i] = ndcg(order,r["gold"])-base[i]
        for j in np.unique(choices[:,i]):
            if j<0 or flash[j] not in raw or flash[j]==fused[0]:
                continue
            pick = flash[j]
            times = np.flatnonzero(choices[:,i]==j)
            best = sim[i,j]
            second = np.partition(sim[i,hist[times]],-2,axis=1)[:,-2]
            assert np.all(best-second>=.06)
            x = features(raw,fused,history[j],scores,pick)
            gain = ndcg(promote(fused,pick),r["gold"])-base[i]
            for t,runner in zip(times,second):
                events.append((t,i,best,best-runner,*x,gain,int(pick in r["gold"])))
    a = np.asarray(events).reshape(-1,len(FEATURES)+4)
    t,i = a[:,:2].T.astype(int)
    counts = known.sum(1)
    w = .5/len(known)/np.where(known[t,i],counts[t],n-counts[t])
    return dict(X=a[:,2:-2],gain=a[:,-2],listed=a[:,-1],weights=w,
                t=t,i=i,known=known,changes=changes,base=base)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))


def design(x,model):
    return np.column_stack([np.ones(len(x)),(x-model["center"])/model["scale"]])


def fit(tasks):
    assert set(tasks)==set(TRAIN)
    x,y,z,w = [np.concatenate([tasks[d][k] for d in TRAIN])
               for k in ("X","gain","listed","weights")]
    w /= w.sum()
    center = w@x
    scale = np.sqrt(w@((x-center)**2))
    model = dict(center=center,scale=np.where(scale>1e-10,scale,1),prevalence=w@z)
    a = design(x,model)
    penalty = .1*np.diag([0]+[1]*x.shape[1])
    aw = a.T*w
    model["ridge"] = np.linalg.solve(aw@a+penalty,aw@y)
    beta = np.zeros(a.shape[1])
    for _ in range(30):
        p = sigmoid(a@beta)
        h = (aw*(p*(1-p)))@a+penalty
        step = np.linalg.solve(h,aw@(p-z)+penalty@beta)
        beta -= step
        if np.max(np.abs(step))<1e-10:
            break
    model["logistic"] = beta
    return model


def evaluate(task,model,rate=.5):
    a = design(task["X"],model)
    take = a@model["ridge"]>0
    fixed = task["X"][:,-1]>0
    gain = task["gain"]
    known = task["known"]
    def project(values):
        out = np.zeros(known.shape)
        out[task["t"],task["i"]] = values
        return out
    columns = dict(task["changes"])
    np.testing.assert_allclose(project(gain*fixed),columns["fixed"])
    for name,mask in (("adaptive",take),("fixed",fixed)):
        columns[name] = project(gain*mask)
        for label,flag in (("acted",mask),("hurt",mask&(gain<0)),("helped",mask&(gain>0))):
            columns[name+"_"+label] = project(100*flag)
    for name,mask in (("top10",fixed),("below10",~fixed)):
        columns[name+"_gain"] = project(mask*gain)
        columns[name+"_coverage"] = project(100*mask)
    p = sigmoid(a@model["logistic"])
    z = task["listed"]
    for name,val in dict(brier=(p-z)**2,constant=(model["prevalence"]-z)**2,
                         predicted=p,observed=z,eligible=np.ones(len(p))).items():
        columns[name] = project(val)
    columns["score"] = np.broadcast_to(task["base"],known.shape)
    return {k:contributions(v,known,rate) for k,v in columns.items()}


def contrast(by,a,b):
    delta = [v[a]-v[b] for v in by.values()]
    return dict(change=np.mean([x.mean() for x in delta]),ci=paired(delta))


def summarize(by,detail=False):
    means = {k:np.mean([v[k].mean() for v in by.values()]) for k in next(iter(by.values()))}
    policies_ = [k for k in ("baseline","fixed","adaptive","first","nearest","soft","prefix","mini")
                 if k in means]
    result = dict(scores={k:means["score"]+means[k] for k in policies_},
                  adaptive_vs_fixed=contrast(by,"adaptive","fixed"),
                  fixed_vs_baseline=contrast(by,"fixed","baseline"),
                  adaptive_vs_baseline=contrast(by,"adaptive","baseline"),
                  actions={k:v for k,v in means.items() if "_" in k})
    if detail:
        # Diagnostic only. Within each task, thin fixed promotions uniformly
        # to the shared intervention rate. No gold labels determine the rate.
        matched = {}
        for d,v in by.items():
            rates = {k:v[k+"_acted"].mean() for k in ("fixed","adaptive")}
            shared = min(rates.values())
            matched[d] = {k+s:v[k+s]*(shared/rates[k] if rates[k] else 0)
                          for k in rates for s in ("","_hurt","_acted")}
        result["equal_rate"] = dict(
            acted=np.mean([v["fixed_acted"].mean() for v in matched.values()]),
            gain=contrast(matched,"adaptive","fixed"),
            harm=contrast(matched,"adaptive_hurt","fixed_hurt"))
        result["harm_change"] = contrast(by,"adaptive_hurt","fixed_hurt")
        result["fixed_vs"] = {k:contrast(by,"fixed",k) for k in policies_[3:]}
        result["reliability"] = {k:means[k]/means["eligible"]
            for k in ("brier","constant","predicted","observed")}
        result["by_task"] = {d:{k:v[k].mean() for k in ("score","fixed","adaptive",
            "fixed_hurt","adaptive_hurt","top10_gain","below10_gain")} for d,v in by.items()}
        result["families"] = {}
        for name,ds in [("stack_exchange",TEST[:4]),("coding",TEST[4:6]),("math",TEST[6:])]:
            sub = {d:by[d] for d in ds}
            result["families"][name] = {k:contrast(sub,k,"baseline") for k in ("adaptive","fixed")}
    return result


def run():
    ranks = rankings()
    records = read(ROOT/"results/diver-v1/group-records.json")["records"]
    for folder in ("bypass-validation","group9"):
        records.update(read(ROOT/"results"/folder/"record.json")["records"])
    train = {d:prepare(d,"short",ranks,records) for d in TRAIN}
    model = fit(train)
    out = dict(features=list(FEATURES),model={k:v.tolist() for k,v in model.items()})
    for arm in ("short","key_only","lexical"):
        tasks = {d:prepare(d,arm,ranks,records) for d in TEST}
        by = {d:evaluate(t,model) for d,t in tasks.items()}
        out[arm] = summarize(by,True)
        out[arm]["actionable_issues"] = sum(len(set(t["i"])) for t in tasks.values())
        if arm=="short":
            ref = read(ROOT/"results/group9/summary.json")["confirmation"]["rates"]["50"]["means"]
            for k,refkey in (("baseline","fusion"),("fixed","current_top10")):
                assert abs(out[arm]["scores"][k]-ref[refkey])<1e-7
            out["recurrence"] = {str(rate):summarize({d:evaluate(t,model,rate/100)
                for d,t in tasks.items()}) for rate in (0,10,25,75,100)}
    out["training_actionable_issues"] = sum(len(set(t["i"])) for t in train.values())
    return rounded(out)


if __name__=="__main__":
    result = run()
    if "--check" in sys.argv:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)
    print(result["short"]["scores"],result["short"]["adaptive_vs_fixed"])

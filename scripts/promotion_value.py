"""Predict downstream gains from moving a previous Flash choice. Offline only."""
import argparse
from paired12 import ROOT, DEST, TARGET, TASKS, read, save, np, match, ndcg, contributions, fuse
from score_flash_full import PILOT, OUT as FLASH, choices_by_key, indices
from feedback_precision import sample
from librarian.evaluation import paired

OUT = ROOT/"results/promotion-v1"
FEATURES = ["cosine","margin","log_rank","reciprocal_rank","outside_ten",
            "history_rank","history_first","first_in_history","overlap_ten","overlap_hundred"]


def training_keys(keys,held):
    return [k for k in keys if k!=held and not
            (held.startswith("theoremqa_") and k.startswith("theoremqa_"))]


def events(domain,votes,exclude,fusion):
    data = read(TARGET/f"{domain}.json")
    arc = read(DEST/f"{domain}.json")
    keys = [r["key"] for r in data["rows"]]
    assert keys==arc["original"]["keys"]==arc["abbreviated"]["keys"]
    pilot = set(indices(domain,keys))
    ids = [i for i in range(len(keys)) if not exclude or i not in pilot]
    rows = [data["rows"][i] for i in ids]
    past = [arc["abbreviated"]["top20"][i] for i in ids]
    ranks = [votes[domain+":"+keys[i]] for i in ids]
    n = len(ids)
    rng = np.random.default_rng(20261213+TASKS.index(domain))
    hist = np.array([rng.permutation(n)[:n//2] for _ in range(100)])
    known = (hist[:,:,None]==np.arange(n)).any(axis=1)
    sim = np.asarray(data["similarities"])[np.ix_(ids,ids)]
    choices = match(sim,hist,.03)
    margins = np.diff(np.sort(sim[:,hist],axis=2)[:,:,-2:],axis=2)[:,:,0].T
    x = np.zeros((*known.shape,len(FEATURES)))
    y = np.zeros((*known.shape,3))
    base = np.zeros(n)
    for i,r in enumerate(rows):
        pool = r["pool"]
        if fusion:
            pool = fuse(pool,arc["original"]["top20"][ids[i]])
        base[i] = ndcg(pool,r["gold"])
        for j in np.unique(choices[:,i]):
            if j<0 or ranks[j]==0:
                continue
            h = past[j]
            doc = h[ranks[j]-1]
            if doc not in pool[1:]:
                continue
            rank = pool.index(doc)+1
            mask = choices[:,i]==j
            x[mask,i] = [sim[i,j],0,np.log(rank),1/rank,rank>10,ranks[j],ranks[j]==1,
                         pool[0] in h,len(set(pool[:10])&set(h)),len(set(pool)&set(h))]
            x[mask,i,1] = margins[mask,i]
            tail = [v for v in pool if v!=doc]
            for pos in (0,1):
                order = tail[:pos]+[doc]+tail[pos:]
                y[mask,i,pos] = ndcg(order,r["gold"])-base[i]
            y[mask,i,2] = doc in r["gold"]
    return x,y,known,base


def predict(records,held):
    train = [records[k][:2] for k in training_keys(records,held)]
    x = np.concatenate([a[a[:,:,3]>0] for a,_ in train])
    y = np.concatenate([b[a[:,:,3]>0] for a,b in train])
    center,scale = x.mean(0),x.std(0)
    scale[scale<1e-8] = 1
    z = (x-center)/scale
    intercept = y.mean(0)
    beta = np.linalg.solve(z.T@z/100+10*np.eye(z.shape[1]),z.T@(y-intercept)/100)
    return (records[held][0]-center)/scale@beta+intercept


def actions(x,pred):
    eligible = x[:,:,3]>0
    first,second,rel = pred.transpose(2,0,1)
    gate = eligible&(first>0)
    count = gate.sum(axis=1,keepdims=True)
    prob = count/np.maximum(1,eligible.sum(axis=1,keepdims=True))
    order = np.argsort(np.where(eligible,-rel,np.inf),axis=1,kind="stable")
    relevance = np.argsort(order,axis=1)<count
    assert not (relevance&~eligible).any()
    # Values in [0,1] indicate probability of promotion to first. Two means second.
    return dict(flash=eligible,positive=gate,random=eligible*prob,relevance=relevance,
                strict=eligible&(x[:,:,1]>=.06),deep=eligible&(x[:,:,4]>0),
                protect=2*eligible,adaptive=np.where(eligible&(second>0)&(second>first),2,gate))


def measure(record,pred):
    x,y,known,base = record
    def vec(v):
        return contributions(v,known,.5)
    result = {}
    for name,a in actions(x,pred).items():
        delta = np.where(a==2,y[:,:,1],a*y[:,:,0])
        changed = np.where(a==2,x[:,:,3]<.5,a)
        result[name] = np.stack([vec(delta),contributions(delta,known,1.),
                                 contributions(delta,known,0.),vec(changed)*100,
                                 contributions(changed,known,0.)*100])
    return vec(base),result


def run():
    votes = choices_by_key(read(PILOT/"votes.json"))
    votes.update(choices_by_key(read(FLASH/"votes.json")))
    assert len(votes)==1384
    reference = read(FLASH/"summary.json")
    report = {}
    for split in ("full","remaining"):
        report[split] = {}
        for ranking in ("base","fusion"):
            records = {d:events(d,votes,split=="remaining",ranking=="fusion") for d in TASKS}
            stats = [measure(records[d],predict(records,d)) for d in TASKS]
            keys = list(stats[0][1])
            samples = sample([np.stack([s[k][0] for k in keys]) for _,s in stats])
            baseline = np.mean([b.mean() for b,_ in stats])
            out = dict(baseline=baseline)
            for i,k in enumerate(keys):
                means = np.stack([s[k].mean(axis=1) for _,s in stats])
                gain,repeat,new,changed,unfamiliar_changes = means.mean(axis=0)
                row = dict(score=baseline+gain,gain=gain,recurring=repeat,unfamiliar=new,
                           unfamiliar_changed_pct=unfamiliar_changes,
                           changed_pct=changed,ci=np.percentile(samples[i],[2.5,97.5]).tolist(),
                           tasks=dict(zip(TASKS,means[:,0])))
                # Seven comparisons against the original policy per ranking and split.
                tail = 2.5/(len(keys)-1)
                row["vs_flash_adjusted"] = np.percentile(samples[i]-samples[0],[tail,100-tail]).tolist()
                row["adjusted_ci"] = np.percentile(samples[i],[tail,100-tail]).tolist()
                if k in ("flash","positive","strict","adaptive"):
                    row["task_ci"] = paired([means[:,0]])
                    row["unfamiliar_ci"] = paired([s[k][2] for _,s in stats])
                    row["recurring_ci"] = paired([s[k][1] for _,s in stats])
                    row["leave_one_out"] = ((means[:,0].sum()-means[:,0])/(len(means)-1)).tolist()
                for ref in ("flash","random","relevance","strict"):
                    row["vs_"+ref] = dict(gap=np.mean([s[k][0].mean()-s[ref][0].mean() for _,s in stats]),
                        ci=np.percentile(samples[i]-samples[keys.index(ref)],[2.5,97.5]).tolist())
                out[k] = row
            for field in ("score","recurring","unfamiliar","changed_pct"):
                np.testing.assert_allclose(out["flash"][field],reference[split][ranking][field],atol=1e-10,rtol=0)
            report[split][ranking] = out
            print(split,ranking,round(baseline,3),flush=True)
            for k in keys:
                r = out[k]
                print(k,*[round(v,3) for v in (r["score"],r["recurring"],r["unfamiliar"],
                      r["changed_pct"],*r["vs_flash"]["ci"])],flush=True)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    report = run()
    if args.check:
        assert read(OUT/"summary.json")==report
    else:
        save(OUT/"summary.json",report)

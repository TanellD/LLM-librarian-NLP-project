"""Paired replay of accumulated evidence. Offline, using only frozen arrays."""
import argparse
import json
import sqlite3

from pipeline import (ROOT, TASKS, TARGET, DEST, setup, read, save, metrics, np, paired)
from librarian.memory import promote

OUT = ROOT/"results/experience-v1"
RUN = ROOT/"runs/experience-v1"
STEPS = (0,1,2,3,4,5,10)
RATES = (0,.1,.25,.5,.75,1.)
SEEDS = 20
METRICS = ("ndcg","hit2","mrr10","recall10","recall100","changed","bypass","outside","false_bypass")
SIM = {"oracle":(1.,1.,0.),"p33":(.33,1.,0.),**{f"p{p}{suffix}":(p/100,c,rho)
       for p in (60,80,95) for suffix,c,rho in (("",1.,0.),("-shared",1.,.75),("-half",.5,0.))}}


def metric(pool,gold):
    hits = [j+1 for j,x in enumerate(pool) if x in gold]
    return [metrics(pool,gold)[0],100.*bool(hits and hits[0]<=2),
            100./hits[0] if hits and hits[0]<=10 else 0.,
            100.*sum(j<=10 for j in hits)/max(1,len(gold)),100.*len(hits)/max(1,len(gold))]


def reviews(listed,p,c,rho,seed):
    """Rank 0 means abstain. Use common random draws for paired scenarios."""
    rng = np.random.default_rng(seed)
    covered = listed.any(1)
    good = (listed.argmax(1)+1)*covered
    bad = np.argsort(listed,axis=1,kind="stable")[:,:3]+1
    counts = np.minimum(3,(~listed).sum(1))
    # If no negatives exist, p<1 cannot be simulated at fixed coverage.
    assert counts.min()>0
    shape = (SEEDS,len(good),10)
    draw,rank,repeat = rng.random((3,*shape))
    wrong = bad[np.arange(len(good))[None,:,None],(rank*counts[:,None]).astype(int)]
    votes = np.where(draw<c*p*covered[:,None],good[:,None],
                     np.where(draw>=1-c*covered.mean()*(1-p),wrong,0))
    return np.where(repeat<rho,votes[:,:,:1],votes)


def aggregate(votes):
    counts = (votes[...,None]==np.arange(1,21)).sum(-2)
    support = counts.max(-1)
    plurality = np.where(support>0,counts.argmax(-1)+1,0)
    strong = (support>=2)&(2*support>counts.sum(-1))
    return plurality,np.where(strong,plurality,0)


def apply(method,base,raw,history,doc,blocked):
    if method=="cache":
        return list(dict.fromkeys([x for x in history if x not in blocked]+raw))[:100]
    if doc is None or doc in blocked:
        return base
    if method=="promote":
        return promote(base,doc)
    pool = raw if method=="route" else base
    return [doc]+[x for x in pool if x!=doc][:99]


def events(known,choices):
    # Each observation has mass 1 / (#histories * size of its stratum).
    den = np.stack([known.sum(1),(~known).sum(1)],1)
    assert den.min()>0
    for i,col in enumerate(choices.T):
        for j in np.unique(col):
            mask = col==j
            w = ((np.stack([known[:,i],~known[:,i]],1)*mask[:,None])/den).mean(0)
            yield i,int(j),w


class Dataset:
    def __init__(self,db):
        self.db = sqlite3.connect(db)
        self.db.executescript("""
        DROP VIEW IF EXISTS dataset;
        DROP TABLE IF EXISTS rankings;
        DROP TABLE IF EXISTS snapshots;
        DROP TABLE IF EXISTS histories;
        DROP TABLE IF EXISTS questions;
        DROP TABLE IF EXISTS votes;
        CREATE TABLE questions(q TEXT PRIMARY KEY, question TEXT, historical TEXT);
        CREATE TABLE rankings(id INTEGER PRIMARY KEY, docs TEXT);
        CREATE TABLE histories(arm TEXT, q TEXT, history INTEGER, recurring INTEGER, source TEXT);
        CREATE TABLE snapshots(arm TEXT,q TEXT,source TEXT,scenario TEXT,reviews INTEGER,
            method TEXT,ranking INTEGER,selected INTEGER,bypass INTEGER);
        CREATE TABLE votes(arm TEXT,q TEXT,scenario TEXT,decisions TEXT);
        CREATE VIEW dataset AS SELECT h.arm,h.q,t.question,h.history,h.recurring,h.source,
            s.scenario,s.reviews,s.method,r.docs,s.selected,s.bypass
            FROM histories h JOIN questions t ON t.q=h.q
            JOIN snapshots s ON s.arm=h.arm AND s.q=h.q AND s.source=h.source
            JOIN rankings r ON r.id=s.ranking;
        """)
        self.ids = {}
        self.contexts = set()
        self.pools = set()
        self.pairs = set()

    def inputs(self,d,arm,rows,known,choices):
        if arm=="reasoning":
            from paired12 import CACHE, sha
            from score_bright12 import abbreviate
            import pyarrow.parquet as pq
            p = CACHE/f"{d}-examples.parquet"
            assert sha(p)==read(TARGET/f"{d}.json")["hashes"][p.name]
            qs = pq.read_table(p,columns=["id","query"]).to_pylist()
            self.db.executemany("INSERT INTO questions VALUES(?,?,?)",
                [(d+":"+q["id"],q["query"],abbreviate(q["query"])) for q in qs])
        self.db.executemany("INSERT INTO histories VALUES(?,?,?,?,?)",
            ((arm,r["key"],h,int(known[h,i]),rows[j]["key"] if j>=0 else "")
             for i,r in enumerate(rows) for h,j in enumerate(choices[:,i])))

    def snapshot(self,arm,rows,edges,scenario,k,method,selected,orders):
        records = []
        for e,(i,j,_) in enumerate(edges):
            rank = int(selected[j]) if j>=0 else 0
            pool,doc,skip = orders[e,rank]
            key = rows[i]["key"]
            item = (key,tuple(pool))
            if item not in self.ids:
                self.ids[item] = len(self.ids)+1
                self.db.execute("INSERT INTO rankings VALUES(?,?)",(len(self.ids),json.dumps(pool)))
                self.contexts.add((key,*pool[:2]))
                self.pools.add((key,tuple(sorted(pool))))
                self.pairs.update((key,x) for x in pool)
            records.append((arm,key,rows[j]["key"] if j>=0 else "",scenario,k,method,
                            self.ids[item],doc,int(skip)))
        self.db.executemany("INSERT INTO snapshots VALUES(?,?,?,?,?,?,?,?,?)",records)

    def finish(self):
        self.db.executescript("""
        CREATE INDEX snapshots_key ON snapshots(arm,q,source,scenario,reviews,method);
        CREATE INDEX histories_key ON histories(arm,q,source);
        """)
        self.db.commit()
        self.db.close()
        print("Distinct ordered lists, sets, document pairs and contexts",
              len(self.ids),len(self.pools),len(self.pairs),len(self.contexts))


def evaluate(d,arm,db=None):
    rows,known,choices,flash = setup(d,arm)
    raw = setup(d,"original")[0] if arm=="group" else rows
    earlier = read(DEST/f"{d}.json")["abbreviated"]
    lookup = {d+":"+k:h for k,h in zip(earlier["keys"],earlier["top20"],strict=True)}
    hist = [lookup[r["key"]] for r in rows]
    blocked = read(OUT/"exclusions.json")
    if arm=="group":
        assert d in TASKS[:3]
    listed = np.array([[x in r["gold"] for x in h] for h,r in zip(hist,rows,strict=True)])
    edges = list(events(known,choices))
    n = len(rows)
    src = np.array([j for _,j,_ in edges])
    dst = np.array([i for i,_,_ in edges])
    weight = np.array([w for _,_,w in edges])
    np.testing.assert_allclose(weight.sum(0),1.)
    if db:
        db.inputs(d,arm,rows,known,choices)
    truth = np.column_stack([np.zeros(n,bool),listed])
    one = np.array([h.index(x)+1 if x is not None else 0 for h,x in zip(hist,flash,strict=True)])
    assert truth.shape==(n,21)
    simulated = {name:reviews(listed,*spec,20261215+TASKS.index(d)) for name,spec in SIM.items()}
    if db:
        for label,bank in dict(**simulated,flash=one[None,:,None]).items():
            db.db.executemany("INSERT INTO votes VALUES(?,?,?,?)",
                [(arm,r["key"],label,json.dumps([h[v-1] if v else None for v in vs]))
                 for r,h,vs in zip(rows,hist,bank[0],strict=True)])
    base = np.array([metric(r["pool"],r["gold"])+[0]*4 for r in rows])
    result = {}
    vectors = {}
    cached = {}
    def tables(method):
        if method in cached:
            return cached[method]
        mat = np.zeros((len(edges),21,len(METRICS)))
        orders = {}
        for e,(i,j,_) in enumerate(edges):
            r = rows[i]
            b = r["pool"]
            denied = blocked.get(r["key"],[])
            for rank in range(21 if j>=0 and method not in ("cache","base") else 1):
                doc = hist[j][rank-1] if rank else None
                use = doc is not None and doc not in denied
                skip = j>=0 and (method=="cache" or (method=="route" and use))
                new = apply(method,b,raw[i]["pool"],hist[j],doc,denied) if j>=0 else b
                assert len(new)==len(set(new))==100 and set(denied).isdisjoint(new)
                vals = metric(new,r["gold"]) if new!=b else base[i,:5].tolist()
                mat[e,rank] = vals+[100*(new!=b),100*skip,100*bool(set(new)-set(b)),100*(skip and i!=j)]
                if db:
                    orders[e,rank] = (new,doc,skip)
        cached[method] = mat,orders
        return mat,orders

    def emit(label,k,method,sel):
        mat,orders = tables(method)
        if db:
            db.snapshot(arm,rows,edges,label,k,method,sel[0],orders)
        chosen = np.where(src>=0,sel[:,src],0)
        values = mat[np.arange(len(edges)),chosen]
        avg = values.mean(0)
        cond = weight.T@avg
        micro = cond.mean(0)
        summary = dict(zip(METRICS,micro,strict=True))
        summary.update(recurring=cond[0,0],unfamiliar=cond[1,0],
                       seed_sd=float((values[:,:,0]@weight.mean(1)).std()))
        ident = f"{label}/{k}/{method}"
        result[ident] = summary
        v = np.zeros(n)
        np.add.at(v,dst,n*weight.mean(1)*(avg[:,0]-base[dst,0]))
        vectors[ident] = v

    zero = np.zeros((1,n),int)
    emit("static",0,"base",zero)
    emit("static",0,"cache",zero)
    if arm=="reasoning":
        # Actual second opinion for 120 sources. Others keep their first vote.
        pro = {v["key"]:v["choice"] for v in read(ROOT/"results/pro-diver-pilot/votes.json")["votes"]}
        assert len(pro)==120
        confirm = np.array([x if pro.get(r["key"],x)==x else 0 for x,r in zip(one,rows,strict=True)])
        emit("pilot-confirm",2,"inject",confirm[None,:])
        if db:
            db.db.executemany("INSERT INTO votes VALUES(?,?,?,?)",
                [(arm,r["key"],"pilot-confirm",json.dumps([x]+([h[pro[r["key"]]-1] if pro[r["key"]] else None]
                 if r["key"] in pro else []))) for r,h,x in zip(rows,hist,flash,strict=True)])
    feedback = {}
    for label,bank in dict(**simulated,flash=one[None,:,None]).items():
        for k in (STEPS[1:] if label!="flash" else (1,)):
            votes = bank[:,:,:k]
            win,strong = aggregate(votes)
            accepted = int(np.count_nonzero(votes))
            correct = int(truth[np.arange(n)[:,None],votes].sum())
            feedback[f"{label}/{k}"] = dict(total=votes.size,accepted=accepted,correct=correct,
                confirmed=int(np.count_nonzero(strong)),confirmed_correct=int(truth[np.arange(n),strong].sum()))
            emit(label,k,"promote",win)
            emit(label,k,"inject",win)
            if label!="flash":
                emit(label,k,"majority",strong)
            emit(label,k,"route",strong if label!="flash" else win)
    return result,vectors,feedback


def summarize(data):
    stats,vecs,feedback = zip(*data.values())
    avg = {}
    baseline = "static/0/base"
    for key in stats[0]:
        row = {m:float(np.mean([s[key][m] for s in stats])) for m in stats[0][key]}
        gain = np.mean([v[key].mean() for v in vecs])
        row["gain"] = gain
        np.testing.assert_allclose(gain,row["ndcg"]-np.mean([s[baseline]["ndcg"] for s in stats]),atol=1e-9)
        row["rates"] = [r*row["recurring"]+(1-r)*row["unfamiliar"] for r in RATES]
        if key=="pilot-confirm/2/inject":
            row["vs_flash_ci"] = paired([v[key]-v["flash/1/inject"] for v in vecs])
        if key in ("static/0/cache","flash/1/promote","flash/1/inject","flash/1/route","pilot-confirm/2/inject") or (
                key.split("/")[0] in ("p80","p80-shared","oracle") and key.split("/")[1] in ("5","10")
                and key.split("/")[2] in ("route","inject")):
            row["ci"] = paired([v[key] for v in vecs])
        avg[key] = row
    counts = {k:{m:sum(s[k][m] for s in feedback) for m in feedback[0][k]} for k in feedback[0]}
    return dict(results=avg,feedback=counts,tasks={d:{k:v["ndcg"] for k,v in values[0].items()}
                                                 for d,values in data.items()})


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return list(map(rounded,x))
    return round(float(x),8) if isinstance(x,float) else x


def run(materialize=False):
    db = None
    if materialize:
        RUN.mkdir(exist_ok=True,parents=True)
        db = Dataset(RUN/"snapshots.sqlite")
    report = {}
    for arm,ds in (("reasoning",TASKS),("group",TASKS[:3])):
        data = {}
        for d in ds:
            data[d] = evaluate(d,arm,db)
            print(arm,d,flush=True)
        report[arm] = summarize(data)
    if db:
        db.finish()
    np.testing.assert_allclose(report["reasoning"]["results"]["flash/1/promote"]["ndcg"],
                               read(ROOT/"results/pipeline-v1/summary.json")["reasoning"]["all"]["ndcg10"]["score"])
    return rounded(report)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialize",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run(args.materialize)
    if args.check:
        assert result==read(OUT/"summary.json")
    else:
        save(OUT/"summary.json",result)

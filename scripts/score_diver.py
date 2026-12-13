"""Validate DIVER rankings and transplant them into the frozen recurring replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from librarian.dataset import DOMAINS, load
from librarian.evaluation import contributions, ndcg, paired
from librarian.feedback import majority, review
from librarian.memory import match
from librarian.routing import measure, summarize
from librarian.study import replay

CACHED = ROOT/"runs/diver/retriever"
OUTPUT = ROOT/"results/diver-v1"
SOURCE = ROOT/"datasets/recurring-bright"
REV = "3984377d297f4c3bcf5d625ea7b48feea7f58c57"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(path, x):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes((json.dumps(x, indent=2, allow_nan=False)+"\n").encode())


def export():
    directory = ROOT/"data/bright-study"
    hashes = {row["path"]:row["sha256"] for row in read(directory/"download-manifest.json")["files"]}
    replay_data = read(SOURCE/"replay.json")
    output = {}
    for d in DOMAINS:
        meta = read(CACHED/(d+".json"))
        file = CACHED/(d+".npz")
        assert hashlib.sha256(file.read_bytes()).hexdigest() == meta["sha256"]
        assert meta["revision"] == REV and meta["dataset"] == read(SOURCE/"workload.json")["revision"]
        for kind in ("documents", "examples"):
            assert meta[kind] == hashes[f"{kind}/{d}-00000-of-00001.parquet"]
        data = np.load(file, allow_pickle=False)
        docs = read(directory/d/"documents.json")
        ids = {doc["id"]:i for i,doc in enumerate(docs)}
        assert len(ids) == len(docs) == meta["rows"]
        questions = read(directory/d/"development.json") + read(directory/d/"evaluation.json")
        pos = {key:i for i,key in enumerate(data["keys"].tolist())}
        assert len(pos) == len(questions) == meta["queries"]
        scores = data["scores"]
        assert scores.shape == data["order"].shape == (len(questions),100)
        assert np.isfinite(scores).all() and np.max(np.abs(scores)) <= 1.0001
        assert (np.diff(scores,axis=1)<=0).all()
        full, rows, hits = [], {}, {}
        dev = {r["key"]:r for r in replay_data[d]["queries"]}
        for q in questions:
            key = d+":"+q["id"]
            pool = data["order"][pos[q["id"]]].astype(int).tolist()
            assert len(set(pool))==100 and min(pool)>=0 and max(pool)<len(docs)
            assert set(q["excluded_ids"]).isdisjoint(docs[x]["id"] for x in pool)
            listed = [docs[x]["id"] for x in pool]
            full.append(ndcg(listed,q["gold_ids"]))
            gold = set(q["gold_ids"])
            hits[key] = [len(gold), [i for i,x in enumerate(listed[:10],1) if x in gold]]
            if key in dev:
                assert {ids[x] for x in q["gold_ids"] if x in ids} == {
                    i for i in dev[key]["positive"] if i < len(docs)}
                rows[key] = pool
        assert rows.keys() == dev.keys()
        output[d] = dict(meta=meta,full_mean=np.mean(full), hits=hits, rankings=rows)
        print(d,"full mean",np.mean(full),"development",np.mean(full[:len(dev)]))
    save(OUTPUT/"rankings.json",output)


def static_scores(source):
    means = {}
    for d in DOMAINS:
        block = source[d]
        assert len(block["hits"]) == block["meta"]["queries"]
        scores = []
        for count, ranks in block["hits"].values():
            assert len(set(ranks)) == len(ranks) <= count
            assert all(1 <= r <= 10 for r in ranks)
            ideal = sum(1/np.log2(r+1) for r in range(1,min(10,count)+1))
            scores.append(100*sum(1/np.log2(r+1) for r in ranks)/ideal if ideal else 0.)
        means[d] = np.mean(scores)
        np.testing.assert_allclose(means[d],block["full_mean"],atol=1e-8,rtol=0)
    return np.mean(list(means.values()))


def evaluate(rankings):
    data = load(SOURCE)
    policies = {
        "majority":majority,
        "resolved":lambda r:r["resolved"],
        "three_checks":lambda r:next((x for x,_ in review(r)[0]),None),
        "unchecked":lambda r:r["generated"][0],
    }
    results = {}
    for name,select in policies.items():
        stats, differences, raw, local, routes = {}, [], [], [], []
        for d,(block,hist,known) in data.items():
            old = block["queries"]
            choices = match(block["similarities"],hist,.03)
            new = [dict(row,nvidia=rankings[d][row["key"]]) for row in old]
            selected = [select(r) for r in old]
            events = [[(x,1.)] if x is not None else [] for x in selected]
            base, after = replay(dict(queries=new),choices,events)
            old_base, old_after = replay(block,choices,events)
            baseline = contributions(base,known,.5).mean()
            effect = contributions(after-base,known,.5)
            nv = contributions(old_after-old_base,known,.5)
            raw.append(baseline)
            local.append(effect)
            differences.append(effect-nv)
            eligible = sum(x in r["nvidia"] for x,r in zip(selected,new))
            stats[d] = dict(base=baseline, gain=effect.mean(), nv_gain=nv.mean(),
                            eligible=eligible, score=baseline+effect.mean())
            routes.append(measure(dict(queries=new),choices,known,selected,10))
        gain = np.mean([e.mean() for e in local])
        result = dict(base=np.mean(raw),gain=gain,score=np.mean(raw)+gain,
                      ci=paired(local),difference_vs_nv_gain=np.mean([e.mean() for e in differences]),
                      difference_ci=paired(differences),domains=stats,route=summarize(routes))
        results[name] = result
    return results


def bypass(rankings, ranked, tokens):
    """Route before reranking. Only the paired evaluator sees GroupRank and qrels."""
    effects = {"keep": [], "promote": [], "random": [], "keep_vs_random": [], "always_skip": []}
    total = avoided = skips = 0.
    data = load(SOURCE)
    for d,(block,hist,known) in data.items():
        choices = match(block["similarities"],hist,.03)
        rows = block["queries"]
        probes = [dict(r, ranking=rankings[d][r["key"]]) for r in rows]
        route = measure(dict(queries=probes),choices,known,[majority(r) for r in rows],10)
        agent = np.array([ndcg(ranked[d][r["key"]],r["positive"]) for r in rows])
        raw = np.array([ndcg(r["ranking"],r["positive"]) for r in probes])
        # Compare to a random bypass with the same fixed rate within each domain.
        rate = sum(x["skip"] for x in route)
        effects["always_skip"].append(contributions(raw-agent,known,.5))
        random_delta = rate*effects["always_skip"][-1]
        effects["random"].append(random_delta)
        for policy, field in (("keep","unchanged"),("promote","local")):
            delta = [x[field]-x["skip"]*a for x,a in zip(route,agent)]
            effects[policy].append(len(rows)*np.array(delta))
        effects["keep_vs_random"].append(effects["keep"][-1]-random_delta)
        for x in route:
            count = tokens[x["key"]]
            total += count*x["weight"]
            avoided += count*x["skip"]
            skips += x["skip"]
    result = dict(requests_pct=100*skips/len(data),tokens_pct=100*avoided/total)
    for policy, groups in effects.items():
        result[policy] = dict(gain=np.mean([g.mean() for g in groups]),ci=paired(groups))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    if args.export:
        export()
    source = read(OUTPUT/"rankings.json")
    rankings = {d:source[d]["rankings"] for d in DOMAINS}
    scores = evaluate(rankings)
    report = dict(static_macro=static_scores(source), recurring=scores)
    for key,r in scores.items():
        print(key, np.round([r["base"],r["score"],r["gain"],*r["ci"],
                            r["difference_vs_nv_gain"],*r["difference_ci"]],3))
    group_file = OUTPUT/"group-order.json"
    if group_file.exists() or args.check:
        orders = read(group_file)
        ranked = {}
        for d, rows in rankings.items():
            ranked[d] = {}
            for key, pool in rows.items():
                assert sorted(orders[key]) == list(range(100))
                ranked[d][key] = [pool[j] for j in orders[key]]
        report["grouprank"] = evaluate(ranked)
        report["bypass"] = bypass(rankings,ranked,read(OUTPUT/"group-stats.json")["tokens"])
        print("GroupRank bypass",report["bypass"])
        for key,r in report["grouprank"].items():
            print("GroupRank", key, np.round([r["base"],r["score"],r["gain"],*r["ci"]],3))
    if args.check:
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:
                    compare(a[k],b[k])
            elif a is None:
                assert b is None
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
        compare(report, read(OUTPUT/"summary.json"))
    else:
        save(OUTPUT/"summary.json",report)


if __name__=="__main__":
    main()

"""Paired reranker token and ranking effects at 50% simulated recurrence."""
import numpy as np
import sys
from para_score import rankings, domain, OUT as PARAPHRASES
from librarian.evaluation import paired
from pipeline import ROOT, TASKS, read, save, setup, contributions, ndcg
from librarian.memory import promote
from bypass_validate import prepare


def rows_for(d, ranks, records, subset=False):
    if subset:
        rows,known,choices,flash = prepare(d,{k:p[0] for k,p in ranks.items()})
    else:
        rows,known,choices,flash = setup(d,"reasoning")
    names = ("tokens","avoided","calls","quality","better","worse","hit1","hit2",
             "baseline","base_hit1","base_hit2","avoided3","calls3","quality3",
             "quality10","pure_skip","route3_hit1","route3_hit2","route10_hit1","route10_hit2",
             "input","output","input_saved","output_saved","input_saved3","output_saved3")
    cells = {k:np.zeros(known.shape) for k in names}
    for i,row in enumerate(rows):
        key,gold = row["key"],row["gold"]
        raw,fused = ranks[key]
        tok = records[key]["prompt"]+records[key]["generated"]
        base = ndcg(fused,gold)
        for j in np.unique(choices[:,i]):
            pick = flash[j] if j>=0 else None
            skip = pick in raw[:10]
            skip3 = pick in raw[:3]
            after = promote(fused,pick) if skip else fused
            delta = ndcg(after,gold)-base
            cheap,full = promote(raw,pick),promote(fused,pick)
            bypassed = ndcg(cheap,gold)-base
            fallback = ndcg(full,gold)-base
            hits = [100*bool(set(fused[:k])&set(gold)) for k in (1,2)]
            changes = [100*bool(set(after[:k])&set(gold))-hits[k-1] for k in (1,2)]
            values = (tok,tok*skip,100*skip,delta,100*(delta>0),100*(delta<0),
                      *changes,base,*hits,tok*skip3,100*skip3,
                      bypassed if skip3 else fallback,bypassed if skip else fallback,
                      bypassed if skip else 0.,
                      *(100*bool(set(order[:k])&set(gold))-hits[k-1]
                        for order in (cheap if skip3 else full,cheap if skip else full)
                        for k in (1,2)),
                      *(int(active)*records[key][kind] for active in (True,skip,skip3)
                        for kind in ("prompt","generated")))
            for k,v in zip(names,values,strict=True):
                cells[k][choices[:,i]==j,i] = v
    return {k:contributions(v,known,.5) for k,v in cells.items()}


def bootstrap(tasks):
    rng = np.random.default_rng(20261213)
    draws = 10000
    keys = list(tasks[0])
    agg = np.zeros((draws+1,len(keys)))
    for t in tasks:
        matrix = np.column_stack([t[k] for k in keys])
        agg[0] += matrix.mean(0)
        for i in range(0,draws,250):
            ids = rng.integers(0,len(matrix),(250,len(matrix)))
            agg[1+i:1+i+250] += matrix[ids].mean(1)
    stats = dict(zip(keys,(agg/len(tasks)).T))
    for suffix in ("","3"):
        stats["token_pct"+suffix] = 100*stats["avoided"+suffix]/stats["tokens"]
    return {k:np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],6).tolist()
            for k,v in stats.items()}


def estimate(stats):
    # OpenRouter /api/v1/models, 2026-12-16. USD per million uncached tokens.
    # Reprice recorded volumes only. No DIVER endpoint was listed.
    rates = {"qwen/qwen3.5-9b":[.085,.125],"deepseek/deepseek-v4.1-flash":[.05,.48]}
    flash = rates["deepseek/deepseek-v4.1-flash"]
    answers = read(ROOT/"results/experience-v1/generated-contexts.json")
    n = len(answers["scores"])
    assert n==137
    gen = [answers["usage"][k]/n for k in ("input","output")]
    votes = [r for p in ("flash-diver-pilot","flash-diver-full")
             for r in read(ROOT/f"results/{p}/votes.json")["votes"]]
    assert len({v["key"] for v in votes})==len(votes)==1384
    rev = [float(np.mean([np.mean([v[k] for v in votes if v["key"].startswith(d+":")])
                          for d in TASKS])) for k in ("input","output")]
    def dollars(tokens,price):
        return sum(x*y for x,y in zip(tokens,price,strict=True))/1000
    review = dollars(rev,flash)*.5
    answer = dollars(gen,flash)
    def volumes(suffix):
        return [stats[k+suffix][0] for k in ("input","output")]
    assert abs(sum(volumes(""))-stats["tokens"][0])<.00001
    assert abs(sum(volumes("_saved"))-stats["avoided"][0])<.00001
    scenarios = {}
    for model,price in rates.items():
        rank = dollars(volumes(""),price)
        base = rank+answer
        outcome = dict(rerank=rank,answer=answer,baseline=base,
                       ranking_pct=100*rank/base,
                       output_pct_of_rank=100*volumes("")[1]*price[1]/1000/rank,
                       review=review)
        for name,extra in (("top10",""),("top3","3")):
            avoided = dollars(volumes("_saved"+extra),price)
            outcome[name] = dict(avoided=avoided,rank_pct_saved=100*avoided/rank,
                                 net_saved=avoided-review,total=base-avoided+review,
                                 net_pct=100*(avoided-review)/base)
        scenarios[model] = outcome
    return dict(date="2026-12-16",usd_per_million=rates,answer_tokens=gen,
                review_tokens=rev,per_1000_requests=scenarios)


def direct_contrasts(ranks, tasks):
    """Exploratory paired comparisons on the same twelve tasks and histories."""
    votes = read(PARAPHRASES / "lexical.json")
    differences = {"cached_minus_fresh": [], "short_minus_cached": [],
                   "bypass_minus_selective": []}
    for d, task in zip(TASKS, tasks, strict=True):
        cached = domain(d, "key_only", ranks, {})["50"]
        fresh = domain(d, "lexical", ranks, votes)["50"]
        np.testing.assert_allclose(task["baseline"], cached["base"])
        np.testing.assert_allclose(cached["base"], fresh["base"])
        differences["cached_minus_fresh"].append(cached["gated"] - fresh["gated"])
        differences["short_minus_cached"].append(
            task["baseline"] + task["quality"] - cached["gated"])
        differences["bypass_minus_selective"].append(task["quality10"] - task["quality"])
    return {name: dict(change=round(float(np.mean([v.mean() for v in vectors])), 6),
                       ci=np.round(paired(vectors), 6).tolist())
            for name, vectors in differences.items()}


if __name__=="__main__":
    ranks = rankings()
    records = read(ROOT/"results/diver-v1/group-records.json")["records"]
    for folder in ("bypass-validation","group9"):
        records.update(read(ROOT/"results"/folder/"record.json")["records"])
    tasks = [rows_for(d,ranks,records) for d in TASKS]
    results = dict(all12=bootstrap(tasks),nine=bootstrap(tasks[3:]),
                   earlier230=bootstrap([rows_for(d,ranks,records,True) for d in TASKS[:3]]))
    results["cost_scenarios"] = estimate(results["all12"])
    results["exploratory_contrasts"] = direct_contrasts(ranks, tasks)
    path = ROOT/"results/group9/practical-effects.json"
    if "--check" in sys.argv:
        assert results==read(path)
    else:
        save(path,results)
    print(results["cost_scenarios"])

"""Repeated decisions on a single issue with either persistent or independent corruption."""
from index_memory import Index,DEST,SOURCE,load,read,save,feedback,np,paired,contributions,argparse


def consensus(a,b,c):
    if a==b or a==c:
        return a
    return b if b==c else None


def run():
    results = {}
    work = load(SOURCE)
    for model in ("e5","bge"):
        parts = {}
        counts = {}
        for d,(block,hist,known) in work.items():
            rows = block["queries"]
            idx = Index(read(DEST/f"{model}-{d}.json"),rows)
            deltas = {}
            for seed,h in enumerate(hist):
                a,b,c = [feedback(rows,"p75",123456+seed+1000*round_id) for round_id in range(3)]
                automatic = feedback(rows,"automatic",seed)
                # Placebo permutes accepted decisions only within this history.
                shuffled = automatic.copy()
                idxs = [j for j in h if automatic[j] is not None]
                for j,k in zip(idxs,np.roll(idxs,1)):
                    shuffled[j] = automatic[k]
                policies = dict(single=a,persistent=[consensus(x,x,x) for x in a],
                                independent=[consensus(*triple) for triple in zip(a,b,c)],
                                automatic=automatic,shuffled=shuffled)
                for name,selected in policies.items():
                    delta = idx.apply(h,selected,"mean",None)[0]-idx.base[0]
                    deltas.setdefault(name,[]).append(delta)
                    cnt = counts.setdefault(name,[0,0,0])
                    cnt[0] += len(h)
                    for j in h:
                        if selected[j] is not None:
                            cnt[1] += 1
                            cnt[2] += int(selected[j] in rows[j]["positive"])
            for name,changes in deltas.items():
                parts.setdefault(name,[]).append(contributions(np.asarray(changes),known,.5))
        report = {}
        for name,values in parts.items():
            total,writes,correct = counts[name]
            report[name] = dict(gain=np.mean([v.mean() for v in values]),ci=paired(values),
                                coverage=writes/total,precision=correct/writes)
        for name,a,b in (("independent_vs_single","independent","single"),
                         ("automatic_vs_shuffled","automatic","shuffled")):
            diff = [x-y for x,y in zip(parts[a],parts[b])]
            report[name] = dict(gain=np.mean([x.mean() for x in diff]),ci=paired(diff))
        results[model] = report
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = run()
    print(result)
    if parser.parse_args().check:
        assert result==read(DEST/"repeats.json")
    else:
        save(DEST/"repeats.json",result)

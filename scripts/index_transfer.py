"""Use earlier title-only decisions on previously reserved questions."""
from index_memory import Index, DEST, ROOT, read,save, match,np,paired,contributions,argparse
from librarian.dataset import DOMAINS,histories


def run():
    result = {}
    for track in ("full","body"):
        tasks,parts = {},{}
        for d in DOMAINS:
            info = read(DEST/f"transfer-{d}.json")
            r = info[track]
            rows = [dict(key=k,positive=p) for k,p in zip(info["keys"],info["positives"],strict=True)]
            idx = Index(dict(**info,**r),rows)
            hist = histories(rows,d)
            known = (hist[:,:,None]==np.arange(len(rows))).any(axis=1)
            choices = match(r["match"],hist,.03)
            baseline = contributions(idx.base[0],known,.5).mean()
            tasks[d] = dict(base=baseline,recall=contributions(idx.base[1],known,.5).mean())
            for method in ("mean","multi","matched","restricted"):
                changes = np.array([idx.apply(h,info["selected"],method,c)-idx.base for h,c in zip(hist,choices)])
                gain = contributions(changes[:,0],known,.5)
                rec = contributions(changes[:,1],known,.5)
                parts.setdefault(method,[]).append(gain)
                parts.setdefault(method+"_recall",[]).append(rec)
                tasks[d][method] = dict(score=baseline+gain.mean(),recurring_gain=contributions(changes[:,0],known,1.).mean(),
                                        new_gain=contributions(changes[:,0],known,0.).mean(),recall_gain=rec.mean())
        macro = {k:np.mean([t[k] for t in tasks.values()]) for k in ("base","recall")}
        for method in ("mean","multi","matched","restricted"):
            item = {k:np.mean([t[method][k] for t in tasks.values()]) for k in tasks[d][method]}
            item.update(gain=item["score"]-macro["base"],ci=paired(parts[method]),recall_ci=paired(parts[method+"_recall"]))
            diff = [a-b for a,b in zip(parts[method],parts["matched"])]
            item.update(vs_matched=np.mean([x.mean() for x in diff]),vs_matched_ci=paired(diff))
            macro[method] = item
        result[track] = dict(macro=macro,tasks=tasks)
        print(track,macro,flush=True)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = run()
    if args.check:
        assert read(DEST/"transfer.json")==result
    else:
        save(DEST/"transfer.json",result)

"""Compare the original order with the mean single shuffled assessment."""
from experience_actual import load_votes, indices
from experience import OUT, TASKS, DEST, read, setup, paired, np, save, rounded
from pipeline import ndcg, promote


def run():
    bank = load_votes()
    all_effects = []
    positions = np.zeros((10,21),int)
    correct = np.zeros(10,int)
    for t,d in enumerate(TASKS):
        rows,known,choices,_ = setup(d,"reasoning")
        a = read(DEST/f"{d}.json")["abbreviated"]
        ids = indices(d,a["keys"])
        selected = {}
        for index,j in enumerate(ids):
            docs = a["top20"][j]
            picks = bank[rows[j]["key"]]
            selected[j] = [docs[v-1] if v else None for v in picks]
            for k,v in enumerate(picks):
                perm = np.random.default_rng([20261215,k+1,10*t+index]).permutation(20)+1 if k else np.arange(1,21)
                pos = perm.tolist().index(v)+1 if v else 0
                positions[k,pos] += 1
                correct[k] += int(selected[j][k] in rows[j]["gold"])
        effects = []
        for i in ids:
            pool,gold = rows[i]["pool"],rows[i]["gold"]
            delta = np.zeros(10)
            for j in ids:
                mask = choices[:,i]==j
                if mask.any():
                    v = np.array([ndcg(promote(pool,x),gold)-ndcg(pool,gold) for x in selected[j]])
                    cond = known[:,i]
                    delta += .5*(mask[cond].mean()+mask[~cond].mean())*v
            effects.append(delta)
        all_effects.append(effects)
    a = np.array(all_effects)
    diff = a[:,:,1:].mean(2)-a[:,:,0]
    np.testing.assert_allclose(a[:,:,0].mean(),read(OUT/"actual.json")["results"]["1/promote"]["gain"],atol=1e-7)
    return rounded(dict(single_gains=a.mean((0,1)).tolist(),difference=diff.mean(),ci=paired(diff),
                    displayed_positions=positions.tolist(),listed=correct.tolist()))


if __name__=="__main__":
    import sys
    data = run()
    if "--check" in sys.argv:
        assert data==read(OUT/"order.json")
    else:
        save(OUT/"order.json",data)
    print(data["single_gains"],data["difference"],data["ci"],data["listed"])

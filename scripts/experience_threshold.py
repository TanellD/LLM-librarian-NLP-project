"""Exploratory precision grid. Retain every query and the fixed history assignments."""
from experience import (OUT,TASKS,STEPS,setup,read,save,DEST,np,events,reviews,aggregate,apply,rounded)
from pipeline import ndcg

GRID = (0,10,20,30,33,40,50,60,70,80,90,95,100)


def sensitivity():
    blocked = read(OUT/"exclusions.json")
    result = np.zeros((len(TASKS),len(GRID),len(STEPS)-1,2))
    for t,d in enumerate(TASKS):
        rows,known,choices,_ = setup(d,"reasoning")
        earlier = read(DEST/f"{d}.json")["abbreviated"]["top20"]
        listed = np.array([[x in r["gold"] for x in h] for h,r in zip(earlier,rows,strict=True)])
        # Linearity permits precomputing each historical passage's effect over every matched probe.
        gains = np.zeros((len(rows),21,2))
        for i,j,w in events(known,choices):
            if j<0:
                continue
            r = rows[i]
            base = ndcg(r["pool"],r["gold"])
            for rank,x in enumerate(earlier[j],1):
                order = apply("inject",r["pool"],None,None,x,blocked.get(r["key"],[]))
                gains[j,rank] += w*(ndcg(order,r["gold"])-base)
        for pi,p in enumerate(GRID):
            bank = reviews(listed,p/100,1.,0.,20261215+t)
            for ki,k in enumerate(STEPS[1:]):
                top,major = aggregate(bank[:,:,:k])
                result[t,pi,ki] = gains[np.arange(len(rows)),top if k==1 else major].sum(1).mean(0)
    data = result.mean(0)
    ref = read(OUT/"summary.json")["reasoning"]["results"]
    output = {}
    for i,p in enumerate(GRID):
        for ii,k in enumerate(STEPS[1:]):
            rec,new = data[i,ii]
            gain = (rec+new)/2
            if p in (33,60,80,95):
                method = "inject" if k==1 else "majority"
                np.testing.assert_allclose(gain,ref[f"p{p}/{k}/{method}"]["gain"],atol=1e-7)
            output[f"{p}/{k}"] = dict(gain=gain,recurring=rec,unfamiliar=new,
                minimum_recurrence=0. if new>=0 else -new/(rec-new) if rec>=0 else None)
    return rounded(output)


if __name__=="__main__":
    import sys
    result = sensitivity()
    if "--check" in sys.argv:
        assert result==read(OUT/"thresholds.json")
    else:
        save(OUT/"thresholds.json",result)
    for k in STEPS[1:]:
        print(k,[(p,round(result[f"{p}/{k}"]["gain"],3)) for p in GRID if p<=40])

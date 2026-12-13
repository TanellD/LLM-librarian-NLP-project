"""Exploratory title transfer. Use reciprocal ranks to choose one shared outsider."""
from score_sequence import TRACKS,ROOT,DOMAINS,load_domain,read,save

OUT = ROOT/"results/outside-v1"


def shortlist(rec,pool,full):
    blocked = set(rec["excluded"])|set(pool)
    current = {x:i for i,x in enumerate(full,1) if x not in blocked}
    first = next(iter(current),None)
    score = {}
    for method in ("dense","sparse"):
        for i,x in enumerate(rec[method],1):
            if x in current:
                score[x] = score.get(x,1/(60+current[x]))+1/(60+i)
    winner = max(score,key=lambda x:(score[x],-current[x]),default=None)
    return winner,first


def infer(d,tok,model):
    from sequence_search import lexical
    folder = ROOT/"data/bright-study"/d
    docs = read(folder/"documents.json")
    questions = {d+":"+r["id"]:r["query"].strip() for r in read(folder/"evaluation.json")}
    records = read(OUT/(d+".json"))
    current = lexical(list(questions.values()),docs,[records[k]["excluded"] for k in questions],100)
    full = dict(zip(questions,current))
    rows,choices,_,mini = load_domain(d,"evaluation")
    result = {}
    pairs = []
    for i,r in enumerate(rows):
        k = r["key"]
        result[k] = dict(full=full[k],scores={})
        have = set(mini[i])|set(map(int,records[k]["scores"]))
        needed = set()
        for j in set(choices[:,i])-{-1}:
            prior = dict(records[rows[j]["key"]],excluded=records[k]["excluded"])
            for name in TRACKS["evaluation"]:
                chosen,first = shortlist(prior,r[name],full[k])
                if chosen is not None:
                    needed.update([chosen,first])
        for x in sorted(needed-have):
            pairs.append((k,x,questions[k],docs[x]["content"]))
    pairs.sort(key=lambda p:len(p[2])+len(p[3]))
    for start in range(0,len(pairs),8):
        batch = pairs[start:start+8]
        tokens = tok([(q,p) for _,_,q,p in batch],max_length=512,truncation=True,
                     padding=True,return_tensors="pt")
        for (k,x,_,_),v in zip(batch,model(**tokens).logits.flatten().tolist()):
            result[k]["scores"][x] = v
    save(OUT/f"agreement-{d}.json",result)
    print(d,len(pairs),flush=True)


if __name__=="__main__":
    import reserved_inference as worker
    worker.torch.set_num_threads(4)
    tok = worker.AutoTokenizer.from_pretrained(worker.MINI,local_files_only=True)
    model = worker.AutoModelForSequenceClassification.from_pretrained(worker.MINI,local_files_only=True).eval()
    with worker.torch.inference_mode():
        for d in DOMAINS:
            infer(d,tok,model)

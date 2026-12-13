"""Score eligible historical and current-query BM25 alternatives outside the top 100."""
from sequence_search import engine, lexical, top
from score_sequence import ROOT, DOMAINS, TRACKS, load_domain, read, save
import numpy as np

OUT = ROOT/"results/outside-v1"


@engine.torch.inference_mode()
def infer(domain):
    path = ROOT/"data/bright-study"/domain
    docs = read(path/"documents.json")
    index = {doc["id"]:i for i,doc in enumerate(docs)}
    assert list(index)==read(ROOT/"data/bright-encoding/ids.json")[domain+"-documents"]
    previous = read(ROOT/"datasets/recurring-bright/workload.json")["earlier_requests"]
    questions = {domain+":"+q["id"]:q for split in TRACKS for q in read(path/(split+".json"))}
    full = [q["query"].strip() for q in questions.values()]
    historical = [previous[k] if k in previous else q.split("\n",1)[0] for k,q in zip(questions,full)]
    excluded = [[index[x] for x in q["excluded_ids"] if x in index] for q in questions.values()]
    bm = lexical(full+historical,docs,excluded+excluded,106)
    db = np.load(ROOT/f"artifacts/bright-vectors/e5-{domain}-documents.npy",mmap_mode="r")
    dense = top(engine.encode(historical,192)@db.T,excluded,100)
    result = {k:dict(excluded=excluded[i],dense=dense[i],sparse=bm[i+len(full)][:100],
                     current={},scores={}) for i,k in enumerate(questions)}
    current = dict(zip(questions,bm[:len(full)]))
    pairs = []
    for split,names in TRACKS.items():
        rows,choices,_,mini = load_domain(domain,split)
        for i,r in enumerate(rows):
            key = r["key"]
            rec = result[key]
            matched = sorted(set(choices[:,i])-{-1})
            blocked = set(rec["excluded"])
            candidates = set()
            for j in matched:
                candidates.update(rows[j]["mixed"])
            candidates -= blocked
            for name in names:
                pool = set(r[name])
                assert pool.isdisjoint(blocked)
                count = max((len(set(rows[j]["mixed"])-blocked-pool) for j in matched),default=0)
                control = [x for x in current[key] if x not in pool][:count]
                assert len(control)==count and blocked.isdisjoint(control)
                rec["current"][name] = control
                candidates.update(control)
            for doc in sorted(candidates.difference(mini[i])):
                pairs.append((key,doc,questions[key]["query"].strip(),docs[doc]["content"]))
    pairs.sort(key=lambda p:len(p[2])+len(p[3]))
    print(domain,len(pairs),"new pairs",flush=True)
    save(ROOT/f"runs/outside-v1/{domain}.json",result)
    for start in range(0,len(pairs),8):
        batch = pairs[start:start+8]
        tokens = tok([(q,p) for _,_,q,p in batch],max_length=512,truncation=True,
                     padding=True,return_tensors="pt")
        for (k,x,_,_),y in zip(batch,model(**tokens).logits.flatten().tolist()):
            assert np.isfinite(y)
            result[k]["scores"][x] = y
    save(OUT/(domain+".json"),result)
    print(domain,"done",flush=True)


if __name__=="__main__":
    engine.torch.set_num_threads(4)
    engine.tokenizer = engine.AutoTokenizer.from_pretrained(engine.E5,local_files_only=True)
    engine.encoder = engine.AutoModel.from_pretrained(engine.E5,local_files_only=True).eval()
    tok = engine.AutoTokenizer.from_pretrained(engine.MINI,local_files_only=True)
    model = engine.AutoModelForSequenceClassification.from_pretrained(engine.MINI,local_files_only=True).eval()
    for d in DOMAINS:
        infer(d)

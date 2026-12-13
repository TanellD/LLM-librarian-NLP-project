"""Score only additional full-question pairs for the six-candidate replay."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from reserved_inference import MINI
from score_sequence import ROOT, OUT, TRACKS, DOMAINS, load_domain, read, save


@torch.inference_mode()
def infer(d,split):
    rows,choices,_,mini = load_domain(d,split,False)
    folder = ROOT/"data/bright-study"/d
    questions = {d+":"+r["id"]:r["query"].strip() for r in read(folder/(split+".json"))}
    docs = read(folder/"documents.json")
    pairs = []
    output = {r["key"]:{} for r in rows}
    for i,r in enumerate(rows):
        candidates = set()
        for j in set(choices[:,i])-{-1}:
            candidates.update(rows[j]["mixed"]+rows[j]["single"])
        needed = set()
        for name in TRACKS[split]:
            pool = r[name]
            needed.update(candidates.intersection(pool))
            needed.update(pool[:7])
        for x in sorted(needed.difference(mini[i])):
            pairs.append((r["key"],x,questions[r["key"]],docs[x]["content"]))
    pairs.sort(key=lambda p:len(p[2])+len(p[3]))
    for start in range(0,len(pairs),8):
        batch = pairs[start:start+8]
        tokens = tokenizer([(q,p) for _,_,q,p in batch],max_length=512,truncation=True,
                           padding=True,return_tensors="pt")
        for (k,x,_,_),y in zip(batch,model(**tokens).logits.flatten().tolist()):
            assert np.isfinite(y)
            output[k][x] = y
    save(OUT/f"{split}-{d}.json",output)
    print(split,d,len(pairs),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MINI,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MINI,local_files_only=True).eval()
    for split in TRACKS:
        for d in DOMAINS:
            infer(d,split)

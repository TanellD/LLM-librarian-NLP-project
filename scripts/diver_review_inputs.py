"""Score archived historical DIVER lists locally, without reading relevance labels."""
from time import monotonic
from paired12 import ROOT, DEST, CACHE, TASKS, read, save, sha, np, abbreviate
import pyarrow.parquet as pq
import reserved_inference as e

OUT = ROOT/"results/diver-review-v1"


def build(d,model,tokenizer,model_hash):
    start = monotonic()
    path = OUT/f"{d}.json"
    archive = DEST/f"{d}.json"
    digest = sha(archive)
    if path.exists():
        old = read(path)
        assert old["archive"]==digest and old["weights"]==model_hash
        return
    record = read(archive)["abbreviated"]
    examples,documents = [CACHE/f"{d}-{k}.parquet" for k in ("examples","documents")]
    assert sha(examples)==record["meta"]["examples"]
    assert sha(documents)==record["meta"]["documents"]
    questions = pq.read_table(examples,columns=["id","query"]).to_pylist()
    assert record["keys"]==[r["id"] for r in questions]
    docs = pq.read_table(documents,columns=["content"])["content"]
    pairs = [(abbreviate(r["query"]),docs[j].as_py()) for r,p in
             zip(questions,record["top20"],strict=True) for j in p]
    tokens = tokenizer(pairs,max_length=512,truncation=True,padding=False)
    order = sorted(range(len(pairs)),key=lambda j:len(tokens["input_ids"][j]))
    scores = np.zeros(len(order))
    with e.torch.inference_mode():
        for i in range(0,len(order),12):
            ids = order[i:i+12]
            x = tokenizer.pad([{k:v[j] for k,v in tokens.items()} for j in ids],
                              padding=True,return_tensors="pt")
            scores[ids] = model(**x).logits.flatten().tolist()
            if i%600==0:
                print(d,i,len(order),round(monotonic()-start,1),flush=True)
    assert np.isfinite(scores).all()
    save(path,dict(archive=digest,weights=model_hash,logits=scores.reshape(len(questions),20).tolist()))
    print(d,"saved",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    e.torch.set_num_threads(5)
    tok = e.AutoTokenizer.from_pretrained(e.MINI,local_files_only=True)
    net = e.AutoModelForSequenceClassification.from_pretrained(e.MINI,local_files_only=True).eval()
    digest = sha(e.MINI/"model.safetensors")
    for domain in TASKS:
        build(domain,net,tok,digest)

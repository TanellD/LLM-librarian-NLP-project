"""Title-only BM25 and dense search. Uses local study caches, no relevance fields."""
import re
from collections import Counter
import numpy as np
import reserved_inference as engine
from reserved_inference import ROOT, DOMAINS, read
from score_diver import save


def lexical(titles,docs,excluded,depth=6):
    def words(text):
        return re.findall(r"\w+",text.lower())
    vocab = {w for title in titles for w in words(title)}
    postings = {w:[] for w in vocab}
    sizes = np.empty(len(docs))
    for i,doc in enumerate(docs):
        tokens = words(doc["content"])
        sizes[i] = len(tokens)
        for w,c in Counter(t for t in tokens if t in vocab).items():
            postings[w].append((i,c))
    norm = 1.2*(.25+.75*sizes/sizes.mean())
    weights = {}
    for w,records in postings.items():
        if records:
            idx,tf = np.array(records).T
            weights[w] = idx,np.log((len(docs)+1)/(len(idx)+.5))*tf*2.2/(tf+norm[idx])
    matrix = np.zeros((len(titles),len(docs)))
    for row,title in zip(matrix,titles):
        for word in dict.fromkeys(words(title)):
            if word in weights:
                idx,vals = weights[word]
                row[idx] += vals
    return top(matrix,excluded,depth)


def top(matrix,excluded,depth=6):
    for v,indices in zip(matrix,excluded):
        v[indices] = -np.inf
    return np.argsort(-matrix,axis=1,kind="stable")[:,:depth].tolist()


if __name__=="__main__":
    engine.torch.set_num_threads(4)
    engine.tokenizer = engine.AutoTokenizer.from_pretrained(engine.E5,local_files_only=True)
    engine.encoder = engine.AutoModel.from_pretrained(engine.E5,local_files_only=True).eval()
    result = {}
    for d in DOMAINS:
        folder = ROOT/"data/bright-study"/d
        docs = read(folder/"documents.json")
        index = {r["id"]:i for i,r in enumerate(docs)}
        queries = read(folder/"evaluation.json")
        titles = [r["query"].strip().split("\n",1)[0] for r in queries]
        excluded = [[index[x] for x in q["excluded_ids"] if x in index] for q in queries]
        vectors = engine.encode(titles,192)
        db = np.load(ROOT/f"artifacts/bright-vectors/e5-{d}-documents.npy",mmap_mode="r")
        dense = top(vectors@db.T,excluded)
        previous = np.load(engine.CACHE/(d+".npz"),allow_pickle=False)
        assert [v[:3] for v in dense] == previous["candidates"].tolist()
        sparse = lexical(titles,docs,excluded)
        for q,a,b in zip(queries,dense,sparse):
            result[d+":"+q["id"]] = [a,b]
        print(d,len(result),flush=True)
    save(ROOT/"results/sequence-v1/search.json",result)

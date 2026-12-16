"""Fetch pinned BEIR CQADupStack files, keeping text outside version control."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

DOMAINS = ("android","gis","mathematica","programmers","tex","unix","webmasters","wordpress")
HELD_OUT = ("english", "gaming", "physics", "stats")
DATA = Path(__file__).resolve().parents[1]/"data/cqa"
CORPUS = "e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c"
LABELS = "13595a9f221256a9a21e91c8b0fed3563382b6a7"


def fetch(job):
    import requests
    d,kind = job
    base = "https://huggingface.co/datasets/BeIR/cqadupstack"
    if kind=="test":
        url = f"{base}-qrels/resolve/{LABELS}/{d}/test.tsv"
        path = DATA/d/"test.tsv"
    else:
        url = f"{base}/resolve/{CORPUS}/{d}/{kind}/{kind}-00000-of-00001.parquet"
        path = DATA/d/f"{kind}.parquet"
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        r = requests.get(url,timeout=100)
        if not r.ok:
            raise RuntimeError((d,kind,r.status_code))
        assert kind=="test" or r.content[:4]==r.content[-4:]==b"PAR1"
        path.write_bytes(r.content)
    print(d,kind,path.stat().st_size,flush=True)


if __name__=="__main__":
    kinds = ("test","queries") if "--metadata" in sys.argv else ("test","queries","corpus")
    forums = HELD_OUT if "--holdout" in sys.argv else DOMAINS
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch,[(d,k) for d in forums for k in kinds]))

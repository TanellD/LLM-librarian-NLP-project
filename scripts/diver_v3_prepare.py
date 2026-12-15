"""Extract only prompt text from pinned DIVER source files. Pack a credential-free worker."""
import ast
import base64
import json
from pathlib import Path
import zlib
from diver_group import prompt_strings
from diver_v3_worker import pilot
from pipeline import TARGET, read

root = Path(__file__).resolve().parents[1]
up = root/"runs/diver"
dest = root/"runs/diver-v3"


def prepare():
    system,group = prompt_strings((up/"rerank_groupwise.py").read_bytes())
    point = next(ast.literal_eval(x.value) for x in ast.parse((up/"prompts.py").read_bytes()).body
                 if isinstance(x,ast.Assign) and x.targets[0].id=="bright_general")
    source = (dest/"source/QExpand/prompts.py").read_bytes()
    prompts = dict(system=system,group=group,point=point)
    for item in ast.walk(ast.parse(source)):
        if isinstance(item,ast.Dict):
            for k,v in zip(item.keys,item.values,strict=True):
                text = "".join(x.value if isinstance(x,ast.Constant) else "{"+x.value.id+"}" for x in v.values)
                prompts["expand1" if k.value.endswith("_0") else "expand2"] = text
    assert len(prompts)==5
    group.format(QUERY="q",PASSAGES="p",TOPK=20)
    point.format("q","p")
    files = {"prompts.json":json.dumps(prompts)}
    for name in ["diver_v3_worker.py","diver_encode.py"]:
        files[name] = (root/"scripts"/name).read_text(encoding="utf8")
        compile(files[name],name,"exec")
    files["run.sh"] = """set -eu
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=90 OMP_NUM_THREADS=6
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python3 -m pip install -q pyarrow gensim==4.4.0 PyStemmer
python3 -u diver_v3_worker.py download >fetch.log 2>&1 &
for stage in initial expand1 second expand2 hybrid point group
do
    if [ ! -f "$stage-elapsed.json" ]; then
        echo "starting $stage" $(date -u)
        python3 -u diver_v3_worker.py $stage
    fi
done
echo COMPLETE
"""
    (dest/"bundle.txt").write_text(base64.b64encode(zlib.compress(json.dumps(files).encode())).decode())
    print(pilot([r["key"] for r in read(TARGET/"biology.json")["rows"]]))


if __name__=="__main__":
    prepare()

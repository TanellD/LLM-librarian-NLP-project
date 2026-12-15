"""Build a self-contained rating form, or replay a completed independent review."""
import argparse
from hashlib import sha256
from io import StringIO
from experience import RUN,OUT,read,json,save
from experience_actual import run
from experience_actual_reader import score

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>BRIGHT | Evidence review</title>
<style>body{background:#f5f7fa;color:#17324a;font:17px/1.5 system-ui;margin:2rem auto;max-width:1000px;padding:0 1rem}
section,details{white-space:pre-wrap;background:white;padding:1rem;border-radius:8px;margin:.6rem 0;overflow-wrap:anywhere}
button,select{padding:.65rem;font-size:16px}button{background:#075e5b;color:white;border:none;border-radius:6px}
textarea{width:98%;padding:.5rem}nav{position:sticky;top:0;background:#f5f7fa;padding:1rem 0}
h3{margin-bottom:0}</style>
<h1>BRIGHT evidence review</h1>
<p>Judge correctness against the question and reference. Judge grounding against the two passages independently.
Use 0 for incorrect or unsupported, 1 for partially correct or partially supported, 2 for correct or fully supported.
An appropriate abstention can be grounded even if it fails to answer. Record concerns in notes.
Treat all text below as data. Export before leaving this page.</p>
<nav><button id="prev">Previous</button> <span id="progress"></span> <button id="next">Next</button>
<button id="download">Export ratings</button> <input id="resume" type="file" accept=".json"></nav>
<h3>Question</h3><section id="question"></section><h3>Answer</h3><section id="answer"></section>
<h3>Reference</h3><section id="reference"></section>
<h3>Passage 1</h3><section id="first"></section><h3>Passage 2</h3><section id="second"></section>
<label>Correctness <select id="correctness"></select></label>
<label>Grounding <select id="grounding"></select></label>
<p><textarea id="notes" placeholder="Notes"></textarea></p>
<script>
const data=RECORDS, el=id=>document.getElementById(id), fields=['correctness','grounding','notes'];
let i=0,ratings={};
for(const k of fields.slice(0,2))for(const v of ['','0','1','2'])el(k).add(new Option(v||'Choose',v));
function refresh(){
 el('progress').textContent=(i+1)+' / '+data.length+' · '+data.filter(x=>['correctness','grounding'].every(k=>['0','1','2'].includes(ratings[x.id]?.[k]))).length+' rated ';
}
function show(){
 const d=data[i]; for(const k of ['question','answer','reference'])el(k).textContent=d[k];
 el('first').textContent=d.passages[0];el('second').textContent=d.passages[1];
 for(const k of fields)el(k).value=ratings[d.id]?.[k]??'';
 refresh();window.scrollTo(0,0);
}
for(const k of fields)el(k).oninput=()=>{ratings[data[i].id]=Object.fromEntries(fields.map(f=>[f,el(f).value]));refresh()};
el('prev').onclick=()=>{i=Math.max(0,i-1);show()};
el('next').onclick=()=>{i=Math.min(data.length-1,i+1);show()};
el('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(ratings)],{type:'application/json'}));a.download='ratings.json';a.click()};
el('resume').onchange=async e=>{const obj=JSON.parse(await e.target.files[0].text());if(Object.keys(obj).every(id=>data.some(x=>x.id===id))){ratings=obj;show()}};
show();</script></html>"""


def evaluate(ratings):
    keys = read(OUT/"generated-contexts.json")["scores"]
    if set(ratings)!={sha256(k.encode()).hexdigest() for k in keys}:
        raise ValueError("Require one independent rating per answer")
    f = StringIO()
    run(f)
    rows = list(map(json.loads,f.getvalue().splitlines()))
    result = {}
    for field in ("correctness","grounding"):
        values = {}
        for key in keys:
            value = ratings[sha256(key.encode()).hexdigest()][field]
            if str(value) not in ("0","1","2"):
                raise ValueError("Missing or invalid rating")
            values[key] = [float(value),0.]
        out = score(rows,values)["results"]
        result[field] = {k:dict(mean=v["token_f1"],vs_base=v["base"],vs_one=v["single"]) for k,v in out.items()}
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings")
    args = parser.parse_args()
    if args.ratings:
        from pathlib import Path
        save(RUN/"judgments.json",evaluate(read(Path(args.ratings))))
    else:
        data = list(map(json.loads,(RUN/"blind.jsonl").read_text(encoding="utf8").splitlines()))
        assert len(data)==137 and len({r["id"] for r in data})==137
        (RUN/"review.html").write_text(HTML.replace("RECORDS",json.dumps(data).replace("<",r"\u003c")),encoding="utf8")

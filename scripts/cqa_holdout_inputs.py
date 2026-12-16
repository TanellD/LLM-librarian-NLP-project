"""Optional CPU inference for the four untouched forums, using only local data."""
import argparse
import time
from pathlib import Path

import cqa_memory_inputs as keys
import cqa_tokens_inputs as rerank
from cqa_download import HELD_OUT
from cqa_memory_inputs import e


def wait_for_base(file, seconds):
    deadline = time.monotonic() + seconds
    while not (file.is_file() and file.read_bytes().endswith(b"}\n")):
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"Run scripts/cqa_inputs.py --holdout to prepare {file}")
        time.sleep(10)


def build(root, wait_seconds):
    e.torch.set_num_threads(4)
    e.torch.manual_seed(rerank.study.mem.SEED)
    e.tokenizer = e.AutoTokenizer.from_pretrained(e.E5, local_files_only=True)
    e.encoder = e.AutoModel.from_pretrained(e.E5, local_files_only=True).eval()
    mini = e.AutoTokenizer.from_pretrained(e.MINI, local_files_only=True)
    verifier = e.AutoModelForSequenceClassification.from_pretrained(e.MINI, local_files_only=True).eval()
    tokenizer = e.AutoTokenizer.from_pretrained(keys.FLAN, local_files_only=True)
    flan = keys.AutoModelForSeq2SeqLM.from_pretrained(keys.FLAN, local_files_only=True).eval()
    meta = {key: {p.name: e.sha(p) for p in folder.iterdir()
                  if p.is_file() and p.suffix in (".safetensors", ".json")}
            for key, folder in (("flan", keys.FLAN), ("e5", e.E5))}
    for d in HELD_OUT:
        print(d, "waiting for base inputs", flush=True)
        wait_for_base(root / "base" / f"{d}.json", wait_seconds)
        token_file = root / "tokens" / f"{d}.json"
        memory_file = root / "memory" / f"{d}.json"
        if token_file.exists() and memory_file.exists():
            continue
        usage = {}
        # Use the same expansions and token counts in both stages.
        expanded = keys.build(d, root / "memory", tokenizer, flan, meta,
                              base=root / "base", usage=usage)
        rerank.build(d, token_file, mini, verifier, tokenizer, flan, e.tokenizer,
                     root=root, generated_data=(expanded, usage))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=e.ROOT / "runs/cqa-holdout")
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait per forum for base inputs")
    args = parser.parse_args()
    build(args.root, args.wait)

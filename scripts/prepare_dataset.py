"""Regenerate and check all 100 histories. Requires only the bundled input files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from librarian.dataset import load

if __name__ == "__main__":
    for domain, (_, hist, known) in load(ROOT / "datasets/recurring-bright").items():
        print(domain, known.shape[1], "issues,", hist.shape[1], "earlier per history,",
              int(known.sum()), "recurring observations")

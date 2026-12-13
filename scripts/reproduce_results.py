"""Run the development replay. Use --check to verify the committed snapshot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from librarian.dataset import load
from librarian.study import study


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(x) for key, x in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    return round(float(value), 6) or 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/study.json").read_text())
    report = rounded(study(load(ROOT / "datasets/recurring-bright"), config))
    for section, group in report.items():
        for name, row in group.items():
            print(f"{section:12} {name:18} {row['nvidia']:7.2f} -> {row['score']:6.2f}  {row['gain']:+6.2f}")
    if args.check:
        expected = json.loads((ROOT / "results/summary.json").read_text())
        if expected != report:
            raise SystemExit("Mismatch against results/summary.json")
        print("All replay values match at six decimal places.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

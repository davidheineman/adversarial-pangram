"""Merge a run split into parts (e.g. anagram-token-128-part0..3) into one directory of symlinks for run_curve.

    python .plotting/merge_parts.py /nlp/scr/dhei/pangram/results/anagram-token-128 4 --exclude 172
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("base", type=Path)
ap.add_argument("parts", type=int)
ap.add_argument("--exclude", type=int, nargs="*", default=[], help="rows to leave out (e.g. never scorable)")
args = ap.parse_args()
out = args.base / "outputs"
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("row-*.jsonl"):
    old.unlink()
usage = []
for i in range(args.parts):
    part = Path(f"{args.base}-part{i}") / "outputs"
    for f in part.glob("row-*.jsonl"):
        if int(f.stem.split("-")[1]) not in args.exclude:
            (out / f.name).symlink_to(f)
    if (part / "usage.jsonl").exists():
        usage.append((part / "usage.jsonl").read_text())
(out / "usage.jsonl").write_text("".join(usage))
print(len(list(out.glob("row-*.jsonl"))), "rows;", sum(u.count("\n") for u in usage), "usage lines")

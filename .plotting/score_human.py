"""Human-text baseline: score human-written Dolly answers with OpenPangram and Anagram.

databricks-dolly-15k responses were written by Databricks employees in 2023. We keep the
categories with no source passage (open_qa, general_qa, brainstorming, creative_writing)
and responses of 100-300 words, close to the generations in this project (55-358 words,
median 190). Writes docs/data/human.js (summary) and .plotting/human-dolly-scores.json.

Run from the main branch checkout (it needs src/editlens.py and src/anagram.py):
  uv run --with mwparserfromhell --with markdown-it-py --with fasttext-wheel --with "numpy<2" --with tml-renderers \
    python <pages>/.plotting/score_human.py --repo . --work /tmp/dolly
"""
import argparse, json, statistics, sys, urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
CATEGORIES = ("open_qa", "general_qa", "brainstorming", "creative_writing")
PAGES = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--work", required=True)
args = ap.parse_args()
work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
src = work / "dolly.jsonl"
if not src.exists():
    urllib.request.urlretrieve(URL, src)
rows = [json.loads(l) for l in open(src)]
keep = [dict(i=i, category=r["category"], response=r["response"]) for i, r in enumerate(rows)
        if r["category"] in CATEGORIES and not r["context"].strip() and 100 <= len(r["response"].split()) <= 300]

scored = work / "dolly-scored.json"
if scored.exists():
    keep = json.load(open(scored))
else:
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from src.editlens import EditLens
    from src.anagram import Anagram
    el = EditLens()
    for r in keep:
        r["openpangram"] = el(r["response"], truncate=True).get("score")
    an = Anagram()
    for r in keep:
        out = an(r["response"])
        r["anagram"] = out.get("score")
        r["anagram_status"] = out.get("reason", "assessed")
    json.dump(keep, open(scored, "w"))
if any("idealens" not in r for r in keep):
    # IdeaLens 2 runs on Tinker (see src/idealens.py); needs `uv run --with tml-renderers`
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(Path(args.repo).resolve() / "src"))
    from idealens import IdeaLens
    il = IdeaLens()
    with ThreadPoolExecutor(32) as ex:
        for r, out in zip(keep, ex.map(lambda r: il(r["response"]), keep)):
            r["idealens"], r["idealens_ideas"] = out["score"], out["ideas"]
    json.dump(keep, open(scored, "w"))

def summary(key):
    v = [r[key] for r in keep if r.get(key) is not None]
    return {"n": len(v), "mean": round(statistics.mean(v), 4), "median": round(statistics.median(v), 4)}

out = {"source": "databricks/databricks-dolly-15k", "categories": list(CATEGORIES), "words": [100, 300],
       "n": len(keep), "openpangram": summary("openpangram"), "anagram": summary("anagram"),
       "idealens": summary("idealens")}
(PAGES / "docs/data/human.js").write_text("window.HUMAN = " + json.dumps(out) + ";\n")
json.dump([{k: r.get(k) for k in ("i", "category", "openpangram", "anagram", "idealens")} for r in keep],
          open(PAGES / ".plotting/human-dolly-scores.json", "w"))
print(json.dumps(out, indent=1))

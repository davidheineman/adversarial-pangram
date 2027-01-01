"""Replace one detector's curve in docs/data/site-data.js with a run on disk (e.g. a longer Anagram run on the cluster).

    PYTHONPATH=.plotting python .plotting/update_detector.py anagram /nlp/scr/dhei/pangram/results/anagram-inkling-128
"""
import json
import sys
from pathlib import Path

from build_site import OUT, run_curve

key, directory = sys.argv[1], Path(sys.argv[2])
path = OUT / "site-data.js"
site = json.loads(path.read_text().split("=", 1)[1].rstrip().rstrip(";"))
expected = int(sys.argv[3]) if len(sys.argv) > 3 else 128  # fewer if some prompts could not be scored
curve, runs = run_curve(directory, expected=expected)
if key == "idealens":
    curve["detector_tokens"] = sum(2 * (e["result"]["tokens"] + 2) for _, scored in runs for e in scored)
site[key] = curve
path.write_text("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")
print(key, "rounds:", len(curve["best"]) - 1, "final best:", curve["best"][-1], "spend:", curve["spend"][-1])

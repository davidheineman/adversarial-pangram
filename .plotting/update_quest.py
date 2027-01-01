"""Replace the main OpenPangram run (Figures 1-3, the examples viewer and the replay) with a run on disk.
Leaves the autoresearch methods (Figure A1), the detectors and DPO as they are.

    /nlp/scr/dhei/pangram/venv-ap/bin/python .plotting/update_quest.py /nlp/scr/dhei/pangram/results/tinker-alpaca-1m-token/shard-0
"""
import json
import sys
from pathlib import Path
from statistics import mean

from build_site import (OUT, anchored_log_forecast, best_curves, planning_counts, projected_spend, r, replays,
                        run_curve, token_counter, trajectories)

REPO = Path("/nlp/u/dhei/adversarial-pangram")
directory = Path(sys.argv[1])
cap = int(sys.argv[2]) if len(sys.argv) > 2 else None
path = OUT / "site-data.js"
site = json.loads(path.read_text().split("=", 1)[1].rstrip().rstrip(";"))
quest, runs = run_curve(directory, cap)
best = [mean(col) for col in zip(*best_curves(runs))]
fits = {}
for end in (100, len(best) - 1):
    if end < 100 or end > len(best) - 1:
        continue
    f = anchored_log_forecast(best, end)
    f["zero_spend"] = r(projected_spend(quest["spend"][: end + 1], f["zero"]), 2) if f["zero"] else None
    fits[str(end)] = f
quest["fits"], quest["prompts"] = fits, len(runs)
site["quest"] = quest
path.write_text("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")
(OUT / "examples.js").write_text("window.EXAMPLES = " + json.dumps(trajectories(runs), ensure_ascii=False, separators=(",", ":")) + ";\n")
(OUT / "replay.js").write_text("window.REPLAY = " + json.dumps(replays(runs, token_counter(REPO)), ensure_ascii=False, separators=(",", ":")) + ";\n")
print("rounds", len(best) - 1, "best", [quest["best"][i] for i in (0, 100, 200, len(best) - 1) if i < len(best)],
      "spend", quest["spend"][-1])
print("planning notes in the best answer:", planning_counts(runs))

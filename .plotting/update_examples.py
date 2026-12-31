import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
ROWS = (242, 228, 345)  # the fruit salad, steak and renewable energy prompts


def load(name):
    return json.loads((DATA / name).read_text().split("=", 1)[1].rstrip().rstrip(";"))


site, examples = load("site-data.js"), {e["row"]: e for e in load("examples.js")}
table = []
for row in ROWS:
    ex = examples[row]
    words, texts = [], []
    for s in ex["steps"]:  # accepted rewrites: the kept prefix length plus the new suffix
        words = words[: s["p"]] + (s["t"].split(" ") if s["t"] else [])
        texts.append((s["r"], s["s"], " ".join(words)))
    rounds = len(ex["scores"]) - 1
    table.append({"q": ex["q"], "rows": [[0, texts[0][1], texts[0][2]], [rounds, texts[-1][1], texts[-1][2]]]})
    print(row, texts[0][1], "->", texts[-1][1], f"(last accepted at round {texts[-1][0]} of {rounds})")
site["examples_table"] = table
(DATA / "site-data.js").write_text("window.SITE_DATA = " + json.dumps(site, separators=(",", ":")) + ";\n")

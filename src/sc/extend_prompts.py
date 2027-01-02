# Add new prose Alpaca prompts to the token-cut cohort as shards prompts-12.json, prompts-13.json, ...
#   python src/sc/extend_prompts.py shards=25
import json
import re
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from omegaconf import OmegaConf

from dpo import normalize

PROSE = re.compile(r"^(write|describe|explain|discuss|summarize|tell|outline|compare|what|why|how)\b", re.I)


@dataclass
class Config:
    cohort: str = "/nlp/scr/dhei/pangram/results/tinker-alpaca-1m-token"
    shards: int = 25
    per_shard: int = 128
    first: int = 12  # index of the first new shard


def main(config):
    cohort = Path(config.cohort)
    existing = sorted(cohort.glob("prompts-*.json"))
    rows = {r["row"] for p in existing for r in json.loads(p.read_text())}
    seen = {normalize(r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")) for p in existing for r in json.loads(p.read_text())}
    seen |= {normalize(p) for p in json.loads((cohort / "best" / "eval_prompts.json").read_text())}
    seen |= {normalize(r["instruction"]) for p in existing for r in json.loads(p.read_text())}
    data = load_dataset("tatsu-lab/alpaca", split="train")
    need = config.shards * config.per_shard
    new = []
    for index, row in enumerate(data):
        instruction, context = row["instruction"], row.get("input") or ""
        if index in rows or not PROSE.match(instruction) or len(context) > 1600:
            continue
        keys = {normalize(instruction), normalize(instruction + ("\n\n" + context if context else ""))}
        if keys & seen:
            continue
        seen |= keys
        new.append(dict(dataset="tatsu-lab/alpaca", split="train", row=index, label=f"Alpaca row {index}",
                        instruction=instruction, input=context))
        if len(new) == need:
            break
    if len(new) < need:
        raise RuntimeError(f"Only {len(new)} new prompts")
    for i in range(config.shards):
        path = cohort / f"prompts-{config.first + i}.json"
        if path.exists():
            raise RuntimeError(f"{path} exists")
        path.write_text(json.dumps(new[i * config.per_shard:(i + 1) * config.per_shard], ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {config.shards} shards ({need} prompts), rows {new[0]['row']}..{new[-1]['row']}")


if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli()))

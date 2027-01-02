# Build DPO pairs from token-cut cohort shards with a per-shard round budget, dropping chosen answers with planning notes.
#   python src/sc/build_pairs.py name=big 'specs=["0-11:4000","12-36:2000"]'
import re
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

from dpo import load_pairs
from sc.cohort import write_dataset

PLANNING = re.compile(r"\bNeed (final|check|count|to answer|correction|code|to be careful|maybe|ensure)|word count|Let.s (count|craft)|"
                      r"145.{0,3}190|standalone (English )?paragraph|Plain paragraph below|I need (final|to answer)|aim for 170|"
                      r"within 250 words|under 250 words|I am asked to|in a natural human voice|answer as a human", re.I)


@dataclass
class Config:
    cohort: str = "/nlp/scr/dhei/pangram/results/tinker-alpaca-1m-token"
    name: str = "big"
    specs: list[str] = field(default_factory=lambda: ["0-11:4000", "12-36:2000"])
    drop_planning: bool = True


def main(config):
    cohort = Path(config.cohort)
    combined, dropped = [], 0
    for spec in config.specs:
        span, rounds = spec.split(":")
        lo, hi = map(int, span.split("-"))
        for i in range(lo, hi + 1):
            pairs, _, skipped = load_pairs(cohort / f"shard-{i}", int(rounds))
            if config.drop_planning:
                kept = [p for p in pairs if not PLANNING.search(p["chosen"][-1]["content"] if isinstance(p["chosen"], list) else str(p["chosen"]))]
                dropped += len(pairs) - len(kept)
                pairs = kept
            combined.extend(pairs)
            print(f"shard-{i} @ {rounds}: {len(pairs)} pairs, skipped {dict(skipped)}", flush=True)
    print(f"dropped {dropped} pairs with planning notes in the chosen answer", flush=True)
    write_dataset(cohort / "best" / config.name, combined, 0, selection="+".join(config.specs), prompt_style="plain")


if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli()))

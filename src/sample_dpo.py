# Sample a finished DPO run on the README's example prompts and score the answers with OpenPangram.
#   python src/sample_dpo.py output=results/inkling-mini-plain-200 prompt_style=plain
import json
from dataclasses import dataclass, field
from pathlib import Path

import tinker
from omegaconf import OmegaConf
from rich import print as rprint
from transformers import AutoTokenizer

from dpo import evaluation_inputs
from editlens import EditLens
from generation import DATAGEN_MAX_TOKENS, Tinker

PROMPTS = [
    "What type of fruit would be a good addition to a fruit salad?",
    "Describe a unique way to cook a steak.",
    "Describe the importance of renewable energy",
]


@dataclass
class Config:
    output: str = "results/inkling-mini-plain-200"
    prompt_style: str = "plain"
    samples: int = 1  # the first sample per prompt; no picking
    seed: int = 0
    prompts: list[str] = field(default_factory=lambda: list(PROMPTS))


def main(config):
    output = Path(config.output)
    sampler_path = json.loads((output / "final_eval.json").read_text())["sampler_path"]
    tokenizer = AutoTokenizer.from_pretrained(Tinker.model)
    inputs, stop = evaluation_inputs(tokenizer, config.prompts, config.prompt_style)
    client = tinker.ServiceClient().create_sampling_client(model_path=sampler_path)
    params = tinker.SamplingParams(max_tokens=DATAGEN_MAX_TOKENS, temperature=1.0, stop=[stop], seed=config.seed)
    texts = []
    for prompt in inputs:
        result = client.sample(prompt, num_samples=config.samples, sampling_params=params).result()
        texts.append([" ".join(tokenizer.decode(s.tokens, skip_special_tokens=True).split()) for s in result.sequences])
    scorer = EditLens("auto")
    rows = []
    for q, answers in zip(config.prompts, texts):
        scores = scorer.score_batch(answers)
        rows.extend({"q": q, "s": round(sc["score"], 4), "text": t} for t, sc in zip(answers, scores))
    (output / "samples.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    rprint(rows)


if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli()))

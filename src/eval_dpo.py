# Score a finished DPO run's final checkpoint on its held-out prompts with several samples per prompt.
#   python src/eval_dpo.py output=results/inkling-mini-token-4000 samples=8
import json
from dataclasses import dataclass
from pathlib import Path

import tinker
from omegaconf import OmegaConf
from rich import print as rprint
from transformers import AutoTokenizer

from dpo import evaluation_inputs
from editlens import EditLens
from generation import DATAGEN_MAX_TOKENS, Tinker


@dataclass
class Config:
    output: str = "results/inkling-mini-token-4000"
    prompt_style: str = "plain"
    samples: int = 8
    seed: int = 1


def main(config):
    output = Path(config.output)
    sampler_path = json.loads((output / "final_eval.json").read_text())["sampler_path"]
    prompts = json.loads((output / "eval_prompts.json").read_text())
    prompts = [p if isinstance(p, str) else p.get("instruction", p.get("prompt")) for p in prompts]
    tokenizer = AutoTokenizer.from_pretrained(Tinker.model)
    inputs, stop = evaluation_inputs(tokenizer, prompts, config.prompt_style)
    client = tinker.ServiceClient().create_sampling_client(model_path=sampler_path)
    params = tinker.SamplingParams(max_tokens=DATAGEN_MAX_TOKENS, temperature=1.0, stop=[stop], seed=config.seed)
    futures = [client.sample(x, num_samples=config.samples, sampling_params=params) for x in inputs]
    texts = [[" ".join(tokenizer.decode(s.tokens, skip_special_tokens=True).split()) for s in f.result().sequences] for f in futures]
    flat = [t for answers in texts for t in answers]
    rows = EditLens("auto").score_batch(flat)
    scores = [sc["score"] for sc in rows]
    per_prompt = [sum(scores[i * config.samples:(i + 1) * config.samples]) / config.samples for i in range(len(prompts))]
    mean = sum(scores) / len(scores)
    sd = (sum((v - mean) ** 2 for v in per_prompt) / (len(per_prompt) - 1)) ** 0.5
    result = {"samples": config.samples, "prompts": len(prompts), "mean": mean, "se": sd / len(per_prompt) ** 0.5,
              "human_rate": sum(sc["bucket"] == 0 for sc in rows) / len(rows)}
    (output / f"eval_x{config.samples}.json").write_text(json.dumps(result, indent=2) + "\n")
    rprint(result)


if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli()))

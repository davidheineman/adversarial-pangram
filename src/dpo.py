import asyncio
import json
import os
import random
import secrets
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import chz
import tinker
from omegaconf import OmegaConf
from rich import print as rprint
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import (
    ChatDatasetBuilder,
    ChatDatasetBuilderCommonConfig,
    SupervisedDataset,
)
from tinker_cookbook.utils import ml_log
from transformers import AutoTokenizer

from editlens import EditLens
from generation import (
    DATAGEN_MAX_TOKENS,
    DATAGEN_SYSTEM_PROMPT,
    FAST_LENGTH,
    Tinker,
    inkling_prefilled_prompt,
    inkling_visible_prefill,
    paragraph_prompt,
)
from search import read_log

ALPACA_EVAL_URL = (
    "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/"
    "2edc6fad8be6b14ea7230aabfd08188da6b8b814/alpaca_eval.json"
)
RENDERER = "tml_v0"
EFFORT = 0.0
PAIR_SELECTION = "best_through_200"


@dataclass
class Config:
    source: str = "results/tinker-alpaca-128"
    output: str = "results/tinker-alpaca-128-dpo"
    model: str = Tinker.model
    batch_size: int = 8
    epochs: int = 1
    learning_rate: float = 1e-5
    beta: float = 0.1
    rank: int = 16
    eval_prompts: int = 32
    eval_every: int = 4
    eval_seed: int = 42
    eval_max_tokens: int = DATAGEN_MAX_TOKENS
    device: str = "auto"
    wandb_project: str | None = None
    wandb_name: str | None = None
    dry_run: bool = False
    reevaluate: bool = False
    holdout_path: str | None = None
    prompt_style: str = "length"  # "plain": prompts without the length rules (see generation.paragraph_prompt)


def conversation(prompt, style):
    text = prompt["instruction"]
    if prompt.get("input"):
        text += f"\nInput: {prompt['input']}"
    length = style["length"]
    if style.get("prompt_style") != "plain":
        text += (
            f"\nAnswer in one standalone English paragraph. Aim for {length['target']} words "
            f"({length['minimum']}–{length['maximum']} inclusive). No title, markup, or commentary."
        )
    messages = [{"role": "user", "content": text}]
    if style.get("system_prompt"):
        messages.insert(0, {"role": "system", "content": style["system_prompt"]})
    return messages


def load_pairs(source, rounds=200):
    pairs, seen = [], set()
    skipped = Counter()
    style = None
    for path in sorted((source / "outputs").glob("row-*.jsonl")):
        config, *entries = read_log(path)
        scans = {x["scan"]: x for x in entries if x["event"] == "scored"}
        # The baseline is scan 1; Round 200 in the report is the 200th rewrite.
        if 1 not in scans or rounds + 1 not in scans:
            skipped["missing_round"] += 1
            continue
        rejected = scans[1]
        best_scan = min(
            (scan for scan in scans if 1 <= scan <= rounds + 1),
            key=lambda scan: (scans[scan]["result"]["score"], scan),
        )
        if best_scan == 1:
            skipped["no_improvement"] += 1
            continue
        chosen = scans[best_scan]
        if chosen["text"].strip() == rejected["text"].strip():
            skipped["identical"] += 1
            continue
        prompt = config["prompt"]
        messages = conversation(prompt, config)
        key = normalize(messages[-1]["content"])
        if key in seen:
            skipped["duplicate_prompt"] += 1
            continue
        seen.add(key)
        row_style = {key: config.get(key) for key in ("system_prompt", "length", "prompt_style", "cut")}
        if style is not None and style != row_style:
            raise ValueError(f"{path}: inconsistent generation prompt format")
        style = row_style
        pairs.append(
            {
                "row": prompt["row"],
                "instruction": prompt["instruction"],
                "messages": messages,
                "chosen": chosen["text"],
                "rejected": rejected["text"],
                "chosen_score": chosen["result"]["score"],
                "rejected_score": rejected["result"]["score"],
            }
        )
    if not pairs:
        raise ValueError(
            f"No usable initial / best-through-{rounds} pairs in {source / 'outputs'}"
        )
    return pairs, style, skipped


def normalize(text):
    return " ".join(text.casefold().split())


def eval_instructions(path, pairs, count, seed, pinned=()):
    training = {normalize(row["instruction"]) for row in pairs}
    pinned_keys = {normalize(text) for text in pinned}
    if len(pinned_keys) != len(pinned) or len(pinned) > count:
        raise ValueError(
            "The saved holdout must be unique and fit the requested sample size"
        )
    if pinned_keys.intersection(training):
        raise ValueError("The saved holdout overlaps the training dataset")
    extra = count - len(pinned)
    if not extra:
        return list(pinned)
    if not path.exists():
        from generation import request

        rows = request(ALPACA_EVAL_URL, {}, timeout=30)
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    eligible = {}
    for row in rows:
        text = row["instruction"]
        key = normalize(text)
        if key not in training and key not in pinned_keys:
            eligible.setdefault(key, text)
    if len(eligible) < extra:
        raise ValueError(
            f"Only {len(eligible)} eligible validation prompts for {extra} slots"
        )
    return [*pinned, *random.Random(seed).sample(list(eligible.values()), extra)]


class PairBatches(SupervisedDataset):
    def __init__(self, pairs, batch_size):
        self.pairs = pairs
        self.batch_size = batch_size
        self.indices = list(range(len(pairs)))

    def __len__(self):
        return (len(self.pairs) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, seed):
        self.indices = list(range(len(self.pairs)))
        random.Random(seed).shuffle(self.indices)

    def get_batch(self, index):
        start = index * self.batch_size
        return [
            datum
            for i in self.indices[start : start + self.batch_size]
            for datum in self.pairs[i]
        ]


@chz.chz
class PairBuilder(ChatDatasetBuilder):
    pairs_path: str

    def __call__(self):
        renderer = self.renderer
        pairs = []
        for pair in read_log(Path(self.pairs_path)):
            datums = []
            # Cookbook DPO expects chosen/rejected interleaved and token-sum weights.
            for label in ("chosen", "rejected"):
                messages = [
                    *pair["messages"],
                    {"role": "assistant", "content": pair[label]},
                ]
                tokens, weights = renderer.build_supervised_example(
                    messages, effort=EFFORT
                )
                datums.append(
                    datum_from_model_input_weights(tokens, weights, reduction="none")
                )
            pairs.append(datums)
        return PairBatches(pairs, self.common_config.batch_size), None


def evaluation_inputs(tokenizer, instructions, prompt_style="length"):
    prefill, _, end = inkling_visible_prefill(tokenizer)
    prompts = [
        tinker.ModelInput.from_ints(
            inkling_prefilled_prompt(
                tokenizer,
                [
                    {"role": "system", "content": DATAGEN_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": paragraph_prompt({"instruction": text}, FAST_LENGTH, prompt_style),
                    },
                ],
                prefill,
                end,
            )
        )
        for text in instructions
    ]
    return prompts, end


class RobertaEval(SamplingClientEvaluator):
    def __init__(self, tokenizer, prompts, stop_token, config):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.params = tinker.SamplingParams(
            max_tokens=config.eval_max_tokens,
            temperature=1.0,
            stop=[stop_token],
        )
        self.classifier = EditLens(config.device)

    async def __call__(self, sampler):
        slots = asyncio.Semaphore(64 if len(self.prompts) > 32 else 16)

        async def answer(prompt):
            async with slots:
                result = await sampler.sample_async(
                    prompt, num_samples=1, sampling_params=self.params
                )
            sequence = result.sequences[0]
            text = self.tokenizer.decode(sequence.tokens, skip_special_tokens=True)
            return " ".join(text.split()), sequence.stop_reason

        samples = await asyncio.gather(*(answer(prompt) for prompt in self.prompts))
        texts = [text for text, _ in samples]
        scores = self.classifier.score_batch([text for text in texts if text])
        n = len(scores)
        metrics = {
            "val/roberta_human_rate": sum(row["bucket"] == 0 for row in scores)
            / len(texts),
            "val/roberta_scored": n,
            "val/roberta_missing": len(texts) - n,
            "val/generation_at_token_cap": sum(
                reason == "length" for _, reason in samples
            ),
        }
        if n:
            metrics["val/roberta_ai_score"] = mean(row["score"] for row in scores)
            # Every sampled answer is AI-generated; there are no human negatives here.
            metrics["val/roberta_ai_recall"] = (
                sum(row["bucket"] != 0 for row in scores) / n
            )
        return metrics


def namespace_metrics(metrics):
    return {
        (
            key
            if key.startswith(("val/", "train/"))
            else "train/tokens"
            if key == "num_tokens"
            else f"train/{key}"
        ): value
        for key, value in metrics.items()
    }


def training_token_totals(dataset, epochs):
    # Recreate Cookbook's deterministic batch order so a resumed step has the same total.
    batches = PairBatches(dataset.pairs, dataset.batch_size)

    def token_counts():
        for epoch in range(epochs):
            batches.set_epoch(seed=epoch)
            for batch in range(len(batches)):
                yield sum(
                    datum.model_input.length for datum in batches.get_batch(batch)
                )

    return list(accumulate(token_counts()))


def train_with_namespaced_metrics(config, dataset):
    # Cookbook DPO does not expose a metric transform; adapt its logger for this run.
    original_setup = ml_log.setup_logging
    token_totals = training_token_totals(dataset, config.num_epochs)

    def setup_logging(
        log_dir, wandb_project, wandb_name, config, do_configure_logging_module
    ):
        logger = original_setup(
            log_dir, wandb_project, wandb_name, config, do_configure_logging_module
        )
        original_log_metrics = logger.log_metrics

        def log_metrics(metrics, step=None):
            named = namespace_metrics(metrics)
            if step is not None and "num_tokens" in metrics:
                named["train/total_tokens"] = token_totals[step]
            original_log_metrics(named, step=step)

        logger.log_metrics = log_metrics
        return logger

    with patch.object(ml_log, "setup_logging", setup_logging):
        train_dpo.main(config)


def historical_usage(source):
    counts = Counter()
    for row in read_log(source / "outputs" / "usage.jsonl"):
        cached = (row.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        counts.update(
            calls=1,
            cached=cached,
            prefill=row["prompt_tokens"] - cached,
            sampled=row["completion_tokens"],
        )
    usd = (
        counts["cached"] * 0.015 + counts["prefill"] * 0.15 + counts["sampled"] * 0.50
    ) / 1e6
    return dict(counts, estimated_usd=usd)


def write_once(path, data):
    if path.exists():
        if path.read_text(encoding="utf-8") != data:
            raise ValueError(
                f"{path} differs from this run; choose a new output directory"
            )
        return
    write_atomic(path, data)


def write_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(data, encoding="utf-8")
    temporary.replace(path)


def reevaluate_checkpoints(config, output, steps, evaluator, wandb_id):
    final = checkpoint_utils.get_last_checkpoint(
        str(output / "train"), required_key="sampler_path"
    )
    if final is None or final.name != "final":
        raise RuntimeError("Wait for the final sampling checkpoint before reevaluating")
    path = output / "prefill_eval.json"
    if path.exists():
        results = json.loads(path.read_text(encoding="utf-8"))
    else:
        client = tinker.ServiceClient()
        results = []
        for step, sampler in (
            (0, client.create_sampling_client(base_model=config.model)),
            (steps, client.create_sampling_client(model_path=final.sampler_path)),
        ):
            results.append(
                {"val/checkpoint_step": step, **asyncio.run(evaluator(sampler))}
            )
        write_once(path, json.dumps(results, indent=2) + "\n")
    if config.wandb_project:
        import wandb

        with wandb.init(
            project=config.wandb_project,
            entity=os.environ.get("WANDB_ENTITY"),
            id=wandb_id,
            resume="must",
            dir=str(output / "train"),
        ) as run:
            run.define_metric("val/*", step_metric="val/checkpoint_step")
            for metrics in results:
                run.log(metrics)
    rprint(results)


def main(config):
    if (
        min(
            config.batch_size,
            config.epochs,
            config.eval_every,
            config.eval_prompts,
            config.eval_max_tokens,
        )
        < 1
    ):
        raise ValueError(
            "Batch size, epochs, evaluation cadence, prompts and max tokens must be positive"
        )
    source, output = Path(config.source), Path(config.output)
    combined = source.is_file()
    pairs_path = output / "pairs.jsonl"
    if config.reevaluate:
        # Existing checkpoints must be evaluated against their original run snapshot.
        if not pairs_path.is_file():
            raise ValueError(f"Missing original training pairs: {pairs_path}")
        pairs, skipped = read_log(pairs_path), {}
    elif combined:
        pairs = read_log(source)
        summary = json.loads(
            source.with_name("summary.json").read_text(encoding="utf-8")
        )
        if summary["pairs"] != len(pairs) or not str(summary.get("selection", "")).startswith("best_through_"):
            raise ValueError("Expected verified best-through-N preference pairs")
        if summary.get("prompt_style", "length") != config.prompt_style:
            raise ValueError("prompt_style does not match the dataset's generation prompts")
        if summary["tokens"] < summary["target"]:
            raise ValueError("The verified dataset is below its token target")
        if any(row["chosen_score"] >= row["rejected_score"] for row in pairs):
            raise ValueError("The chosen answer must improve on the initial score")
        skipped = {}
    else:
        pairs, _, skipped = load_pairs(source)
    output.mkdir(parents=True, exist_ok=True)
    if not config.reevaluate:
        write_once(
            pairs_path,
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs),
        )
    panel_path = output / "eval_prompts.json"
    if config.reevaluate:
        instructions = json.loads(panel_path.read_text(encoding="utf-8"))
        eval_instructions(
            output / "alpaca_eval.json",
            pairs,
            len(instructions),
            config.eval_seed,
            instructions,
        )
    else:
        pinned = (
            json.loads(Path(config.holdout_path).read_text(encoding="utf-8"))
            if config.holdout_path is not None
            else ()
        )
        instructions = eval_instructions(
            output / "alpaca_eval.json",
            pairs,
            config.eval_prompts,
            config.eval_seed,
            pinned,
        )
    if not instructions:
        raise ValueError("No held-out AlpacaEval prompts remain")
    if not config.reevaluate:
        write_once(
            panel_path,
            json.dumps(instructions, indent=2, ensure_ascii=False) + "\n",
        )
    builder = PairBuilder(
        pairs_path=str(pairs_path),
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=config.model,
            renderer_name=RENDERER,
            max_length=None,
            batch_size=config.batch_size,
        ),
    )
    dataset, _ = builder()
    dataset_tokens = sum(
        datum.model_input.length for pair in dataset.pairs for datum in pair
    )
    if combined and not config.reevaluate and dataset_tokens != summary["tokens"]:
        raise ValueError(
            "Rendered token count does not match the verified dataset summary"
        )
    train_tokens = dataset_tokens * config.epochs
    reference_tokens = (
        train_tokens + 2 * len(pairs) * config.epochs
    )  # one unshifted token per datum
    steps = len(dataset) * config.epochs
    eval_passes = len({*range(0, steps, config.eval_every), steps - 1}) + 1
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    prompts, stop_token = evaluation_inputs(tokenizer, instructions, config.prompt_style)
    eval_prefill = sum(prompt.length for prompt in prompts) * eval_passes
    eval_sample_cap = len(instructions) * config.eval_max_tokens * eval_passes
    report = {
        "pairs": len(pairs),
        "skipped": dict(skipped),
        "steps": steps,
        "eval_passes": eval_passes,
        "chosen_lower_score": sum(
            row["chosen_score"] < row["rejected_score"] for row in pairs
        ),
        "train_tokens_per_pass": train_tokens,
        "billed_train_tokens": 2 * train_tokens,
        "reference_tokens": reference_tokens,
        "eval_prefill": eval_prefill,
        "eval_sample_token_cap": eval_sample_cap,
        # Client-side custom DPO uses a forward-only training request, then forward/backward.
        "paid_train_and_reference_usd": (
            2 * train_tokens * 0.75 + reference_tokens * 0.15
        )
        / 1e6,
        "paid_validation_usd_cap": (eval_prefill * 0.15 + eval_sample_cap * 0.50) / 1e6,
        "historical_collection": (
            None if combined or config.reevaluate else historical_usage(source)
        ),
    }
    rprint(report)
    write_atomic(output / "estimate.json", json.dumps(report, indent=2) + "\n")
    if config.dry_run:
        return

    run_options = OmegaConf.to_container(config)
    run_options.pop("dry_run", None)
    run_options.pop("reevaluate", None)
    if config.holdout_path is None:
        run_options.pop("holdout_path", None)
    write_once(output / "run_config.json", json.dumps(run_options, indent=2) + "\n")
    if not config.reevaluate and (output / "final_eval.json").exists():
        rprint("[green]Training and final validation already completed.[/green]")
        return
    evaluator = RobertaEval(tokenizer, prompts, stop_token, config)
    run_dir = str(output / "train")
    wandb_id = None
    if config.wandb_project:
        # The synchronous Cookbook logger does not persist W&B run identities.
        # Set a stable ID so a retry or the final evaluation reuses its history.
        wandb_id_path = output / "wandb_id.txt"
        wandb_id = (
            wandb_id_path.read_text(encoding="utf-8").strip()
            if wandb_id_path.exists()
            else os.environ.get("WANDB_RUN_ID") or secrets.token_hex(4)
        )
        write_once(wandb_id_path, wandb_id + "\n")
        os.environ["WANDB_RUN_ID"] = wandb_id
        os.environ["WANDB_RESUME"] = "allow"
    if config.reevaluate:
        reevaluate_checkpoints(config, output, steps, evaluator, wandb_id)
        return
    final = checkpoint_utils.get_last_checkpoint(run_dir, required_key="sampler_path")
    if final is None or final.name != "final":
        train_with_namespaced_metrics(
            train_dpo.Config(
                log_path=run_dir,
                model_name=config.model,
                renderer_name=RENDERER,
                dataset_builder=builder,
                recipe_name="recipe_preference_dpo",
                session_name=output.name,
                lora_rank=config.rank,
                num_epochs=config.epochs,
                learning_rate=config.learning_rate,
                lr_schedule="constant",
                dpo_beta=config.beta,
                eval_every=config.eval_every,
                infrequent_eval_every=0,
                # Full runs validate frequently but only retain a rolling resume
                # checkpoint and the final training/sampling pair.
                save_every=0 if combined else config.eval_every,
                rolling_save_every=16 if combined else 0,
                rolling_ttl_seconds=24 * 3600,
                evaluator_builders=[lambda: evaluator],
                wandb_project=config.wandb_project,
                wandb_name=config.wandb_name,
            ),
            dataset,
        )
        final = checkpoint_utils.get_last_checkpoint(
            run_dir, required_key="sampler_path"
        )
    if final is None or final.name != "final":
        raise RuntimeError("Cookbook did not save a final sampling checkpoint")
    sampler = tinker.ServiceClient().create_sampling_client(
        model_path=final.sampler_path
    )
    metrics = asyncio.run(evaluator(sampler))
    if config.wandb_project:
        import wandb

        # The cookbook closes its logger before we evaluate the final checkpoint.
        with wandb.init(
            project=config.wandb_project,
            entity=os.environ.get("WANDB_ENTITY"),
            id=wandb_id,
            resume="must",
            dir=run_dir,
        ) as run:
            run.log(metrics, step=steps)
    write_once(
        output / "final_eval.json",
        json.dumps(
            dict(step=steps, sampler_path=final.sampler_path, **metrics),
            indent=2,
        )
        + "\n",
    )
    rprint(metrics)


if __name__ == "__main__":
    main(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli()))

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi, hf_hub_download

REPO = "davidheineman/adversarial-pangram-dpo"
COLUMNS = (
    "instruction",
    "chosen",
    "rejected",
    "chosen_score",
    "rejected_score",
    "messages",
)
CARD = """---
license: cc-by-nc-4.0
source_datasets:
- tatsu-lab/alpaca
language:
- en
---

## adversarial pangram DPO

Preference pairs from Inkling 2 Mini on Alpaca, generated from 200 rewrites against the OpenPangram RoBERTa classifier.

More details in https://github.com/davidheineman/adversarial-pangram
"""


def export_pairs(pairs):
    with pairs.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    summary = json.loads(pairs.with_name("summary.json").read_text(encoding="utf-8"))
    if (
        not rows
        or summary["pairs"] != len(rows)
        or summary.get("selection") != "best_through_200"
    ):
        raise ValueError("Expected verified best-through-200 preference pairs")
    if len({row["row"] for row in rows}) != len(rows):
        raise ValueError("Unexpected duplicate Alpaca rows")
    if any(row["chosen_score"] >= row["rejected_score"] for row in rows):
        raise ValueError("The chosen answer must improve on the initial score")
    return "".join(
        json.dumps({column: row[column] for column in COLUMNS}, ensure_ascii=False)
        + "\n"
        for row in rows
    ).encode("utf-8")


def publish(config, pairs, pilot=None):
    if config == "v1":
        summary = json.loads(
            pairs.with_name("summary.json").read_text(encoding="utf-8")
        )
        if summary["tokens"] < 1_000_000:
            raise ValueError("v1 publication requires a verified 1M-token dataset")
    datasets = {config: export_pairs(pairs)}
    if pilot is not None:
        datasets["pilot"] = export_pairs(pilot)
    api = HfApi()
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    revision = api.repo_info(REPO, repo_type="dataset").sha
    files = set(api.list_repo_files(REPO, repo_type="dataset", revision=revision))
    card = (
        DatasetCard.load(
            hf_hub_download(REPO, "README.md", repo_type="dataset", revision=revision)
        )
        if "README.md" in files
        else DatasetCard(CARD)
    )
    configs = [
        entry
        for entry in card.data.get("configs", [])
        if entry["config_name"] not in datasets
    ]
    operations = []
    for name, data in datasets.items():
        data_path = f"{name}/train.jsonl"
        configs.append(
            {"config_name": name, "data_files": [{"split": "train", "path": data_path}]}
        )
        operations.append(
            CommitOperationAdd(path_in_repo=data_path, path_or_fileobj=data)
        )
    configs.sort(key=lambda entry: entry["config_name"])
    if configs != card.data.get("configs", []):
        card.data.configs = configs
        operations.append(
            CommitOperationAdd(
                path_in_repo="README.md", path_or_fileobj=str(card).encode("utf-8")
            )
        )
    result = api.create_commit(
        REPO,
        repo_type="dataset",
        parent_commit=revision,
        operations=operations,
        commit_message="Use best-through-round-200 preference pairs",
    )
    print(f"Updated {', '.join(datasets)}: {result.commit_url}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=("pilot", "v1"))
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--pilot", type=Path, help="Publish pilot and v1 atomically")
    args = parser.parse_args()
    if args.pilot and args.config != "v1":
        parser.error("--pilot requires the primary config to be v1")
    publish(args.config, args.pairs, args.pilot)

#!/usr/bin/env bash
set -euo pipefail

project=${PANGRAM_PROJECT:-/nlp/u/dhei/pangram}
scratch=${PANGRAM_SCRATCH:-/nlp/scr/dhei/pangram}
export UV_CACHE_DIR="$scratch/uv" HF_HOME="$scratch/hf" WANDB_DIR="$scratch/wandb"
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
export PYTHONPATH="$project/src"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$project"
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} host=$(hostname) mode=$1"
flock "$project/.setup.lock" uv sync --locked --extra dpo --python 3.12

case "$1" in
  dpo|dpo-eval|dpo-full|dpo-best-pilot)
    : "${TINKER_API_KEY:?}" "${WANDB_API_KEY:?}"
    export WANDB_ENTITY=david-heineman
    export WANDB_BASE_URL=https://api.forge.coreweave.com
    reevaluate=false
    if [[ "$1" == dpo-eval ]]; then reevaluate=true; fi
    run_name=${2:-inkling-mini-128-3ep}
    output="$scratch/results/$run_name"
    if [[ "$run_name" == inkling-mini-128-3ep ]]; then
      output="$scratch/results/tinker-alpaca-128-dpo-3ep"
    fi
    source="$scratch/results/tinker-alpaca-128"
    holdout=()
    if [[ "$1" == dpo-full || "$1" == dpo-best-pilot ]]; then
      best="$scratch/results/tinker-alpaca-1m/best"
      subset=pilot
      if [[ "$1" == dpo-full ]]; then subset=v1; fi
      source="$best/$subset/pairs.jsonl"
      test -s "$source"
      holdout=(eval_prompts=128 "holdout_path=$best/eval_prompts.json")
    fi
    exec uv run --locked --no-sync python src/dpo.py \
      "source=$source" "${holdout[@]}" \
      "output=$output" \
      epochs=3 "reevaluate=$reevaluate" wandb_project=adversarial-pangram-v1 "wandb_name=$run_name"
    ;;
  datagen)
    : "${TINKER_API_KEY:?}"
    cohort="$scratch/results/tinker-alpaca-1m"
    shard=${SLURM_ARRAY_TASK_ID:?}
    exec uv run --locked --no-sync python src/alpaca_experiment.py \
      --backend tinker-prefill --rewrites 200 --completion-tokens 250 \
      --system-prompt 'Talk like a human. Answer briefly, within 250 words.' \
      --workers "${2:-32}" --prompt-file "$cohort/prompts-$shard.json" --output "$cohort/shard-$shard"
    ;;
  summarize)
    exec uv run --locked --no-sync python src/sc/cohort.py summarize "$scratch/results"
    ;;
  publish)
    : "${HF_TOKEN:?}"
    best="$scratch/results/tinker-alpaca-1m/best"
    exec uv run --locked --no-sync python src/sc/publish.py v1 \
      "$best/v1/pairs.jsonl" --pilot "$best/pilot/pairs.jsonl"
    ;;
  *)
    echo "usage: $0 {dpo|dpo-eval|dpo-full|dpo-best-pilot|datagen|summarize|publish}" >&2
    exit 2
    ;;
esac

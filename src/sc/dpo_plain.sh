#!/usr/bin/env bash
# usage: sbatch src/sc/dpo_plain.sh RUN_NAME PAIRS_JSONL PROMPT_STYLE
set -euo pipefail
name=$1; pairs=$2; style=${3:-plain}
: "${TINKER_API_KEY:?}" "${WANDB_API_KEY:?}"
export HF_HOME=/nlp/scr/dhei/pangram/hf WANDB_DIR=/nlp/scr/dhei/pangram/wandb PYTHONPATH=/nlp/u/dhei/adversarial-pangram/src PYTHONUNBUFFERED=1
export WANDB_ENTITY=david-heineman WANDB_BASE_URL=https://api.forge.coreweave.com
cd /nlp/u/dhei/adversarial-pangram
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} host=$(hostname) run=$name pairs=$pairs style=$style"
nvidia-smi --query-gpu=name --format=csv,noheader || true
exec /nlp/scr/dhei/pangram/venv-ap/bin/python src/dpo.py \
  "source=$pairs" eval_prompts=128 "holdout_path=$(dirname "$(dirname "$pairs")")/eval_prompts.json" \
  "output=/nlp/scr/dhei/pangram/results/$name" "prompt_style=$style" \
  epochs=3 wandb_project=adversarial-pangram-v1 "wandb_name=$name"

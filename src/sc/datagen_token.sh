#!/usr/bin/env bash
# usage: sbatch --array=0-11 datagen_token.sh ROUNDS   (token-cut, plain-prompt cohort; one shard of 128 prompts per task)
# shard 0 is Figure 1's 128 prompts
set -euo pipefail
rounds=$1; shard=${SLURM_ARRAY_TASK_ID:?}
cohort=/nlp/scr/dhei/pangram/results/tinker-alpaca-1m-token
export HF_HOME=/nlp/scr/dhei/pangram/hf PYTHONPATH=/nlp/u/dhei/adversarial-pangram/src PYTHONUNBUFFERED=1
cd /nlp/u/dhei/adversarial-pangram
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} shard=$shard host=$(hostname) rounds=$rounds"
nvidia-smi --query-gpu=name --format=csv,noheader
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || /nlp/scr/dhei/pangram/venv-ap/bin/python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'"
exec /nlp/scr/dhei/pangram/venv-ap/bin/python src/alpaca_experiment.py \
  --backend tinker-prefill --rewrites "$rounds" --completion-tokens 250 \
  --system-prompt 'Talk like a human. Answer briefly, within 250 words.' --extra-attempts 300 \
  --prompt-style plain --cut token --workers 128 --device cuda \
  --prompt-file "$cohort/prompts-$shard.json" --output "$cohort/shard-$shard"

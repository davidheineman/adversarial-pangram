#!/usr/bin/env bash
# usage: [DEVICE=cpu] [EXTRA="--prompt-style plain"] sbatch src/sc/search.sh CLASSIFIER ROUNDS OUTPUT_DIR
set -euo pipefail
classifier=$1; rounds=$2; output=$3
export UV_CACHE_DIR=/nlp/scr/dhei/pangram/uv UV_PROJECT_ENVIRONMENT=/nlp/scr/dhei/pangram/venv-ap
export HF_HOME=/nlp/scr/dhei/pangram/hf PYTHONPATH=/nlp/u/dhei/adversarial-pangram/src PYTHONUNBUFFERED=1
# fasttext (Anagram) needs numpy 1.x; everything else uses the environment's numpy 2
[ "$classifier" = anagram ] && export PYTHONPATH=/nlp/scr/dhei/pangram/anagram-overlay:$PYTHONPATH
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
cd /nlp/u/dhei/adversarial-pangram
echo "[$(date -Is)] job=${SLURM_JOB_ID:-local} host=$(hostname) classifier=$classifier rounds=$rounds"
nvidia-smi --query-gpu=name --format=csv,noheader || true
exec /nlp/scr/dhei/pangram/venv-ap/bin/python src/alpaca_experiment.py \
  --backend tinker-prefill --prompts 128 --rewrites "$rounds" --completion-tokens 250 \
  --system-prompt 'Talk like a human. Answer briefly, within 250 words.' --extra-attempts 300 \
  --classifier "$classifier" --device "${DEVICE:-cuda}" --output "$output" ${EXTRA:-}
